import AudioModels
import Foundation
import MLX
import Testing

@testable import SpeechSynthesis

/// Qwen3-TTS 1.7B Base bfloat16 (4.5 GB) on the real weights, read in place from Hugging Face's
/// own cache (`~/.cache/huggingface/hub`, as Python mlx-audio or `hf download` left it): this
/// suite never downloads it, and fails saying so when the cache does not hold every pinned file.
/// Off unless AUDIO_MODELS_LIVE=1:
/// `AUDIO_MODELS_LIVE=1 swift test --filter LiveSpeechSynthesis17BTests`.
///
/// The voice is the live fixture's clip (Git LFS) unless QWEN_TTS_REFERENCE names a WAV with its
/// transcript beside it in a `.txt`. With AUDIO_MODELS_OUTPUT set to a folder, the utterance,
/// the x-vector and the reference's codes are written there for a comparison with Python.
@Suite(
  "Live speech synthesis, 1.7B",
  .enabled(if: ProcessInfo.processInfo.environment["AUDIO_MODELS_LIVE"] == "1"),
  .serialized,
  .timeLimit(.minutes(30)))
struct LiveSpeechSynthesis17BTests {
  init() { MLXTestSupport.metalLibrary }

  static let environment = ProcessInfo.processInfo.environment

  static func cached() throws -> URL {
    let cache = HuggingFaceCache(root: HuggingFaceCache.suggestedRoot)
    return try #require(
      cache.folder(for: .qwen3TTS17BBaseBF16),
      "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16 is not complete in \(cache.root.path)")
  }

  /// The reference clip as a file, and its transcript.
  static func voice(in temp: TempDir) throws -> VoiceReference {
    if let path = environment["QWEN_TTS_REFERENCE"] {
      let audio = URL(filePath: path)
      let text = try String(
        contentsOf: audio.deletingPathExtension().appendingPathExtension("txt"), encoding: .utf8)
      return VoiceReference(audio: audio, text: text)
    }
    struct Reference: Decodable { let transcript: String }
    let reference = try Fixtures.json(
      Reference.self, Fixtures.live.appending(path: "reference.json"))
    let clip = try Fixtures.floats(Fixtures.live.appending(path: "clip.f32"))
    let url = temp.url.appending(path: "reference.wav")
    try MonoAudio(samples: clip, sampleRate: 24_000).writeWAV(to: url)
    return VoiceReference(audio: url, text: reference.transcript)
  }

  static var output: URL? {
    environment["AUDIO_MODELS_OUTPUT"].map { URL(filePath: $0, directoryHint: .isDirectory) }
  }

  /// The reference's x-vector is as wide as the 1.7B talker, and its codes are 16 groups.
  @Test func theReferenceGivesAWideXVectorAndSixteenCodeGroups() async throws {
    let temp = TempDir()
    let voice = try Self.voice(in: temp)
    let folder = try Self.cached()
    let (embedding, codes) = try await SpeechSynthesizer.onQueue {
      let model = try Qwen3TTSModel(folder: folder)
      let clip = try SpeechSynthesizer.referenceClip(at: voice.audio)
      let reference = try model.reference(clip.samples)
      return (
        reference.speakerEmbedding.asType(.float32).asArray(Float.self),
        (0..<reference.codes.dim(1)).map { reference.codes[0, $0].asArray(Int32.self) }
      )
    }
    #expect(embedding.count == 2048)
    #expect(embedding.allSatisfy { $0.isFinite })
    #expect(codes.count == 16)
    if let output = Self.output {
      try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
      try embedding.withUnsafeBytes { Data($0) }.write(to: output.appending(path: "xvector.f32"))
      try JSONEncoder().encode(codes).write(to: output.appending(path: "codes.json"))
    }
  }

  /// The public API on the cached 1.7B: an utterance of sensible length, not silent, with its
  /// cost printed.
  @Test func speaksThroughThePublicAPI() async throws {
    let temp = TempDir()
    let voice = try Self.voice(in: temp)
    let sentence =
      Self.environment["QWEN_TTS_TEXT"]
      ?? "Le petit renard traversa la forêt en silence, puis s'arrêta pour écouter."
    let before = Memory.activeMemory
    GPU.resetPeakMemory()
    var start = ContinuousClock.now
    let synthesizer = try await SpeechSynthesizer(modelFolder: try Self.cached())
    let loading = ContinuousClock.now - start
    start = ContinuousClock.now
    let audio = try await synthesizer.speak(sentence, as: voice, language: .french, seed: 42)
    let speaking = ContinuousClock.now - start
    let peak = Memory.peakMemory - before
    let seconds =
      Double(speaking.components.seconds) + Double(speaking.components.attoseconds) / 1e18
    print(
      "Qwen3-TTS 1.7B bf16: loaded in \(loading), spoke \(audio.duration) s in \(speaking) "
        + "(\(audio.duration / seconds)× real time), peak memory "
        + "\(ByteCountFormatter.string(fromByteCount: Int64(peak), countStyle: .memory)) "
        + "above the \(ByteCountFormatter.string(fromByteCount: Int64(before), countStyle: .memory)) already in use"
    )
    if let output = Self.output {
      try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
      try audio.writeWAV(to: output.appending(path: "spoken.wav"))
    }
    #expect(audio.sampleRate == 24_000)
    let words = sentence.split(separator: " ").count
    // About 2 to 4 words a second; never a runaway to the token cap.
    #expect(
      (Double(words) / 5...Double(words)).contains(audio.duration), "\(audio.duration) s")
    #expect(audio.samples.allSatisfy { $0.isFinite && abs($0) <= 1 })
    let rms = sqrt(audio.samples.reduce(0) { $0 + Double($1 * $1) } / Double(audio.samples.count))
    #expect(rms > 0.01, "rms \(rms): silent")
  }
}
