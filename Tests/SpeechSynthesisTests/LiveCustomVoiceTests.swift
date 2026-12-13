import AudioModels
import Foundation
import MLX
import Testing

@testable import SpeechSynthesis

/// Qwen3-TTS 0.6B CustomVoice 8-bit (2.0 GB) on the real weights, read in place from Hugging
/// Face's own cache (`~/.cache/huggingface/hub`, as Python mlx-audio or `hf download` left it):
/// this suite never downloads it, and fails saying so when the cache does not hold every pinned
/// file. Off unless AUDIO_MODELS_LIVE=1:
/// `AUDIO_MODELS_LIVE=1 swift test --filter LiveCustomVoiceTests`.
///
/// With AUDIO_MODELS_OUTPUT set to a folder, the utterance is written there as a WAV, to listen
/// to or to transcribe.
@Suite(
  "Live speech synthesis, CustomVoice",
  .enabled(if: ProcessInfo.processInfo.environment["AUDIO_MODELS_LIVE"] == "1"),
  .serialized,
  .timeLimit(.minutes(10)))
struct LiveCustomVoiceTests {
  init() { MLXTestSupport.metalLibrary }

  static let environment = ProcessInfo.processInfo.environment

  static func cached() throws -> URL {
    let cache = HuggingFaceCache(root: HuggingFaceCache.suggestedRoot)
    return try #require(
      cache.folder(for: .qwen3TTS06BCustomVoice8bit),
      "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit is not complete in \(cache.root.path)")
  }

  /// What Scripts/make_custom_voice_fixture.py wrote.
  struct Prefill: Decodable {
    let text: String
    let voice: String
    let language: String
    let shape: [Int]
  }

  /// Swift's prompt is Python's, position for position, on the real embeddings: the whole
  /// difference between the two paths, since the loop after it is the cloning one. Ryan in
  /// French, Eric in automatic (his dialect for the language) and Ryan in automatic (no
  /// language token).
  @Test(arguments: [
    "customvoice-prefill", "customvoice-prefill-eric-auto", "customvoice-prefill-ryan-auto",
  ])
  func thePromptIsPythons(_ fixture: String) async throws {
    let meta = try Fixtures.json(
      Prefill.self, Fixtures.live.appending(path: "\(fixture).json"))
    let expected = try Fixtures.floats(Fixtures.live.appending(path: "\(fixture).f32"))
    let language = try #require(SpeechLanguage(rawValue: meta.language))
    let folder = try Self.cached()
    let (shape, swift) = try await SpeechSynthesizer.onQueue {
      let model = try Qwen3TTSModel(folder: folder)
      let (speakerID, languageID) = try model.presetVoice(meta.voice, language: language)
      let prompt = Qwen3TTSPrompt(
        talker: model.talker, config: model.config,
        ids: Qwen3TTSPrompt.ids(text: meta.text, tokenizer: model.tokenizer),
        speakerID: speakerID, languageID: languageID)
      return (prompt.inputs.shape, prompt.inputs.asType(.float32).asArray(Float.self))
    }
    #expect(shape == [1] + meta.shape)
    #expect(swift.count == expected.count)
    let db = snr(expected, swift)
    print("CustomVoice prompt, \(fixture): \(db) dB against Python")
    #expect(db > 60, "\(db) dB")
  }

  /// The public API: Ryan in French, of a sensible length, not silent, its cost printed; and
  /// `maxDuration` cuts a generation off.
  @Test func speaksThroughThePublicAPI() async throws {
    let sentence =
      Self.environment["QWEN_TTS_TEXT"]
      ?? "Le lancement est fixé au quinze janvier, si les tests de paiement sont prêts."
    let before = Memory.activeMemory
    GPU.resetPeakMemory()
    var start = ContinuousClock.now
    let synthesizer = try await SpeechSynthesizer(modelFolder: try Self.cached())
    let loading = ContinuousClock.now - start
    #expect(synthesizer.voices.count == 9)
    #expect(synthesizer.voices.contains("ryan"))
    #expect(!synthesizer.clonesVoices)
    start = ContinuousClock.now
    let audio = try await synthesizer.speak(sentence, voice: "Ryan", language: .french, seed: 42)
    let speaking = ContinuousClock.now - start
    let peak = Memory.peakMemory - before
    let seconds =
      Double(speaking.components.seconds) + Double(speaking.components.attoseconds) / 1e18
    print(
      "Qwen3-TTS 0.6B CustomVoice: loaded in \(loading), spoke \(audio.duration) s in "
        + "\(speaking) (\(audio.duration / seconds)× real time), peak memory "
        + ByteCountFormatter.string(fromByteCount: Int64(peak), countStyle: .memory))
    #expect((2...15).contains(audio.duration), "\(audio.duration) s")
    let energy = audio.samples.reduce(0) { $0 + Double($1 * $1) } / Double(audio.samples.count)
    #expect(energy > 1e-5)
    if let output = Self.environment["AUDIO_MODELS_OUTPUT"] {
      let folder = URL(filePath: output, directoryHint: .isDirectory)
      try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
      try audio.writeWAV(to: folder.appending(path: "customvoice-ryan-fr.wav"))
    }

    let cut = try await synthesizer.speak(
      sentence, voice: "ryan", language: .french, seed: 42, maxDuration: 1)
    #expect(cut.duration <= 1.1, "\(cut.duration) s")

    await #expect(throws: SpeechSynthesisError.cannotClone) {
      _ = try await synthesizer.speak(
        sentence, as: VoiceReference(audio: URL(filePath: "/dev/null"), text: "x"),
        language: .french)
    }
  }
}
