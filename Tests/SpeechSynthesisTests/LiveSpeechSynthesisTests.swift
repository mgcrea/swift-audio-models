import AudioModels
import Foundation
import MLX
import Testing

@testable import SpeechSynthesis

/// The real checkpoint (2 GB, downloaded once into ~/Library/Caches/AudioModelsLiveTest)
/// checked stage by stage against Python mlx-audio 0.5.9 (Fixtures/live, from
/// Scripts/make_speech_synthesis_fixture.py), then spoken through the public API with its
/// memory and speed printed. Off unless AUDIO_MODELS_LIVE=1:
/// `AUDIO_MODELS_LIVE=1 swift test --filter LiveSpeechSynthesisTests`. The fixtures are in Git
/// LFS: `git lfs pull --include="Tests/SpeechSynthesisTests/Fixtures/live/*" --exclude=""`.
// .serialized: the tests share one loaded model and one GPU, and the first installs the
// checkpoint when nothing is cached.
@Suite(
  "Live speech synthesis",
  .enabled(if: ProcessInfo.processInfo.environment["AUDIO_MODELS_LIVE"] == "1"),
  .serialized,
  .timeLimit(.minutes(30)))
struct LiveSpeechSynthesisTests {
  struct Reference: Decodable {
    struct Greedy: Decodable {
      let text: String
      let language: String
      let maxTokens: Int
      /// Per step, the 16 picks: the talker's, then the code predictor's.
      let picks: [[Int]]
      /// How far each pick led the runner-up, after suppression and the penalty.
      let margins: [[Float]]
    }
    let transcript: String
    let sampleCount: Int
    let codes: [[Int]]
    let speakerEmbedding: [Float]
    let greedy: Greedy
  }

  init() { MLXTestSupport.metalLibrary }

  static let cache = ModelLocations(
    root: URL.cachesDirectory.appending(path: "AudioModelsLiveTest", directoryHint: .isDirectory))

  /// The installed checkpoint, downloaded and checked by the installer the first time.
  static func installed() async throws -> URL {
    let entry = ModelEntry.qwen3TTS06BBase8bit
    let installed = cache.installed(for: entry.id, source: entry.huggingFace!)
    if FileManager.default.fileExists(atPath: installed.path(percentEncoded: false)) {
      return installed
    }
    return try await ModelInstaller(locations: cache).install(entry) { _ in }
  }

  /// One model for the stage checks, loaded once.
  static let model = Task { try Qwen3TTSModel(folder: try await installed()) }

  private func reference() throws -> (Reference, [Float]) {
    let reference = try Fixtures.json(
      Reference.self, Fixtures.live.appending(path: "reference.json"))
    let clip = try Fixtures.floats(Fixtures.live.appending(path: "clip.f32"))
    #expect(clip.count == reference.sampleCount, "are the LFS fixtures pulled?")
    return (reference, clip)
  }

  @Test func theSpeechTokenizerGivesPythonsCodes() async throws {
    let model = try await Self.model.value
    let (reference, clip) = try reference()
    let codes = model.speechTokenizer.encode(MLXArray(clip))
    #expect(codes.shape == [1, 16, reference.codes[0].count])
    let swift = (0..<16).map { codes[0, $0].asArray(Int32.self).map(Int.init) }
    for group in 0..<16 {
      #expect(swift[group] == reference.codes[group], "group \(group)")
    }
  }

  /// Fix 1 shows here: the x-vector of the corrected mel is Python's.
  @Test func theSpeakerEncoderGivesPythonsXVector() async throws {
    let model = try await Self.model.value
    let (reference, clip) = try reference()
    let embedding = try model.reference(clip).speakerEmbedding.asArray(Float.self)
    #expect(embedding.count == 1024)
    let dot = zip(embedding, reference.speakerEmbedding).reduce(0) { $0 + Double($1.0 * $1.1) }
    let norms =
      sqrt(embedding.reduce(0) { $0 + Double($1 * $1) })
      * sqrt(reference.speakerEmbedding.reduce(0) { $0 + Double($1 * $1) })
    let cosine = dot / norms
    print("speaker embedding: cosine \(cosine) against Python")
    #expect(cosine > 0.999, "\(cosine)")
  }

  @Test func theDecoderMatchesPythonAbove60dB() async throws {
    let model = try await Self.model.value
    let (reference, _) = try reference()
    let expected = try Fixtures.floats(Fixtures.live.appending(path: "decoded.f32"))
    let frames = reference.codes[0].count
    let codes = MLXArray(reference.codes.flatMap { $0.map(Int32.init) }, [1, 16, frames])
    let decoded = try model.speechTokenizer.decode(codes.transposed(0, 2, 1)).asArray(Float.self)
    #expect(decoded.count == expected.count)
    let db = snr(expected, decoded)
    print("decoder: \(db) dB against Python")
    #expect(db > 60, "\(db) dB")
  }

  /// 163 codes, past the 72-code window, decoded in segments against Qwen's own PyTorch
  /// decoder in one pass (Scripts/make_speech_decoder_fixture.py). Full attention, as
  /// mlx-audio decodes, or segments cut short of what a code can reach, fail it.
  @Test func theSegmentedDecoderMatchesQwensAbove60dB() async throws {
    let model = try await Self.model.value
    let rows = try Fixtures.json([[Int]].self, Fixtures.live.appending(path: "long-codes.json"))
    let expected = try Fixtures.floats(Fixtures.live.appending(path: "long-decoded.f32"))
    let codes = MLXArray(rows.flatMap { $0.map(Int32.init) }, [1, 16, rows[0].count])
    let decoded = try model.speechTokenizer.decoder.segmentedDecode(codes)[0, 0].asArray(Float.self)
    #expect(decoded.count == expected.count)
    let db = snr(expected, decoded)
    print("segmented decoder: \(db) dB against Qwen's PyTorch")
    #expect(db > 60, "\(db) dB")
  }

  /// The decoder's memory follows its segment, not the length: 163 codes (13 s) used to take
  /// ~3 GB above the model in one pass, which killed an iPhone app outright.
  @Test func decodingStaysWithinItsSegmentsMemory() async throws {
    let model = try await Self.model.value
    let rows = try Fixtures.json([[Int]].self, Fixtures.live.appending(path: "long-codes.json"))
    let codes = MLXArray(rows.flatMap { $0.map(Int32.init) }, [1, 16, rows[0].count])
    Memory.clearCache()
    let before = Memory.activeMemory
    GPU.resetPeakMemory()
    _ = try model.speechTokenizer.decoder.segmentedDecode(codes).asArray(Float.self)
    let peak = Memory.peakMemory - before
    print("segmented decoder: peak \(peak / 1_048_576) MB above the model")
    #expect(peak < 600 << 20, "peak \(peak / 1_048_576) MB")
  }

  /// Python's greedy run replayed through Swift: at every step and group Swift computes the
  /// logits for Python's history, then goes on with Python's pick. A free run cannot be
  /// compared: mlx-swift's Metal kernels and the wheel's round some attention sums one
  /// bfloat16 step apart (0.125 for logits of 16 to 32), and the first near tie that flips
  /// sends the rest of the utterance elsewhere. So the logits must agree to within that
  /// rounding, compounded over the code predictor's 15 groups, and Swift's pick must be
  /// Python's wherever Python's led by more than one step. A real fault is far outside this:
  /// one code group's embedding fed from the wrong pick moved the logits by 2.4 on average.
  @Test func theTalkerReplaysPythonsGreedyRun() async throws {
    let model = try await Self.model.value
    let (reference, clip) = try reference()
    let picks = reference.greedy.picks
    let margins = reference.greedy.margins
    let logits = try Fixtures.floats(Fixtures.live.appending(path: "greedy-logits.f32"))
    let (talkerVocabulary, codeVocabulary) = (3072, 2048)
    let perStep = talkerVocabulary + 15 * codeVocabulary
    #expect(logits.count == picks.count * perStep)
    let greedy = SamplingParameters(
      temperature: 0, topK: 50, topP: 1, repetitionPenalty: 1.5,
      maxTokens: reference.greedy.maxTokens)
    var problems: [String] = []
    var worst: Float = 0
    var flipped = 0
    let codes = try model.generateCodes(
      reference.greedy.text, referenceText: reference.transcript,
      reference: try model.reference(clip), language: .french, parameters: greedy,
      random: MLXRandom.RandomState(seed: 0), gpuAvailable: nil
    ) { step, group, swiftLogits, picked in
      guard step < picks.count else { return picked }
      let size = group == 0 ? talkerVocabulary : codeVocabulary
      let start = step * perStep + (group == 0 ? 0 : talkerVocabulary + (group - 1) * size)
      let python = logits[start..<(start + size)]
      let swift = swiftLogits[0, -1].asType(.float32).asArray(Float.self)
      let differences = zip(swift, python).map { abs($0 - $1) }
      let largest = differences.max() ?? .infinity
      let mean = differences.reduce(0, +) / Float(differences.count)
      worst = max(worst, largest)
      let at = "step \(step) group \(group)"
      // Fix 5: the prompt is bfloat16, so every logit is.
      if swiftLogits.dtype != .bfloat16 { problems.append("\(at): \(swiftLogits.dtype)") }
      // The first step's talker sees only the prompt: Python's to one rounding step.
      if step == 0, group == 0, largest > 0.125 { problems.append("\(at): off by \(largest)") }
      if group == 0, largest > 0.5 { problems.append("\(at): talker off by \(largest)") }
      if largest > 2 || mean > 0.75 {
        problems.append("\(at): off by \(largest), \(mean) on average")
      }
      let pick = Int(picked.item(Int32.self))
      if pick != picks[step][group] {
        flipped += 1
        if margins[step][group] > 0.125 {
          problems.append(
            "\(at): picked \(pick), Python \(picks[step][group]) by \(margins[step][group])")
        }
      }
      return MLXArray([Int32(picks[step][group])]).reshaped(1, 1)
    }
    print(
      "greedy replay: largest logit difference \(worst), \(flipped) near ties went the other way")
    #expect(codes?.dim(1) == picks.count)
    #expect(problems.isEmpty, "\(problems)")
  }

  /// The whole path through the public API, on a fixed sentence: the memory and speed printed
  /// for the record, and an utterance that makes sense.
  @Test func speaksAFixedSentenceAndReportsItsCost() async throws {
    let temp = TempDir()
    let (reference, clip) = try reference()
    let clipURL = temp.url.appending(path: "reference.wav")
    try MonoAudio(samples: clip, sampleRate: 24_000).writeWAV(to: clipURL)
    let voice = VoiceReference(audio: clipURL, text: reference.transcript)
    let sentence = "Le petit renard traversa la forêt en silence, puis s'arrêta pour écouter."

    let before = Memory.activeMemory
    GPU.resetPeakMemory()
    var start = ContinuousClock.now
    let synthesizer = try await SpeechSynthesizer(modelFolder: try await Self.installed())
    let loading = ContinuousClock.now - start
    start = ContinuousClock.now
    let audio = try await synthesizer.speak(sentence, as: voice, language: .french, seed: 42)
    let speaking = ContinuousClock.now - start
    let peak = Memory.peakMemory - before
    let seconds =
      Double(speaking.components.seconds)
      + Double(speaking.components.attoseconds) / 1e18
    print(
      "Qwen3-TTS 0.6B 8-bit: loaded in \(loading), spoke \(audio.duration) s in \(speaking) "
        + "(\(audio.duration / seconds)× real time), peak memory "
        + "\(ByteCountFormatter.string(fromByteCount: Int64(peak), countStyle: .memory)) "
        + "above the \(ByteCountFormatter.string(fromByteCount: Int64(before), countStyle: .memory)) already in use"
    )
    try audio.writeWAV(to: temp.url.appending(path: "synthetic-check.wav"))

    #expect(audio.sampleRate == 24_000)
    // 13 words of French: a few seconds, never a runaway to the token cap.
    #expect((2...15).contains(audio.duration), "\(audio.duration) s")
    #expect(audio.samples.allSatisfy { $0.isFinite && abs($0) <= 1 })
    let rms = sqrt(audio.samples.reduce(0) { $0 + Double($1 * $1) } / Double(audio.samples.count))
    #expect(rms > 0.01, "rms \(rms): silent")
    #expect(peak < 8 << 30, "peak \(peak) bytes")
  }

  /// A seed repeats the utterance exactly; another seed changes it.
  @Test func aSeedRepeatsTheUtterance() async throws {
    let temp = TempDir()
    let (reference, clip) = try reference()
    let clipURL = temp.url.appending(path: "reference.wav")
    try MonoAudio(samples: clip, sampleRate: 24_000).writeWAV(to: clipURL)
    let voice = VoiceReference(audio: clipURL, text: reference.transcript)
    let synthesizer = try await SpeechSynthesizer(modelFolder: try await Self.installed())
    let text = "Bonne nuit, les enfants."
    let first = try await synthesizer.speak(text, as: voice, language: .french, seed: 7)
    let again = try await synthesizer.speak(text, as: voice, language: .french, seed: 7)
    let other = try await synthesizer.speak(text, as: voice, language: .french, seed: 8)
    #expect(first == again)
    #expect(first != other)
  }

  /// Fix 3: loading and speaking leave the installed folder as the installer checked it.
  @Test func theInstalledFolderIsLeftAsItWas() async throws {
    let folder = try await Self.installed()
    func listing() throws -> [String] {
      let walker = FileManager.default.enumerator(
        at: folder, includingPropertiesForKeys: [.fileSizeKey, .contentModificationDateKey])
      return try (walker?.allObjects as? [URL] ?? []).map {
        let values = try $0.resourceValues(forKeys: [.fileSizeKey, .contentModificationDateKey])
        return "\($0.path) \(values.fileSize ?? -1) \(values.contentModificationDate!)"
      }.sorted()
    }
    let before = try listing()
    let temp = TempDir()
    let (reference, clip) = try reference()
    let clipURL = temp.url.appending(path: "reference.wav")
    try MonoAudio(samples: clip, sampleRate: 24_000).writeWAV(to: clipURL)
    let synthesizer = try await SpeechSynthesizer(modelFolder: folder)
    _ = try await synthesizer.speak(
      "Bonjour.", as: VoiceReference(audio: clipURL, text: reference.transcript),
      language: .french, seed: 1)
    #expect(try listing() == before)
  }

  /// Review Focus: a long text stops promptly when its task is cancelled.
  @Test func cancellingStopsPromptly() async throws {
    let temp = TempDir()
    let (reference, clip) = try reference()
    let clipURL = temp.url.appending(path: "reference.wav")
    try MonoAudio(samples: clip, sampleRate: 24_000).writeWAV(to: clipURL)
    let voice = VoiceReference(audio: clipURL, text: reference.transcript)
    let synthesizer = try await SpeechSynthesizer(modelFolder: try await Self.installed())
    let long = String(
      repeating: "Il était une fois une petite fille de village, la plus jolie qu'on eût su voir. ",
      count: 20)
    let run = Task { try await synthesizer.speak(long, as: voice, language: .french, seed: 3) }
    try await Task.sleep(for: .seconds(2))
    run.cancel()
    let cancelled = ContinuousClock.now
    await #expect(throws: CancellationError.self) { _ = try await run.value }
    #expect(ContinuousClock.now - cancelled < .seconds(1))
  }
}
