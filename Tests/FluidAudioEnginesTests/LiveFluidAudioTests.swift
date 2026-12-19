@preconcurrency import AVFoundation
import AudioModels
import FluidAudio
import Foundation
import SpeechTranscription
import Testing

@testable import FluidAudioEngines

/// The real downloads and the real engines, on speech `say` makes. About 2.1 GB the first
/// time, into ~/Library/Caches/AudioModelsLiveTest, where a model a run installed is kept for
/// the next. Off unless AUDIO_MODELS_LIVE=1:
/// `AUDIO_MODELS_LIVE=1 swift test --filter LiveFluidAudioTests`.
///
/// Installs with the network on, then loads and transcribes with FluidAudio's offline mode on,
/// so an engine that reached for the network would fail here rather than download quietly.
/// The flag is one for the whole process, hence `.serialized`.
@Suite(
  "Live FluidAudio",
  .enabled(if: ProcessInfo.processInfo.environment["AUDIO_MODELS_LIVE"] == "1"),
  .serialized,
  .timeLimit(.minutes(30)))
struct LiveFluidAudioTests {
  static let installer = ModelInstaller(
    locations: ModelLocations(
      root: FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
        .appending(path: "AudioModelsLiveTest", directoryHint: .isDirectory)),
    sdkFetchers: [FluidAudioFetcher.sdk: FluidAudioFetcher()])

  /// Long enough for `LanguageDetection`'s twenty words, with a margin for what the model
  /// drops: Perrault's opening, and an English sentence of the same length.
  static let french =
    "Il était une fois une petite fille de village, la plus jolie qu'on eût su voir ; "
    + "sa mère en était folle, et sa mère-grand plus folle encore."
  static let english =
    "The quick brown fox jumps over the lazy dog, and then it runs back across the field "
    + "to sleep under the old oak tree by the river."

  /// The installed folder, installing it unless an earlier run left it complete.
  static func installed(_ entry: ModelEntry) async throws -> URL {
    let target = try #require(installer.locations.installed(for: entry))
    if FluidAudioFolder.isInstalled(entry, in: target) { return target }
    return try await installer.install(entry) { _ in }
  }

  /// Runs `body` with FluidAudio's network off, and puts the flag back.
  static func offline<T>(_ body: () async throws -> T) async throws -> T {
    let before = ModelHub.offlineMode
    ModelHub.offlineMode = true
    defer { ModelHub.offlineMode = before }
    return try await body()
  }

  static func transcribe(_ entry: ModelEntry, _ text: String, language: String) async throws
    -> TranscriptionOutput
  {
    let folder = try await installed(entry)
    let url = try Spoken.say(text, language: language)
    defer { try? FileManager.default.removeItem(at: url) }
    return try await offline {
      let engine = try ParakeetEngine(entry: entry, folder: folder)
      try await engine.prepare()
      return try await engine.transcribe(TranscriptionRequest(audio: .file(url)))
    }
  }

  /// The commit FluidAudio downloaded from is the one the entry pins, or the hashes the
  /// installer checked prove nothing about the next download.
  @Test func parakeetInstallsAtItsPinnedCommit() async throws {
    let folder = try await Self.installed(.parakeetV3)
    let model = folder.appending(path: "parakeet-tdt-0.6b-v3", directoryHint: .isDirectory)
    let marker = try String(
      contentsOf: model.appending(path: ".fluidaudio-revision"), encoding: .utf8)
    #expect(
      marker.trimmingCharacters(in: .whitespacesAndNewlines)
        == "7dd20fe6b1797d35f5e3307e8b1732d9a178edfe")
    // Without it FluidAudio fetches the vocabulary on its own, from `main` and not the pin.
    #expect(
      FileManager.default.fileExists(
        atPath: model.appending(path: ModelNames.ASR.vocabularyFile).path))
  }

  @Test func parakeetHearsFrenchAndEnglishWithoutAHint() async throws {
    let french = try await Self.transcribe(.parakeetV3, Self.french, language: "fr")
    #expect(french.text.lowercased().contains("fille"), "\(french.text)")
    #expect(french.detectedLanguage == "fr", "\(french.text)")
    #expect(!french.words.isEmpty)
    #expect(french.audioDuration > 0)

    let english = try await Self.transcribe(.parakeetV3, Self.english, language: "en")
    #expect(english.text.lowercased().contains("fox"), "\(english.text)")
    #expect(english.detectedLanguage == "en", "\(english.text)")
  }

  @Test(arguments: [ModelEntry.parakeetV3Int4, .parakeetUltra, .parakeetV2])
  func eachOtherParakeetInstallsAndHearsEnglish(_ entry: ModelEntry) async throws {
    let output = try await Self.transcribe(entry, Self.english, language: "en")
    #expect(output.text.lowercased().contains("fox"), "\(entry.id): \(output.text)")
    #expect(output.detectedLanguage == "en", "\(entry.id): \(output.text)")
    #expect(output.descriptor.modelID == entry.id)
  }

  @Test func pyannoteFindsTwoSpeakers() async throws {
    let folder = try await Self.installed(.pyannoteDiarizer)
    let url = try Spoken.twoSpeakers()
    defer { try? FileManager.default.removeItem(at: url) }
    let output = try await Self.offline {
      let engine = try FluidDiarizerEngine(entry: .pyannoteDiarizer, folder: folder)
      try await engine.prepare()
      return try await engine.diarize(DiarizationRequest(audio: .file(url)))
    }
    #expect(Set(output.turns.map(\.speakerKey)).count == 2, "\(output.turns)")
    #expect(!output.speakerCentroids.isEmpty)
  }

  @Test func nemotronFindsTwoSpeakers() async throws {
    let folder = try await Self.installed(.nemotron3Diarizer)
    let url = try Spoken.twoSpeakers()
    defer { try? FileManager.default.removeItem(at: url) }
    let output = try await Self.offline {
      let engine = try NemotronDiarizerEngine(entry: .nemotron3Diarizer, folder: folder)
      try await engine.prepare()
      return try await engine.diarize(DiarizationRequest(audio: .file(url)))
    }
    #expect(Set(output.turns.map(\.speakerKey)).count == 2, "\(output.turns)")
  }

  /// Installed by the store at its pinned commit, then built from that folder offline: speech
  /// `say` makes reads as speech, and the silence after it does not.
  @Test func sileroVadInstallsAndHearsSpeech() async throws {
    let folder = try await Self.installed(.sileroVad)
    let marker = try String(
      contentsOf: folder.appending(path: "silero-vad/.fluidaudio-revision"), encoding: .utf8)
    #expect(
      marker.trimmingCharacters(in: .whitespacesAndNewlines)
        == "b419383c55c110e2c9271fa6ee0ea83d03c70d96")
    let url = try Spoken.say(Self.english, language: "en")
    defer { try? FileManager.default.removeItem(at: url) }
    let samples = try AudioConverter().resampleAudioFile(url)
    let silence = [Float](repeating: 0, count: 2 * VadManager.chunkSize)
    let results = try await Self.offline {
      let vad = try await SileroVad.manager(from: folder, threshold: 0.5)
      return try await vad.process(samples + silence)
    }
    let speech = results.dropLast(2)
    #expect(speech.contains { $0.probability > 0.5 }, "\(speech.map(\.probability))")
    #expect(results.suffix(2).allSatisfy { $0.probability < 0.5 })
  }

  /// Two sentences with a pause between them, fed at the microphone's pace in 100 ms buffers,
  /// settle as two segments in order, each reading its own sentence, and the first is shown
  /// as a tail before it settles. No commas: `say` pauses at one long enough to cut there.
  @Test func streamingTranscriberSettlesSpokenSentences() async throws {
    let sentences = [
      "The quick brown fox jumps over the lazy dog near the river bank",
      "She sells bright yellow shells by the quiet shore every summer morning",
    ]
    let vadFolder = try await Self.installed(.sileroVad)
    let parakeetFolder = try await Self.installed(.parakeetV3)
    var samples: [Float] = []
    for (index, sentence) in sentences.enumerated() {
      let url = try Spoken.say(sentence, language: "en")
      defer { try? FileManager.default.removeItem(at: url) }
      if index > 0 { samples += [Float](repeating: 0, count: 24_000) }
      samples += try AudioConverter().resampleAudioFile(url)
    }

    struct Fed: Sendable {
      let transcript: LiveTranscript
      let tails: [String]
    }
    let fed = try await Self.offline {
      let transcriber = try StreamingTranscriber(
        vad: .sileroVad, vadFolder: vadFolder, transcription: .parakeetV3,
        transcriptionFolder: parakeetFolder)
      try await transcriber.prepare()
      let session = try await transcriber.start(language: "en")
      let watcher = Task {
        var tails: [String] = []
        for await update in session.updates where !update.tail.isEmpty {
          tails.append(update.tail)
        }
        return tails
      }
      var offset = 0
      while offset < samples.count {
        let count = min(1_600, samples.count - offset)
        let buffer = try #require(
          AVAudioPCMBuffer(pcmFormat: session.format, frameCapacity: AVAudioFrameCount(count)))
        buffer.frameLength = AVAudioFrameCount(count)
        for index in 0..<count { buffer.floatChannelData![0][index] = samples[offset + index] }
        session.feed(buffer)
        offset += count
        try await Task.sleep(for: .milliseconds(100))
      }
      let transcript = await session.finish()
      return Fed(transcript: transcript, tails: await watcher.value)
    }

    let settled = fed.transcript.settled
    #expect(settled.count == 2, "\(settled)")
    #expect(!fed.tails.isEmpty)
    #expect(fed.transcript.tail.isEmpty)
    guard settled.count == 2 else { return }
    #expect(settled[1].start >= settled[0].end)
    for (segment, sentence) in zip(settled, sentences) {
      let words = Set(sentence.lowercased().split(separator: " ").map(String.init))
        .filter { $0.count > 3 }
      let heard = segment.text.lowercased().split(whereSeparator: { !$0.isLetter })
        .map(String.init)
      #expect(heard.contains { words.contains($0) }, "\(segment.text)")
    }
  }

  static func cosine(_ a: [Float], _ b: [Float]) -> Float {
    // Typed steps: as two expressions, the compiler on CI's runner gave up type-checking them.
    let dot: Float = zip(a, b).reduce(0) { $0 + $1.0 * $1.1 }
    let aa: Float = a.reduce(0) { $0 + $1 * $1 }
    let bb: Float = b.reduce(0) { $0 + $1 * $1 }
    let norms: Float = sqrt(aa) * sqrt(bb)
    return norms > 0 ? dot / norms : 0
  }

  /// pyannote's turns and centroids for the two-speaker file, and the file's 16 kHz samples.
  static func pyannoteReference() async throws
    -> (folder: URL, output: DiarizationOutput, samples: [Float])
  {
    let folder = try await installed(.pyannoteDiarizer)
    let url = try Spoken.twoSpeakers()
    defer { try? FileManager.default.removeItem(at: url) }
    let output = try await offline {
      let engine = try FluidDiarizerEngine(entry: .pyannoteDiarizer, folder: folder)
      try await engine.prepare()
      return try await engine.diarize(DiarizationRequest(audio: .file(url)))
    }
    return (folder, output, try AudioConverter().resampleAudioFile(url))
  }

  /// FluidAudio's `embedSpans`, fed `SoloSpans`, lands on pyannote's own centroids over
  /// pyannote's own turns, each speaker closer to their own than to the other's.
  @Test func spanVoicesLandOnPyannotesOwnCentroids() async throws {
    let (folder, output, samples) = try await Self.pyannoteReference()
    let embedder = try await Self.offline {
      SpanVoiceEmbedder(models: try await OfflineDiarizerModels.load(from: folder))
    }
    let voices = await embedder.voices(samples, spans: SoloSpans.spans(in: output.turns))
    #expect(Set(voices.keys) == Set(output.speakerCentroids.keys), "\(voices.keys)")
    for (key, voice) in voices {
      let centroid = try #require(output.speakerCentroids[key])
      #expect(voice.count == centroid.count)
      let own = Self.cosine(voice, centroid)
      for (other, otherCentroid) in output.speakerCentroids where other != key {
        let cross = Self.cosine(voice, otherCentroid)
        #expect(own > cross + 0.2, "\(key): own \(own), \(other) \(cross)")
      }
      #expect(own > 0.8, "\(key): \(own)")
    }
  }

  /// Nemotron's voices are pyannote's voices: each matches one pyannote speaker above
  /// Cadence's suggestion line, and not the other.
  @Test func nemotronVoicesMatchPyannotesSpeakers() async throws {
    let (pyannoteFolder, reference, _) = try await Self.pyannoteReference()
    let folder = try await Self.installed(.nemotron3Diarizer)
    let url = try Spoken.twoSpeakers()
    defer { try? FileManager.default.removeItem(at: url) }
    let output = try await Self.offline {
      let engine = try NemotronDiarizerEngine(
        entry: .nemotron3Diarizer, folder: folder, voiceFolder: pyannoteFolder)
      try await engine.prepare()
      return try await engine.diarize(DiarizationRequest(audio: .file(url)))
    }
    #expect(output.speakerCentroids.count == 2, "\(output.speakerCentroids.keys)")

    var matched: Set<String> = []
    for (key, voice) in output.speakerCentroids {
      let ranked = reference.speakerCentroids
        .map { (key: $0.key, similarity: Self.cosine(voice, $0.value)) }
        .sorted { $0.similarity > $1.similarity }
      let best = try #require(ranked.first)
      #expect(best.similarity > 0.6, "\(key): \(ranked)")
      if ranked.count > 1 { #expect(ranked[1].similarity < 0.35, "\(key): \(ranked)") }
      matched.insert(best.key)
    }
    #expect(matched.count == 2, "both Nemotron speakers matched one pyannote speaker")
  }

  /// Without pyannote's folder Nemotron diarizes as before, with no voices.
  @Test func nemotronWithoutPyannoteHasNoVoices() async throws {
    let folder = try await Self.installed(.nemotron3Diarizer)
    let url = try Spoken.twoSpeakers()
    defer { try? FileManager.default.removeItem(at: url) }
    let output = try await Self.offline {
      let engine = try NemotronDiarizerEngine(entry: .nemotron3Diarizer, folder: folder)
      return try await engine.diarize(DiarizationRequest(audio: .file(url)))
    }
    #expect(!output.turns.isEmpty)
    #expect(output.speakerCentroids.isEmpty)
  }

  /// Straight into a folder of the user's, where FluidAudio's own tools find it.
  @Test func aUserFolderInstallsInFluidAudiosLayout() async throws {
    let temp = TempDir()
    try await FluidAudioFolder.install(.pyannoteDiarizer, into: temp.url) { _ in }
    #expect(FluidAudioFolder.isInstalled(.pyannoteDiarizer, in: temp.url))
    #expect(
      FileManager.default.fileExists(
        atPath: temp.url.appending(path: "speaker-diarization/.fluidaudio-revision").path))
  }
}
