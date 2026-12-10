import AudioModels
import Foundation
import MLX
import SpeechTranscription
import Testing

@testable import MLXTranscription

/// The real checkpoint (567 MB, downloaded once into ~/Library/Caches/AudioModelsLiveTest) run
/// through the public engine on speech `say` makes, with its memory and speed printed. Off
/// unless AUDIO_MODELS_LIVE=1: `AUDIO_MODELS_LIVE=1 swift test --filter LiveCohereTests`.
// .serialized: one engine, one GPU, and the first test installs the checkpoint.
@Suite(
  "Live Cohere",
  .enabled(if: ProcessInfo.processInfo.environment["AUDIO_MODELS_LIVE"] == "1"),
  .serialized,
  .timeLimit(.minutes(30)))
struct LiveCohereTests {
  init() { MLXTestSupport.metalLibrary }

  static let cache = ModelLocations(
    root: URL.cachesDirectory.appending(path: "AudioModelsLiveTest", directoryHint: .isDirectory))

  static let english =
    "The quarterly review is on Thursday morning. Please bring the revised budget and the "
    + "list of open hiring requests, so that we can decide which teams grow next year."

  /// The installed checkpoint, downloaded and checked by the installer the first time.
  static func installed() async throws -> URL {
    let entry = ModelEntry.cohereTranscribe2Nano
    let installed = cache.installed(for: entry.id, source: entry.huggingFace!)
    if CohereEngine.isInstalled(entry.huggingFace!, in: installed) { return installed }
    return try await ModelInstaller(locations: cache).install(entry) { _ in }
  }

  static let engine = Task {
    try CohereEngine(entry: .cohereTranscribe2Nano, folder: try await installed())
  }

  /// Lowercased words without punctuation, for comparing with what was said.
  static func words(_ text: String) -> [String] {
    text.lowercased().split { !$0.isLetter && !$0.isNumber && $0 != "'" }.map(String.init)
  }

  @Test func englishComesBackWordForWordWithTimings() async throws {
    let engine = try await Self.engine.value
    let url = try Spoken.say(Self.english, language: "en")
    let output = try await engine.transcribe(TranscriptionRequest(audio: .file(url)))
    let said = Set(Self.words(Self.english))
    let heard = Self.words(output.text)
    let missed = said.subtracting(heard)
    #expect(missed.count <= 2, "missed \(missed.sorted()) in \(output.text.debugDescription)")
    #expect(output.detectedLanguage == "en")
    #expect(output.words.count >= heard.count - 2)
    for (word, next) in zip(output.words, output.words.dropFirst()) {
      #expect(word.start <= word.end && word.end <= next.start + 0.05, "\(word) then \(next)")
    }
    #expect((output.words.last?.end ?? 0) <= output.audioDuration + 0.05)
    #expect(output.segments.count == 1)
  }

  @Test func frenchIsDetectedWithoutAHint() async throws {
    let engine = try await Self.engine.value
    let french =
      "Nous avons décidé de reporter la réunion à jeudi prochain, parce que la moitié de "
      + "l'équipe sera en déplacement toute la semaine et que le budget n'est pas encore prêt."
    let url = try Spoken.say(french, language: "fr")
    let output = try await engine.transcribe(TranscriptionRequest(audio: .file(url)))
    #expect(output.detectedLanguage == "fr", "\(output.text.debugDescription)")
    #expect(output.text.contains("réunion"))
  }

  /// No spaces between characters, and the language read from the script.
  @Test func japaneseHasNoSpacesAndIsJapanese() async throws {
    let engine = try await Self.engine.value
    let url = try Spoken.say("会議は来週の木曜日に延期されました。ありがとうございます。", language: "ja")
    let output = try await engine.transcribe(TranscriptionRequest(audio: .file(url)))
    #expect(output.detectedLanguage == "ja", "\(output.text.debugDescription)")
    #expect(!output.text.contains(" "), "\(output.text.debugDescription)")
    #expect(output.text.contains("木曜日"))
  }

  /// Over 35 s, so the recording is cut in pieces: progress moves once per piece, the words
  /// run on in time across the cut, and the pieces join with a space.
  @Test func longAudioIsCutAndProgressMoves() async throws {
    let engine = try await Self.engine.value
    let text = Array(repeating: Self.english, count: 5).joined(separator: " ")
    let url = try Spoken.say(text, language: "en")
    let fractions = Fractions()
    let output = try await engine.transcribe(
      TranscriptionRequest(audio: .file(url), progress: ProgressSink { fractions.append($0) }))
    #expect(output.audioDuration > 35)
    #expect(output.segments.count >= 2)
    let seen = fractions.values
    #expect(seen.first == 0 && seen.last == 1)
    #expect(zip(seen, seen.dropFirst()).allSatisfy { $0 <= $1 })
    #expect(seen.count >= output.segments.count + 2)
    let starts = output.words.map(\.start)
    #expect(zip(starts, starts.dropFirst()).allSatisfy { $0 <= $1 })
    #expect((output.words.last?.start ?? 0) > 35)
    #expect(!output.text.contains("  "))
    print(
      "Cohere MLX: \(String(format: "%.1f", output.audioDuration)) s in "
        + "\(String(format: "%.2f", output.processingTime)) s "
        + "(\(String(format: "%.0f", output.audioDuration / output.processingTime))x), "
        + "GPU peak \(Memory.peakMemory / 1_048_576) MB")
  }

  @Test func aCancelledTranscriptionStops() async throws {
    let engine = try await Self.engine.value
    let text = Array(repeating: Self.english, count: 8).joined(separator: " ")
    let url = try Spoken.say(text, language: "en")
    let task = Task { try await engine.transcribe(TranscriptionRequest(audio: .file(url))) }
    try await Task.sleep(for: .milliseconds(300))
    task.cancel()
    await #expect(throws: CancellationError.self) { try await task.value }
  }
}

/// Progress fractions, appended from whichever thread reports them.
final class Fractions: @unchecked Sendable {
  private let lock = NSLock()
  private var stored: [Double] = []

  func append(_ value: Double) { lock.withLock { stored.append(value) } }
  var values: [Double] { lock.withLock { stored } }
}
