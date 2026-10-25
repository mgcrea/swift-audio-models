import AVFoundation
import Foundation
import Testing

@testable import AppleSpeech
@testable import SpeechTranscription

/// The real engine on speech `say` makes. Needs the English and French speech assets (they
/// download on first run) and a French and an English voice. Off unless AUDIO_MODELS_LIVE=1:
/// `AUDIO_MODELS_LIVE=1 swift test --filter LiveSpeechTests`.
@Suite(
  "Live speech",
  .enabled(if: ProcessInfo.processInfo.environment["AUDIO_MODELS_LIVE"] == "1"),
  .serialized,
  .timeLimit(.minutes(10)))
struct LiveSpeechTests {
  @Test func frenchIsHeardInFrench() async throws {
    let url = try Speech.say("Il était une fois une petite fille de village.", language: "fr")
    defer { try? FileManager.default.removeItem(at: url) }
    let heard = Heard()
    let output = try await AppleSpeechEngine().transcribe(
      TranscriptionRequest(
        audio: .file(url), languageHint: "fr",
        progress: ProgressSink {
          heard.append($0)
        }))
    let text = output.text.lowercased()
    #expect(text.contains("fois"), "\(output.text)")
    #expect(text.contains("village"), "\(output.text)")
    #expect(output.detectedLanguage == "fr")
    #expect(!output.segments.isEmpty)
    #expect(output.words.allSatisfy { $0.start >= 0 && $0.end <= output.audioDuration + 0.5 })
    #expect(heard.values.last == 1)
    #expect(heard.values == heard.values.sorted())
  }

  @Test func englishIsHeardInEnglish() async throws {
    let url = try Speech.say("The quick brown fox jumps over the lazy dog.", language: "en")
    defer { try? FileManager.default.removeItem(at: url) }
    let output = try await AppleSpeechEngine().transcribe(
      TranscriptionRequest(audio: .file(url), languageHint: .english))
    let text = output.text.lowercased()
    #expect(text.contains("fox") && text.contains("dog"), "\(output.text)")
    #expect(output.detectedLanguage == .english)
  }

  @Test func installingAnInstalledLanguageReportsItDone() async throws {
    let heard = Heard()
    try await AppleSpeechEngine.installAssets(
      for: "fr", progress: ProgressSink { heard.append($0) })
    #expect(heard.values.last == 1)
    #expect(await AppleSpeechEngine.installedLanguages().contains("fr"))
  }

  @Test func silenceGivesNoText() async throws {
    let url = try Speech.silence(seconds: 2)
    defer { try? FileManager.default.removeItem(at: url) }
    let output = try await AppleSpeechEngine().transcribe(
      TranscriptionRequest(audio: .file(url), languageHint: "fr"))
    #expect(output.text.isEmpty, "\(output.text)")
    #expect(output.words.isEmpty)
  }

  /// About 11 minutes of speech, which takes Apple Speech some 5 s: long enough that a run
  /// the cancel did not stop would still be going a second later.
  @Test func cancellingStopsPromptly() async throws {
    let sentence =
      "Il était une fois une petite fille de village, la plus jolie qu'on eût su voir. "
    let url = try Speech.say(String(repeating: sentence, count: 150), language: "fr")
    defer { try? FileManager.default.removeItem(at: url) }
    let engine = AppleSpeechEngine(locale: Locale(identifier: "fr-FR"))
    try await engine.prepare()
    let heard = Heard()
    let run = Task {
      try await engine.transcribe(
        TranscriptionRequest(
          audio: .file(url), languageHint: "fr", progress: ProgressSink { heard.append($0) }))
    }
    try await Task.sleep(for: .milliseconds(300))
    run.cancel()
    let cancelled = ContinuousClock.now
    await #expect(throws: CancellationError.self) { _ = try await run.value }
    #expect(ContinuousClock.now - cancelled < .seconds(1))
    #expect((heard.values.last ?? 0) < 0.5, "\(heard.values)")
  }

}

/// Audio for the live tests, in the temporary folder.
enum Speech {
  /// `text` spoken by the first installed voice of `language`, as AIFF.
  static func say(_ text: String, language: String) throws -> URL {
    let url = FileManager.default.temporaryDirectory
      .appending(path: "speech-\(UUID().uuidString).aiff")
    _ = try run("/usr/bin/say", ["-v", try voice(for: language), "-o", url.path, text])
    return url
  }

  /// `seconds` of digital silence, 16 kHz mono WAV.
  static func silence(seconds: Double) throws -> URL {
    let url = FileManager.default.temporaryDirectory
      .appending(path: "silence-\(UUID().uuidString).wav")
    let format = try #require(AVAudioFormat(standardFormatWithSampleRate: 16_000, channels: 1))
    let frames = AVAudioFrameCount(seconds * 16_000)
    let buffer = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames))
    buffer.frameLength = frames
    let file = try AVAudioFile(forWriting: url, settings: format.settings)
    try file.write(from: buffer)
    return url
  }

  /// `say -v ?` lists "Name   fr_FR    # sample"; the name may hold spaces. Apple's plain
  /// voices first: the first listed for en_US is a novelty one (Albert) that Apple Speech
  /// mishears.
  private static func voice(for language: String) throws -> String {
    var voices: [String] = []
    for line in try run("/usr/bin/say", ["-v", "?"]).split(separator: "\n") {
      let fields = line.split(separator: "#", maxSplits: 1)[0].split(separator: " ")
      guard let locale = fields.last, locale.hasPrefix("\(language)_") else { continue }
      voices.append(fields.dropLast().joined(separator: " "))
    }
    let plain = ["Samantha", "Thomas", "Eddy", "Flo", "Daniel"]
    if let voice = voices.first(where: { name in plain.contains { name.hasPrefix($0) } }) {
      return voice
    }
    guard let voice = voices.first else {
      throw CocoaError(
        .fileNoSuchFile, userInfo: [NSLocalizedDescriptionKey: "No \(language) voice"])
    }
    return voice
  }

  private static func run(_ tool: String, _ arguments: [String]) throws -> String {
    let process = Process()
    process.executableURL = URL(fileURLWithPath: tool)
    process.arguments = arguments
    let pipe = Pipe()
    process.standardOutput = pipe
    try process.run()
    let data = pipe.fileHandleForReading.readDataToEndOfFile()
    process.waitUntilExit()
    guard process.terminationStatus == 0 else {
      throw CocoaError(.executableLoad, userInfo: [NSLocalizedDescriptionKey: "\(tool) failed"])
    }
    return String(decoding: data, as: UTF8.self)
  }
}
