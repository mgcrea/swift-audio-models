@preconcurrency import AVFoundation
import Foundation
import Testing

@testable import SpeechTranscription

@Suite("Dictation types")
struct DictationTypesTests {
  static let errors: [DictationError] = [
    .unsupportedAudioFormat, .noSupportedLanguage, .modelMissing("Parakeet TDT v3"),
    .modelFailedToLoad("The file couldn't be opened."),
    .recognitionFailed("The operation couldn't be completed."),
  ]

  /// Every app shows these as they are, so none may speak for one.
  @Test(arguments: errors)
  func messagesNameNoApp(_ error: DictationError) throws {
    let message = try #require(error.errorDescription)
    #expect(!message.isEmpty)
    for app in ["Cadence", "Drakar", "Armada", "Pochette", "Pupitre", "—"] {
      #expect(!message.contains(app), "\(error) names \(app)")
    }
  }

  @Test func theUnderlyingReasonIsKept() {
    #expect(
      DictationError.recognitionFailed("disk full").errorDescription?.contains("disk full")
        == true)
    #expect(DictationError.modelMissing("Parakeet").errorDescription?.contains("Parakeet") == true)
  }

  /// An app builds its own `LiveDictation`, a test's or a recorded one, from the public init.
  @Test func aLiveDictationIsBuiltFromItsParts() async throws {
    let format = try #require(AVAudioFormat(standardFormatWithSampleRate: 16_000, channels: 1))
    let (partials, output) = AsyncStream<String>.makeStream()
    let dictation = LiveDictation(
      format: format, feed: { _ in }, partials: partials,
      finish: {
        output.yield("bonjour")
        output.finish()
        return "bonjour"
      },
      cancel: { output.finish() })

    #expect(try await dictation.finish() == "bonjour")
    var heard = [String]()
    for await partial in dictation.partials { heard.append(partial) }
    #expect(heard == ["bonjour"])
  }
}
