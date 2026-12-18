import Foundation
import Testing

@testable import AppleSpeech
@testable import SpeechTranscription

@Suite("Apple dictation, offline")
struct AppleDictationTests {
  @Test func contextualStringsAreTrimmedAndKeptOnce() {
    let kept = AppleDictationRecognizer.contextual([
      "  Drakar ", "", "   ", "drakar", "DRAKAR", "swift-audio-models", "\nCadence\n",
    ])
    #expect(kept == ["Drakar", "swift-audio-models", "Cadence"])
  }

  /// Over 60 characters is dropped rather than cut: half a title is not what anyone says.
  @Test func longStringsAreDroppedNotCut() {
    let sixty = String(repeating: "a", count: 60)
    let sixtyOne = String(repeating: "b", count: 61)
    #expect(AppleDictationRecognizer.contextual([sixty, sixtyOne, "short"]) == [sixty, "short"])
  }

  @Test func atMostAHundredAreKept() {
    let strings = (0..<150).map { "session \($0)" }
    let kept = AppleDictationRecognizer.contextual(strings)
    #expect(kept.count == 100)
    #expect(kept.first == "session 0")
    #expect(kept.last == "session 99")
  }

  /// Duplicates do not use up the hundred places.
  @Test func duplicatesDoNotCountAgainstTheLimit() {
    let strings = Array(repeating: "Drakar", count: 200) + ["Cadence"]
    #expect(AppleDictationRecognizer.contextual(strings) == ["Drakar", "Cadence"])
  }

  @Test func theInitKeepsOnlyWhatTheAnalyzerIsGiven() {
    let recognizer = AppleDictationRecognizer(
      language: "fr", contextualStrings: [" Drakar ", String(repeating: "x", count: 61)])
    #expect(recognizer.contextualStrings == ["Drakar"])
    #expect(recognizer.language == "fr")
  }

  struct Broken: Error, Equatable {}

  /// The results' own error over the analyzer's, and a cancellation is never a failure: the
  /// deadline cancels a stream that would not end, and its text so far is the text.
  @Test func aFinishReportsTheResultsFailureFirst() {
    #expect(
      AppleDictationRecognizer.failure(results: Broken(), finalizing: CancellationError())
        as? Broken == Broken())
    #expect(
      AppleDictationRecognizer.failure(results: CancellationError(), finalizing: Broken())
        as? Broken == Broken())
    #expect(
      AppleDictationRecognizer.failure(results: CancellationError(), finalizing: nil) == nil)
    #expect(AppleDictationRecognizer.failure(results: nil, finalizing: nil) == nil)
  }
}
