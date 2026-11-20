import Foundation
import SpeechTranscription
import Testing

@testable import FluidAudioEngines

@Suite("Solo spans")
struct SoloSpansTests {
  typealias Span = SoloSpans.Span

  private func turn(_ key: String, _ start: TimeInterval, _ end: TimeInterval) -> DiarizedTurn {
    DiarizedTurn(speakerKey: key, start: start, end: end)
  }

  @Test func aSpanSharedWithAnotherSpeakerIsCutOut() {
    let spans = SoloSpans.spans(in: [turn("S1", 0, 6), turn("S2", 4, 9)])
    #expect(spans["S1"] == [Span(start: 0, end: 4)])
    #expect(spans["S2"] == [Span(start: 6, end: 9)])
  }

  @Test func aSpeakerWhoNeverTalksAloneForASecondHasNoSpans() {
    let spans = SoloSpans.spans(in: [turn("S1", 0, 10), turn("S2", 0.5, 1.2)])
    #expect(spans["S2"] == nil)
    #expect(spans["S1"] == [Span(start: 1.2, end: 10)])
  }

  @Test func theSameSpeakersTouchingTurnsAreOneSpan() {
    let spans = SoloSpans.spans(in: [turn("S1", 0, 0.6), turn("S1", 0.6, 1.4)])
    #expect(spans["S1"] == [Span(start: 0, end: 1.4)])
  }

  @Test func aLongSpanIsCutIntoEqualPiecesOfAtMostTheWindow() {
    let spans = SoloSpans.spans(in: [turn("S1", 0, 12)])
    #expect(spans["S1"] == [Span(start: 0, end: 6), Span(start: 6, end: 12)])
  }

  @Test func theLongestSpansAreKeptUpToTheLimit() {
    let turns = [turn("S1", 0, 2), turn("S1", 3, 8), turn("S1", 10, 13)]
    let spans = SoloSpans.spans(in: turns, limit: 2)
    #expect(spans["S1"] == [Span(start: 3, end: 8), Span(start: 10, end: 13)])
  }

  @Test func subtractingKeepsWhatFallsBetweenTheCuts() {
    let result = SoloSpans.subtracting(
      [Span(start: 1, end: 2), Span(start: 3, end: 4)], from: [Span(start: 0, end: 5)])
    #expect(result == [Span(start: 0, end: 1), Span(start: 2, end: 3), Span(start: 4, end: 5)])
  }

  @Test func theMeanOfVoicesIsPerDimension() {
    #expect(SpanVoiceEmbedder.mean([[1, 2], [3, 6]]) == [2, 4])
    #expect(SpanVoiceEmbedder.mean([]) == nil)
    #expect(SpanVoiceEmbedder.mean([[1], [1, 2]]) == nil)
  }

  @Test func aShortSpanIsRepeatedToFillTheWindow() {
    #expect(SpanVoiceEmbedder.tiled([1, 2, 3][...], length: 7) == [1, 2, 3, 1, 2, 3, 1])
  }
}
