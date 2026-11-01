import SpeechTranscription
import Testing

@testable import FluidAudioEngines

@Suite("Live segmenter")
struct LiveSegmenterTests {
  @Test func theTailIsWhatTheOpenUtteranceSaysSoFar() {
    var segmenter = LiveSegmenter()
    segmenter.tail("hello there")
    #expect(segmenter.transcript.settled.isEmpty)
    #expect(segmenter.transcript.tail == "hello there")
  }

  /// Samples at 16 kHz become seconds.
  @Test func aSettleAddsASegmentWithItsTimesAndClearsTheTail() {
    var segmenter = LiveSegmenter()
    segmenter.tail("hello")
    segmenter.settle("hello there", start: 0, end: 24_000)
    #expect(segmenter.transcript.settled == [LiveSegment(text: "hello there", start: 0, end: 1.5)])
    #expect(segmenter.transcript.tail == "")
  }

  @Test func anEmptySettleAddsNothing() {
    var segmenter = LiveSegmenter()
    segmenter.settle("hello there", start: 0, end: 24_000)
    segmenter.tail("and")
    segmenter.settle("  \n ", start: 24_000, end: 40_000)
    #expect(segmenter.transcript.settled.count == 1)
    #expect(segmenter.transcript.tail == "")
  }
}
