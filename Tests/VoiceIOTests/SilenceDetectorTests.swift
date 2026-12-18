import Testing

@testable import VoiceIO

@Suite("SilenceDetector")
struct SilenceDetectorTests {
  private let loud: Float = -20
  private let quiet: Float = -60

  @Test func nothingSaid_givesUp() {
    var detector = SilenceDetector()
    #expect(detector.feed(level: quiet, at: 0) == .listening)
    #expect(detector.feed(level: quiet, at: 3) == .listening)
    #expect(detector.feed(level: quiet, at: 6) == .gaveUp)
  }

  @Test func speechThenPause_ends() {
    var detector = SilenceDetector()
    #expect(detector.feed(level: loud, at: 0) == .listening)
    #expect(detector.feed(level: quiet, at: 1.0) == .listening)
    #expect(detector.feed(level: quiet, at: 2.4) == .listening)
    #expect(detector.feed(level: quiet, at: 2.5) == .ended)
  }

  @Test func speakingAgain_resetsThePause() {
    var detector = SilenceDetector()
    _ = detector.feed(level: loud, at: 0)
    _ = detector.feed(level: quiet, at: 1)
    _ = detector.feed(level: loud, at: 2)
    #expect(detector.feed(level: quiet, at: 3) == .listening)
    #expect(detector.feed(level: quiet, at: 4.4) == .listening)
    #expect(detector.feed(level: quiet, at: 4.5) == .ended)
  }

  @Test func neverPausing_reachesTheLimit() {
    var detector = SilenceDetector(maximumDuration: 45)
    #expect(detector.feed(level: loud, at: 0) == .listening)
    #expect(detector.feed(level: loud, at: 44) == .listening)
    #expect(detector.feed(level: loud, at: 45) == .limitReached)
  }

  /// Speech first heard late still counts: the no-speech timeout is for a press followed by
  /// nothing, not for one followed by a breath.
  @Test func speechBeforeTheTimeout_isNotGivenUpOn() {
    var detector = SilenceDetector()
    #expect(detector.feed(level: quiet, at: 0) == .listening)
    #expect(detector.feed(level: loud, at: 5.9) == .listening)
    #expect(detector.feed(level: quiet, at: 7) == .listening)
  }

  @Test func level_isRMSInDBFS() {
    #expect(SilenceDetector.level(of: [Float]()) == -160)
    #expect(SilenceDetector.level(of: [0, 0, 0] as [Float]) == -160)
    #expect(SilenceDetector.level(of: [1, -1] as [Float]) == 0)
    #expect(abs(SilenceDetector.level(of: [0.5, -0.5] as [Float]) - -6.0206) < 0.001)
  }
}
