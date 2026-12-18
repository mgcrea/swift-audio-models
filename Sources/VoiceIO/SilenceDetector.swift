import Foundation

/// When a dictation has ended, decided from the microphone's level alone.
///
/// Moved from Cadence's CadenceKit, which ported it from Armada, where it decides when a
/// spoken question is over.
///
/// **Why not Speech's `SpeechDetector`.** Armada's 2026-09-15 spike fed it a
/// recorded question with results requested and it reported nothing at all. A
/// level threshold needs no model, behaves the same on every Mac, and can be
/// tested here without a microphone.
///
/// **The rules.** Nothing counts until the level first rises above
/// `speechThreshold`: a dictation that has not started cannot have ended. After
/// that, `silenceDuration` below the threshold ends it. `noSpeechTimeout` gives
/// up on a press followed by nothing, and `maximumDuration` ends one that never
/// pauses, so a noisy room cannot hold the microphone open.
///
/// The values are Armada's and untuned: a loud room runs to the limit, and a
/// very quiet voice may be cut off. They are parameters so that tuning them is
/// a change of numbers, not of code.
public struct SilenceDetector: Sendable {
  public enum Verdict: Equatable, Sendable {
    case listening
    /// Speech was heard and has stopped.
    case ended
    /// Nothing was said.
    case gaveUp
    /// Still talking at `maximumDuration`.
    case limitReached
  }

  public var speechThreshold: Float
  public var silenceDuration: TimeInterval
  public var noSpeechTimeout: TimeInterval
  public var maximumDuration: TimeInterval

  private var startedAt: TimeInterval?
  private var heardSpeech = false
  private var quietSince: TimeInterval?

  public init(
    speechThreshold: Float = -42,
    silenceDuration: TimeInterval = 1.5,
    noSpeechTimeout: TimeInterval = 6,
    maximumDuration: TimeInterval = 120
  ) {
    self.speechThreshold = speechThreshold
    self.silenceDuration = silenceDuration
    self.noSpeechTimeout = noSpeechTimeout
    self.maximumDuration = maximumDuration
  }

  /// Feed one level reading, in dBFS, taken at `time` seconds on any monotonic
  /// clock.
  public mutating func feed(level: Float, at time: TimeInterval) -> Verdict {
    let start = startedAt ?? time
    startedAt = start
    if time - start >= maximumDuration { return .limitReached }
    let loud = level > speechThreshold

    if !heardSpeech {
      if loud {
        heardSpeech = true
      } else {
        return time - start >= noSpeechTimeout ? .gaveUp : .listening
      }
    }
    if loud {
      quietSince = nil
      return .listening
    }
    let quiet = quietSince ?? time
    quietSince = quiet
    return time - quiet >= silenceDuration ? .ended : .listening
  }

  /// The RMS level of samples in -1...1, in dBFS, floored at -160 for silence.
  public static func level(of samples: some Collection<Float>) -> Float {
    guard !samples.isEmpty else { return -160 }
    let meanSquare = samples.reduce(Float(0)) { $0 + $1 * $1 } / Float(samples.count)
    guard meanSquare > 0 else { return -160 }
    return max(-160, 10 * log10(meanSquare))
  }
}
