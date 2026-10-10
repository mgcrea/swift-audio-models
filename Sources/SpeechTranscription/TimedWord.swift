import Foundation

/// A recognized word, or a coarser segment, with its place in the source audio.
///
/// Every time here is a `TimeInterval` in seconds. An engine converts into this type once,
/// on the way in, and nothing converts back.
public struct TimedWord: Sendable, Hashable, Codable {
  public var text: String
  public var start: TimeInterval
  public var end: TimeInterval
  /// Per-word confidence, where the engine reports one.
  public var confidence: Float?

  public init(text: String, start: TimeInterval, end: TimeInterval, confidence: Float? = nil) {
    self.text = text
    self.start = start
    self.end = end
    self.confidence = confidence
  }

  public var duration: TimeInterval { end - start }

  /// True for punctuation and blank tokens, which several engines emit with `start == end`.
  public var isInstantaneous: Bool { end <= start }
}
