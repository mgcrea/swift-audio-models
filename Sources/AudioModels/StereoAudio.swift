import Foundation

/// Stereo audio at 44.1 kHz, one array per channel. The sample rate is a contract, not a
/// field: converting is the import step's job.
public struct StereoAudio: Equatable, Sendable {
  public static let sampleRate = 44_100.0

  public let left: [Float]
  public let right: [Float]

  public init(left: [Float], right: [Float]) {
    precondition(left.count == right.count, "channels must be the same length")
    self.left = left
    self.right = right
  }

  public var count: Int { left.count }
}
