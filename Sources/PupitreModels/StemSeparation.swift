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

/// A separator's output: one `StereoAudio` per named stem, in the model's output order.
public struct Stems: Sendable {
  public let names: [String]
  public let audio: [StereoAudio]

  public init(names: [String], audio: [StereoAudio]) {
    self.names = names
    self.audio = audio
  }

  public func audio(named name: String) -> StereoAudio? {
    names.firstIndex(of: name).map { audio[$0] }
  }
}

public protocol StemSeparator: Sendable {
  /// `progress` receives (chunks done, chunks total).
  func separate(_ audio: StereoAudio, progress: @escaping @Sendable (Int, Int) -> Void)
    async throws -> Stems
}

public enum SeparationError: Error, Equatable, LocalizedError {
  case unexpectedModel(String)

  public var errorDescription: String? {
    switch self {
    case .unexpectedModel(let detail): "The separation model isn't what Pupitre expects: \(detail)."
    }
  }
}
