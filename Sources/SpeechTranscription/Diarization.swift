import Foundation

/// A stretch of audio a diarizer attributed to one speaker, before any words are known.
///
/// `speakerKey` is engine-local: the offline pyannote pipeline emits "S1", "S2", and so on,
/// scoped to a single file, with no continuity across files. Never show S1 in one recording
/// as the same person as S1 in another.
public struct DiarizedTurn: Sendable, Hashable, Codable {
  public var speakerKey: String
  public var start: TimeInterval
  public var end: TimeInterval
  /// The diarizer's confidence in the segment, where it reports one.
  public var quality: Float?

  public init(speakerKey: String, start: TimeInterval, end: TimeInterval, quality: Float? = nil) {
    self.speakerKey = speakerKey
    self.start = start
    self.end = end
    self.quality = quality
  }

  public var duration: TimeInterval { end - start }
}

/// How many speakers the caller knows the audio holds.
///
/// Its synthesized `Codable` form is stored by apps, so the cases and labels must not be
/// renamed.
public enum SpeakerCountHint: Sendable, Hashable, Codable {
  case automatic
  case exactly(Int)
  case between(min: Int, max: Int)
}

public struct DiarizationRequest: Sendable {
  public var audio: AudioSource
  /// Constrains clustering when the caller knows the answer. Guessing high is worse than
  /// leaving it automatic: an over-specified count splits one speaker across two labels for the
  /// whole recording.
  public var speakerCount: SpeakerCountHint
  public var progress: ProgressSink

  public init(
    audio: AudioSource,
    speakerCount: SpeakerCountHint = .automatic,
    progress: ProgressSink = .ignore
  ) {
    self.audio = audio
    self.speakerCount = speakerCount
    self.progress = progress
  }
}

public struct DiarizationOutput: Sendable {
  public var turns: [DiarizedTurn]
  /// Per-speaker 256-d centroids, keyed by the engine-local speaker key. The raw material for
  /// recognizing a speaker across files.
  public var speakerCentroids: [String: [Float]]
  public var processingTime: TimeInterval
  public var descriptor: EngineDescriptor

  public init(
    turns: [DiarizedTurn],
    speakerCentroids: [String: [Float]] = [:],
    processingTime: TimeInterval,
    descriptor: EngineDescriptor
  ) {
    self.turns = turns
    self.speakerCentroids = speakerCentroids
    self.processingTime = processingTime
    self.descriptor = descriptor
  }
}

/// Attributes stretches of audio to speakers. Deliberately separate from `TranscriptionEngine`:
/// the two are unrelated pipelines in every SDK involved, and Apple Speech implements one and
/// not the other.
public protocol DiarizationEngine: Sendable {
  var descriptor: EngineDescriptor { get }
  func prepare() async throws
  func diarize(_ request: DiarizationRequest) async throws -> DiarizationOutput
}
