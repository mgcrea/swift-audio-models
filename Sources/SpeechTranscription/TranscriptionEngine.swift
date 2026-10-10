import Foundation

/// Where an engine reads its audio from.
///
/// An hour of 16 kHz mono Float32 is 230 MB in memory. A URL lets the engine stream from
/// disk instead, so long files are never decoded into one buffer.
public enum AudioSource: Sendable {
  case file(URL)
  case samples([Float], sampleRate: Int)

  public var fileURL: URL? {
    if case .file(let url) = self { return url }
    return nil
  }
}

/// Fractional progress, injected by the caller and clamped to 0...1.
///
/// Engines report progress and return a final result; they do not vend streams, so each
/// caller owns the one stream that reaches its interface.
public struct ProgressSink: Sendable {
  private let emit: @Sendable (Double) -> Void

  public init(_ emit: @escaping @Sendable (Double) -> Void) { self.emit = emit }

  public func callAsFunction(_ fraction: Double) {
    emit(min(1, max(0, fraction)))
  }

  public static let ignore = ProgressSink { _ in }
}

/// Which engine and model made a transcription, carried into its output so a caller can
/// tell whether a re-run would change anything.
public struct EngineDescriptor: Sendable, Hashable {
  public let engineID: String
  public let modelID: String
  public let displayName: String

  public init(engineID: String, modelID: String, displayName: String) {
    self.engineID = engineID
    self.modelID = modelID
    self.displayName = displayName
  }

  public static let appleSpeech = EngineDescriptor(
    engineID: "apple.speech", modelID: "apple.speech", displayName: "Apple Speech")
}

public struct TranscriptionRequest: Sendable {
  public var audio: AudioSource
  public var languageHint: LanguageCode?
  /// The only languages the audio can be in, when the caller knows. Empty means any. Weaker
  /// than `languageHint`, which wins when both are set.
  public var expectedLanguages: Set<LanguageCode>
  public var progress: ProgressSink

  public init(
    audio: AudioSource,
    languageHint: LanguageCode? = nil,
    expectedLanguages: Set<LanguageCode> = [],
    progress: ProgressSink = .ignore
  ) {
    self.audio = audio
    self.languageHint = languageHint
    self.expectedLanguages = expectedLanguages
    self.progress = progress
  }
}

public struct TranscriptionOutput: Sendable {
  public var text: String
  /// Word timings. Empty when the engine produced none: a caller falls back to `segments`.
  public var words: [TimedWord]
  /// The engine's own coarser chunks: for Apple Speech, each result it finalized.
  public var segments: [TimedWord]
  public var confidence: Float?
  public var audioDuration: TimeInterval
  public var processingTime: TimeInterval
  public var detectedLanguage: LanguageCode?
  public var descriptor: EngineDescriptor

  public init(
    text: String,
    words: [TimedWord],
    segments: [TimedWord] = [],
    confidence: Float? = nil,
    audioDuration: TimeInterval,
    processingTime: TimeInterval,
    detectedLanguage: LanguageCode? = nil,
    descriptor: EngineDescriptor
  ) {
    self.text = text
    self.words = words
    self.segments = segments
    self.confidence = confidence
    self.audioDuration = audioDuration
    self.processingTime = processingTime
    self.detectedLanguage = detectedLanguage
    self.descriptor = descriptor
  }
}

/// Recognizes speech.
public protocol TranscriptionEngine: Sendable {
  var descriptor: EngineDescriptor { get }

  /// Loads what the engine needs. Idempotent, and `transcribe` works without it: calling it
  /// first only moves the first run's wait earlier.
  func prepare() async throws

  func transcribe(_ request: TranscriptionRequest) async throws -> TranscriptionOutput
}
