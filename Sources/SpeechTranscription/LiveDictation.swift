@preconcurrency import AVFoundation
import Foundation

/// One dictation in progress: the microphone's buffers go in, words come out. Moved from
/// Cadence's CadenceEngines, where `finish` turned a failure into empty text; here it throws.
///
/// Closures rather than a protocol with a session type per engine, because the caller only
/// ever does four things with one and never needs to know which engine it is talking to.
///
/// **`feed` is called on the audio thread**, once per microphone buffer already converted to
/// `format`. It must stay cheap and never block: the engines here hand the buffer to a stream
/// and return.
public struct LiveDictation: Sendable {
  /// The format `feed` expects. The caller converts the microphone to it.
  public let format: AVAudioFormat
  public let feed: @Sendable (AVAudioPCMBuffer) -> Void
  /// Every revision of the words so far, each one replacing the last. Ends once `finish` or
  /// `cancel` has.
  public let partials: AsyncStream<String>
  /// Stop taking audio and return the final text: empty when nothing was heard, thrown when
  /// the engine failed (a `DictationError`, or `CancellationError` when the caller's task was
  /// cancelled).
  public let finish: @Sendable () async throws -> String
  /// Stop taking audio and drop it.
  public let cancel: @Sendable () async -> Void

  public init(
    format: AVAudioFormat,
    feed: @escaping @Sendable (AVAudioPCMBuffer) -> Void,
    partials: AsyncStream<String>,
    finish: @escaping @Sendable () async throws -> String,
    cancel: @escaping @Sendable () async -> Void
  ) {
    self.format = format
    self.feed = feed
    self.partials = partials
    self.finish = finish
    self.cancel = cancel
  }
}

/// An engine that can take dictation.
///
/// `TranscriptionEngine` stays batch: its engines do not vend streams, and the file pipelines
/// depend on that. Dictation is a second, narrow door onto the same models.
public protocol DictationRecognizer: Sendable {
  /// Load what the first dictation needs, so pressing the shortcut does not wait on a model
  /// compile or a language's assets. Called when dictation is switched on.
  func warmUp() async throws
  /// Start a dictation. Audio fed before this returns does not exist.
  func start() async throws -> LiveDictation
}
