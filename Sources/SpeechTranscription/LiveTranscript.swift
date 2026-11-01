import AVFoundation
import Foundation

/// One utterance a live engine has finished reading: its text, and where it sits in the audio
/// fed so far, in seconds from the first buffer.
public struct LiveSegment: Sendable, Hashable, Codable {
  public let text: String
  public let start: Double
  public let end: Double

  public init(text: String, start: Double, end: Double) {
    self.text = text
    self.start = start
    self.end = end
  }
}

/// A live transcript as it stands: the segments that will not change again, then the tail, a
/// reading of the utterance still open that the next update replaces. Empty when nobody is
/// speaking or the open utterance has not been read yet.
public struct LiveTranscript: Sendable, Hashable {
  public var settled: [LiveSegment]
  public var tail: String

  public init(settled: [LiveSegment] = [], tail: String = "") {
    self.settled = settled
    self.tail = tail
  }
}

/// One live transcription in progress: microphone buffers in, a transcript out as it grows.
///
/// **`feed` is called on the audio thread**, once per buffer already converted to `format`.
/// It copies the samples, hands them on and returns: it never waits on a model. A buffer in
/// another format is dropped.
///
/// `updates` carries every new transcript, newest only: a reader that falls behind skips to the
/// latest rather than queueing stale ones. It finishes when the session does.
///
/// `finish` stops taking audio, reads what was still open and returns the final transcript, its
/// tail empty. `cancel` stops taking audio and drops what was not settled, reading nothing more.
/// Each may be called more than once, and either after the other: whichever comes first decides.
public struct LiveSession: Sendable {
  public let format: AVAudioFormat
  public let feed: @Sendable (AVAudioPCMBuffer) -> Void
  public let updates: AsyncStream<LiveTranscript>
  public let finish: @Sendable () async -> LiveTranscript
  public let cancel: @Sendable () async -> Void

  public init(
    format: AVAudioFormat,
    feed: @escaping @Sendable (AVAudioPCMBuffer) -> Void,
    updates: AsyncStream<LiveTranscript>,
    finish: @escaping @Sendable () async -> LiveTranscript,
    cancel: @escaping @Sendable () async -> Void
  ) {
    self.format = format
    self.feed = feed
    self.updates = updates
    self.finish = finish
    self.cancel = cancel
  }
}
