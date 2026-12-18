@preconcurrency import AVFoundation
import Foundation

/// The audio thread's half of a capture: each microphone buffer converted to the format its
/// consumer takes, and its level measured. Moved from Cadence, which ported it from Armada.
///
/// `@unchecked Sendable` because the converter is only ever touched from the tap's own thread,
/// one buffer at a time. Public so a test can feed it the formats a changed input brings. The
/// tap's closure is built here, in a nonisolated type, so an app's default main-actor isolation
/// never claims it and traps when the audio thread calls it.
public final class TapPipe: @unchecked Sendable {
  private let converter: AVAudioConverter?
  private let outputFormat: AVAudioFormat
  private let feed: @Sendable (AVAudioPCMBuffer) -> Void
  private let levels: AsyncStream<Float>.Continuation?

  /// `feed` gets each buffer in `outputFormat`, on the audio thread; `levels` each buffer's
  /// level in dBFS (`SilenceDetector.level(of:)`), measured on the input before conversion.
  public init(
    from inputFormat: AVAudioFormat, to outputFormat: AVAudioFormat,
    feed: @escaping @Sendable (AVAudioPCMBuffer) -> Void,
    levels: AsyncStream<Float>.Continuation? = nil
  ) {
    self.converter =
      inputFormat == outputFormat ? nil : AVAudioConverter(from: inputFormat, to: outputFormat)
    self.outputFormat = outputFormat
    self.feed = feed
    self.levels = levels
  }

  /// The block to install as the input node's tap.
  public func block() -> AVAudioNodeTapBlock {
    { [self] buffer, _ in receive(buffer) }
  }

  public func receive(_ buffer: AVAudioPCMBuffer) {
    if let levels, let channel = buffer.floatChannelData?[0] {
      levels.yield(
        SilenceDetector.level(
          of: UnsafeBufferPointer(start: channel, count: Int(buffer.frameLength))))
    }
    guard let converted = convert(buffer) else { return }
    feed(converted)
  }

  private func convert(_ buffer: AVAudioPCMBuffer) -> AVAudioPCMBuffer? {
    guard let converter else { return buffer }
    let ratio = outputFormat.sampleRate / buffer.format.sampleRate
    let capacity = AVAudioFrameCount((Double(buffer.frameLength) * ratio).rounded(.up)) + 1
    guard let converted = AVAudioPCMBuffer(pcmFormat: outputFormat, frameCapacity: capacity) else {
      return nil
    }
    let supplied = Flag()
    var error: NSError?
    let status = converter.convert(to: converted, error: &error) { _, inputStatus in
      if supplied.isSet {
        inputStatus.pointee = .noDataNow
        return nil
      }
      supplied.isSet = true
      inputStatus.pointee = .haveData
      return buffer
    }
    guard status != .error, converted.frameLength > 0 else { return nil }
    return converted
  }
}

/// Whether the converter's input block has handed over its one buffer. The block is called
/// synchronously, on the tap's thread.
private final class Flag: @unchecked Sendable {
  var isSet = false
}
