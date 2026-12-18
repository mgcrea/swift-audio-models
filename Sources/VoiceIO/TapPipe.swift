@preconcurrency import AVFoundation
import Foundation

/// The microphone's format cannot be converted to the one the consumer takes: `AVAudioConverter`
/// refuses the pair. Carries no words, like `DictationCapture.Failure`; its fields are for a
/// log, `"<rate> Hz, <channels> ch, <format id>"`.
public struct UnsupportedAudioConversion: Error, Equatable, Sendable {
  public let input: String
  public let output: String

  public init(input: String, output: String) {
    self.input = input
    self.output = output
  }

  init(from input: AVAudioFormat, to output: AVAudioFormat) {
    self.init(input: Self.describe(input), output: Self.describe(output))
  }

  static func describe(_ format: AVAudioFormat) -> String {
    let id = format.streamDescription.pointee.mFormatID
    let code = String(
      decoding: [24, 16, 8, 0].map { UInt8(truncatingIfNeeded: id >> $0) }, as: UTF8.self)
    return "\(format.sampleRate) Hz, \(format.channelCount) ch, \(code)"
  }
}

/// The audio thread's half of a capture: each microphone buffer converted to the format its
/// consumer takes, and its level measured. Moved from Cadence, which ported it from Armada.
///
/// `@unchecked Sendable` because the converter is only ever touched from the tap's own thread,
/// one buffer at a time. Public so a test can feed it the formats a changed input brings. The
/// tap's closure is built here, in a nonisolated type, so an app's default main-actor isolation
/// never claims it and traps when the audio thread calls it.
public final class TapPipe: @unchecked Sendable {
  /// What becomes of each buffer: handed over as it is (the formats are equal), converted, or
  /// dropped (no converter exists for the pair; only the non-throwing init gets here).
  private enum Conversion {
    case identity
    case converting(AVAudioConverter)
    case unsupported
  }

  private let conversion: Conversion
  private let outputFormat: AVAudioFormat
  private let feed: @Sendable (AVAudioPCMBuffer) -> Void
  private let levels: AsyncStream<Float>.Continuation?

  /// `feed` gets each buffer in `outputFormat`, on the audio thread; `levels` each buffer's
  /// level in dBFS (`SilenceDetector.level(of:)`), measured on the input before conversion.
  ///
  /// A pair of formats no converter takes feeds nothing, rather than handing `feed` buffers
  /// in a format it did not ask for; levels are still measured. `checked(from:to:feed:levels:)`
  /// throws instead, which is what a capture should use.
  public init(
    from inputFormat: AVAudioFormat, to outputFormat: AVAudioFormat,
    feed: @escaping @Sendable (AVAudioPCMBuffer) -> Void,
    levels: AsyncStream<Float>.Continuation? = nil
  ) {
    if inputFormat == outputFormat {
      conversion = .identity
    } else if let converter = AVAudioConverter(from: inputFormat, to: outputFormat) {
      conversion = .converting(converter)
    } else {
      conversion = .unsupported
    }
    self.outputFormat = outputFormat
    self.feed = feed
    self.levels = levels
  }

  /// The same, throwing `UnsupportedAudioConversion` when no converter takes the pair: the
  /// microphone would open and the consumer would hear nothing.
  public static func checked(
    from inputFormat: AVAudioFormat, to outputFormat: AVAudioFormat,
    feed: @escaping @Sendable (AVAudioPCMBuffer) -> Void,
    levels: AsyncStream<Float>.Continuation? = nil
  ) throws(UnsupportedAudioConversion) -> TapPipe {
    let pipe = TapPipe(from: inputFormat, to: outputFormat, feed: feed, levels: levels)
    guard pipe.convertsFormats else {
      throw UnsupportedAudioConversion(from: inputFormat, to: outputFormat)
    }
    return pipe
  }

  /// Whether buffers reach `feed`: false only for a pair of formats no converter takes.
  public var convertsFormats: Bool {
    if case .unsupported = conversion { return false }
    return true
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
    let converter: AVAudioConverter
    switch conversion {
    case .identity: return buffer
    case .unsupported: return nil
    case .converting(let made): converter = made
    }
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
