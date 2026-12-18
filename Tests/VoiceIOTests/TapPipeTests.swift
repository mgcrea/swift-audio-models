@preconcurrency import AVFoundation
import Synchronization
import Testing

@testable import VoiceIO

@Suite("TapPipe")
struct TapPipeTests {
  private func format(_ sampleRate: Double, _ channels: AVAudioChannelCount) throws
    -> AVAudioFormat
  {
    try #require(
      AVAudioFormat(
        commonFormat: .pcmFormatFloat32, sampleRate: sampleRate, channels: channels,
        interleaved: false))
  }

  /// One second of input in 100 ms buffers, whatever the microphone delivers, comes out as
  /// about one second of 16 kHz mono: the converter keeps its state from buffer to buffer.
  @Test(
    arguments: [(48_000.0, 2), (44_100.0, 1), (16_000.0, 1)] as [(Double, AVAudioChannelCount)])
  func convertsAnyInputTo16kMono(sampleRate: Double, channels: AVAudioChannelCount) throws {
    let input = try format(sampleRate, channels)
    let output = try format(16_000, 1)
    let frames = Mutex(0)
    let formats = Mutex([AVAudioFormat]())
    let pipe = TapPipe(
      from: input, to: output,
      feed: { buffer in
        frames.withLock { $0 += Int(buffer.frameLength) }
        formats.withLock { $0.append(buffer.format) }
      })

    let perBuffer = AVAudioFrameCount(sampleRate / 10)
    for _ in 0..<10 {
      let buffer = try #require(AVAudioPCMBuffer(pcmFormat: input, frameCapacity: perBuffer))
      buffer.frameLength = perBuffer
      pipe.receive(buffer)
    }

    let fed = frames.withLock { $0 }
    #expect(fed > 15_500 && fed <= 16_000, "got \(fed) frames")
    #expect(formats.withLock { $0 }.allSatisfy { $0 == output })
  }

  /// Each buffer's level is measured on the input, before conversion.
  @Test func reportsEachBuffersLevel() async throws {
    let input = try format(48_000, 1)
    let (levels, continuation) = AsyncStream<Float>.makeStream()
    let pipe = TapPipe(from: input, to: try format(16_000, 1), feed: { _ in }, levels: continuation)

    let buffer = try #require(AVAudioPCMBuffer(pcmFormat: input, frameCapacity: 4_800))
    buffer.frameLength = 4_800
    let samples = try #require(buffer.floatChannelData?[0])
    for index in 0..<4_800 { samples[index] = index.isMultiple(of: 2) ? 0.5 : -0.5 }
    pipe.receive(buffer)
    continuation.finish()

    var heard = [Float]()
    for await level in levels { heard.append(level) }
    #expect(heard.count == 1)
    #expect(abs((heard.first ?? 0) - -6.0206) < 0.001)
  }

  /// A format no converter takes from float PCM: a made-up format id.
  private func unconvertible() throws -> AVAudioFormat {
    var description = AudioStreamBasicDescription(
      mSampleRate: 16_000, mFormatID: 0x6E6F_7065, mFormatFlags: 0, mBytesPerPacket: 4,
      mFramesPerPacket: 1, mBytesPerFrame: 4, mChannelsPerFrame: 1, mBitsPerChannel: 32,
      mReserved: 0)
    return try #require(AVAudioFormat(streamDescription: &description))
  }

  private func buffer(_ format: AVAudioFormat, frames: AVAudioFrameCount) throws
    -> AVAudioPCMBuffer
  {
    let buffer = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames))
    buffer.frameLength = frames
    return buffer
  }

  /// Equal formats are the identity: each buffer is handed over as it came.
  @Test func equalFormatsPassBuffersThrough() throws {
    let input = try format(16_000, 1)
    let fed = Mutex([AVAudioPCMBuffer]())
    let pipe = try TapPipe.checked(
      from: input, to: try format(16_000, 1), feed: { buffer in fed.withLock { $0.append(buffer) } }
    )
    #expect(pipe.convertsFormats)
    let sent = try buffer(input, frames: 1_600)
    pipe.receive(sent)
    #expect(fed.withLock { $0.count == 1 && $0[0] === sent })
  }

  /// A pair no converter takes is not the identity: the checked pipe refuses it, so a capture
  /// fails at once instead of opening the microphone for a consumer that hears nothing.
  @Test func anUnsupportedConversionIsThrown() throws {
    let input = try format(48_000, 2)
    let output = try unconvertible()
    #expect(throws: UnsupportedAudioConversion(from: input, to: output)) {
      _ = try TapPipe.checked(from: input, to: output, feed: { _ in })
    }
    #expect(UnsupportedAudioConversion(from: input, to: output).input == "48000.0 Hz, 2 ch, lpcm")
    #expect(UnsupportedAudioConversion(from: input, to: output).output == "16000.0 Hz, 1 ch, nope")
  }

  /// The unchecked init, which callers already use, drops every buffer for such a pair rather
  /// than hand the consumer buffers in a format it did not ask for; levels still come.
  @Test func theUncheckedInitDropsBuffersItCannotConvert() async throws {
    let input = try format(48_000, 1)
    let fed = Mutex(0)
    let (levels, continuation) = AsyncStream<Float>.makeStream()
    let pipe = TapPipe(
      from: input, to: try unconvertible(), feed: { _ in fed.withLock { $0 += 1 } },
      levels: continuation)
    #expect(!pipe.convertsFormats)
    pipe.receive(try buffer(input, frames: 4_800))
    continuation.finish()
    var heard = 0
    for await _ in levels { heard += 1 }
    #expect(fed.withLock { $0 } == 0)
    #expect(heard == 1)
  }
}
