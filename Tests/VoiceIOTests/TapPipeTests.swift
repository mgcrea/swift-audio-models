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
}
