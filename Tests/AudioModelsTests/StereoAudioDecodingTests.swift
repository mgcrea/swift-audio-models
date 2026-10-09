import AVFoundation
import Foundation
import Testing

@testable import AudioModels

/// Whatever file an app is handed becomes 44.1 kHz stereo before it reaches a separator.
@Suite("Audio decoding")
struct StereoAudioDecodingTests {
  private func writeTone(sampleRate: Double, channels: AVAudioChannelCount, seconds: Double)
    throws -> URL
  {
    let url = FileManager.default.temporaryDirectory.appending(path: "\(UUID()).caf")
    let format = try #require(
      AVAudioFormat(
        commonFormat: .pcmFormatFloat32, sampleRate: sampleRate, channels: channels,
        interleaved: false))
    let frames = AVAudioFrameCount(sampleRate * seconds)
    let buffer = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames))
    buffer.frameLength = frames
    for channel in 0..<Int(channels) {
      for i in 0..<Int(frames) {
        buffer.floatChannelData![channel][i] =
          0.5 * sin(2 * .pi * 440 * Float(i) / Float(sampleRate))
      }
    }
    let file = try AVAudioFile(forWriting: url, settings: format.settings)
    try file.write(from: buffer)
    return url
  }

  @Test func aMonoFileAtAnotherRateBecomesStereoAt44k() throws {
    let url = try writeTone(sampleRate: 22_050, channels: 1, seconds: 1)
    let audio = try StereoAudio(contentsOf: url)
    #expect(abs(audio.count - 44_100) < 64)
    #expect(audio.left == audio.right)
    #expect(audio.left.contains { abs($0) > 0.3 })
  }

  @Test func aStereo44kFileIsReadAsIs() throws {
    let url = try writeTone(sampleRate: 44_100, channels: 2, seconds: 0.5)
    let audio = try StereoAudio(contentsOf: url)
    #expect(audio.count == 22_050)
  }

  /// The converter fills a fixed-size output buffer several times over for a file this long;
  /// if a later buffer's frames were dropped instead of appended, this would come up short.
  @Test func aLongerFileNeedingResamplingKeepsItsWholeLength() throws {
    let url = try writeTone(sampleRate: 48_000, channels: 1, seconds: 12)
    let audio = try StereoAudio(contentsOf: url)
    #expect(abs(audio.count - 12 * 44_100) < 64)
  }

  /// Text is not audio: the caller gets an error to show, never empty audio.
  @Test func aFileThatIsNotAudioThrows() throws {
    let url = FileManager.default.temporaryDirectory.appending(path: "\(UUID().uuidString).wav")
    try Data("not audio".utf8).write(to: url)
    defer { try? FileManager.default.removeItem(at: url) }
    #expect(throws: (any Error).self) { try StereoAudio(contentsOf: url) }
  }
}
