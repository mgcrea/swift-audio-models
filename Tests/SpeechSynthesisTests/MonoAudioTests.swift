import AVFoundation
import AudioModels
import Foundation
import Testing

@testable import SpeechSynthesis

@Suite("Mono audio")
struct MonoAudioTests {
  private let temp = TempDir()

  private func sine(_ count: Int, rate: Double, amplitude: Float = 0.5) -> [Float] {
    (0..<count).map { amplitude * Float(sin(2 * Double.pi * 440 * Double($0) / rate)) }
  }

  @Test func aWAVRoundTripsWithin16BitPrecision() throws {
    let audio = MonoAudio(samples: sine(24_000, rate: 24_000), sampleRate: 24_000)
    let url = temp.url.appending(path: "round-trip.wav")
    try audio.writeWAV(to: url)
    let file = try AVAudioFile(forReading: url)
    #expect(file.fileFormat.sampleRate == 24_000)
    #expect(file.fileFormat.channelCount == 1)
    #expect(file.fileFormat.settings[AVLinearPCMBitDepthKey] as? Int == 16)
    let back = try MonoAudio(contentsOf: url, sampleRate: 24_000)
    #expect(back.samples.count == audio.samples.count)
    let worst = zip(back.samples, audio.samples).map { abs($0 - $1) }.max() ?? 1
    #expect(worst <= 1 / 32_767 + 1e-6, "\(worst)")
  }

  /// 44 bytes of header, then two bytes a sample, little-endian.
  @Test func theFileIsACanonicalWAV() throws {
    let url = temp.url.appending(path: "header.wav")
    try MonoAudio(samples: [0, 1, -1, 2, .nan], sampleRate: 24_000).writeWAV(to: url)
    let data = try Data(contentsOf: url)
    #expect(data.count == 44 + 10)
    #expect(String(decoding: data[0..<4], as: UTF8.self) == "RIFF")
    #expect(String(decoding: data[8..<16], as: UTF8.self) == "WAVEfmt ")
    let samples = data[44...].withUnsafeBytes { Array($0.bindMemory(to: Int16.self)) }
    // Out of range clips; NaN is silence.
    #expect(samples == [0, 32_767, -32_767, 32_767, 0])
  }

  @Test func silenceWritesAnEmptyButValidFile() throws {
    let url = temp.url.appending(path: "empty.wav")
    try MonoAudio(samples: [], sampleRate: 24_000).writeWAV(to: url)
    #expect(try MonoAudio(contentsOf: url).samples.isEmpty)
  }

  /// A stereo file is averaged, not reduced to its left channel.
  @Test func stereoIsAveraged() throws {
    let url = temp.url.appending(path: "stereo.wav")
    let format = try #require(AVAudioFormat(standardFormatWithSampleRate: 24_000, channels: 2))
    let buffer = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 2400))
    buffer.frameLength = 2400
    for frame in 0..<2400 {
      buffer.floatChannelData![0][frame] = 0.5
      buffer.floatChannelData![1][frame] = -0.1
    }
    do {
      let file = try AVAudioFile(forWriting: url, settings: format.settings)
      try file.write(from: buffer)
    }
    let mono = try MonoAudio(contentsOf: url)
    #expect(mono.samples.count == 2400)
    #expect(mono.samples.allSatisfy { abs($0 - 0.2) < 1e-6 })
  }

  @Test func otherRatesAreResampledTo24kHz() throws {
    let url = temp.url.appending(path: "48k.wav")
    try MonoAudio(samples: sine(48_000, rate: 48_000), sampleRate: 48_000).writeWAV(to: url)
    let mono = try MonoAudio(contentsOf: url)
    #expect(mono.sampleRate == 24_000)
    #expect(abs(mono.samples.count - 24_000) <= 2, "\(mono.samples.count)")
    #expect(abs(mono.duration - 1) < 0.001)
  }

  /// A voice clip may come as AAC, as Voice Memos and Cadence's recordings do.
  @Test func aCompressedClipDecodes() throws {
    let url = temp.url.appending(path: "clip.m4a")
    let format = try #require(AVAudioFormat(standardFormatWithSampleRate: 44_100, channels: 1))
    let buffer = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 44_100))
    buffer.frameLength = 44_100
    for (index, sample) in sine(44_100, rate: 44_100).enumerated() {
      buffer.floatChannelData![0][index] = sample
    }
    do {
      let file = try AVAudioFile(
        forWriting: url,
        settings: [
          AVFormatIDKey: kAudioFormatMPEG4AAC, AVSampleRateKey: 44_100,
          AVNumberOfChannelsKey: 1,
        ])
      try file.write(from: buffer)
    }
    let mono = try MonoAudio(contentsOf: url)
    #expect(abs(mono.duration - 1) < 0.1, "\(mono.duration)")
    let rms = sqrt(mono.samples.reduce(0) { $0 + Double($1 * $1) } / Double(mono.samples.count))
    #expect(rms > 0.2, "\(rms)")
  }

  @Test func aFileThatIsNotAudioIsUnreadable() throws {
    let url = temp.url.appending(path: "notes.txt")
    try Data("not audio".utf8).write(to: url)
    #expect(throws: AudioDecodingError.unreadable) { _ = try MonoAudio(contentsOf: url) }
  }
}
