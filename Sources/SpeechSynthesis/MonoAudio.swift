import AVFoundation
import AudioModels
import Foundation

/// One channel of audio: what `SpeechSynthesizer` speaks (24 kHz), and how it reads a voice's
/// reference clip. AudioModels has `StereoAudio` at 44.1 kHz for the separators and no mono
/// type or WAV writer, so this is new rather than built on it.
public struct MonoAudio: Equatable, Sendable {
  public let samples: [Float]
  public let sampleRate: Double

  public init(samples: [Float], sampleRate: Double) {
    precondition(sampleRate > 0, "a sample rate is positive")
    self.samples = samples
    self.sampleRate = sampleRate
  }

  public var duration: Double { Double(samples.count) / sampleRate }

  /// Any file AVFoundation reads, its channels averaged, at `sampleRate`. Reads the whole file:
  /// meant for clips, not hours.
  public init(contentsOf url: URL, sampleRate: Double = 24_000) throws {
    let file: AVAudioFile
    do {
      file = try AVAudioFile(forReading: url)
    } catch {
      throw AudioDecodingError.unreadable
    }
    let source = file.processingFormat
    let channels = Int(source.channelCount)
    var mono = [Float](repeating: 0, count: Int(file.length))
    var read = 0
    while read < mono.count {
      // A single read is not guaranteed to fill a buffer; each chunk is copied at its offset.
      guard
        let chunk = AVAudioPCMBuffer(
          pcmFormat: source, frameCapacity: AVAudioFrameCount(mono.count - read))
      else { throw AudioDecodingError.unreadable }
      try file.read(into: chunk)
      guard chunk.frameLength > 0, let data = chunk.floatChannelData else {
        throw AudioDecodingError.unreadable
      }
      for channel in 0..<channels {
        for frame in 0..<Int(chunk.frameLength) {
          mono[read + frame] += data[channel][frame] / Float(channels)
        }
      }
      read += Int(chunk.frameLength)
    }
    self.init(
      samples: try Self.resample(mono, from: source.sampleRate, to: sampleRate),
      sampleRate: sampleRate)
  }

  /// `samples` from one rate to another through AVAudioConverter, as many calls as it takes.
  static func resample(_ samples: [Float], from source: Double, to target: Double) throws
    -> [Float]
  {
    guard source != target, !samples.isEmpty else { return samples }
    guard
      let input = AVAudioFormat(standardFormatWithSampleRate: source, channels: 1),
      let output = AVAudioFormat(standardFormatWithSampleRate: target, channels: 1),
      let converter = AVAudioConverter(from: input, to: output),
      let buffer = AVAudioPCMBuffer(
        pcmFormat: input, frameCapacity: AVAudioFrameCount(samples.count)),
      let chunk = AVAudioPCMBuffer(pcmFormat: output, frameCapacity: 65_536)
    else { throw AudioDecodingError.unreadable }
    buffer.frameLength = AVAudioFrameCount(samples.count)
    samples.withUnsafeBufferPointer {
      buffer.floatChannelData![0].update(from: $0.baseAddress!, count: samples.count)
    }
    var result: [Float] = []
    var fed = false
    while true {
      chunk.frameLength = 0
      var error: NSError?
      let status = converter.convert(to: chunk, error: &error) { _, state in
        if fed {
          state.pointee = .endOfStream
          return nil
        }
        fed = true
        state.pointee = .haveData
        return buffer
      }
      if status == .error { throw error ?? AudioDecodingError.unreadable }
      result += UnsafeBufferPointer(
        start: chunk.floatChannelData![0], count: Int(chunk.frameLength))
      if status != .haveData { return result }
    }
  }

  /// 16-bit PCM WAV, mono, clipped to [-1, 1]: what Finder and QuickTime play.
  public func writeWAV(to url: URL) throws {
    let rate = UInt32(sampleRate.rounded())
    var data = Data()
    func append<T: FixedWidthInteger>(_ value: T) {
      withUnsafeBytes(of: value.littleEndian) { data.append(contentsOf: $0) }
    }
    let payload = UInt32(samples.count * 2)
    data.append(contentsOf: Array("RIFF".utf8))
    append(36 + payload)
    data.append(contentsOf: Array("WAVEfmt ".utf8))
    append(UInt32(16))
    append(UInt16(1))  // PCM
    append(UInt16(1))  // mono
    append(rate)
    append(rate * 2)  // bytes per second
    append(UInt16(2))  // bytes per frame
    append(UInt16(16))
    data.append(contentsOf: Array("data".utf8))
    append(payload)
    for sample in samples {
      let clipped = sample.isNaN ? 0 : max(-1, min(1, sample))
      append(Int16((clipped * Float(Int16.max)).rounded()))
    }
    try data.write(to: url, options: .atomic)
  }
}
