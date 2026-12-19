import AVFoundation
import AudioModels
import Foundation

/// Speech for the models here: 16 kHz mono Float32, the rate they were trained at.
enum SpeechAudio {
  static let sampleRate = 16_000.0

  /// Any file AVFoundation reads, its channels averaged and resampled to 16 kHz, a block at a
  /// time: an hour of 48 kHz stereo never sits in memory at its own rate (1.4 GB), only the
  /// result does (230 MB). `progress` hears the fraction read. Escaping because the block read
  /// for each block is called from AVAudioConverter's input block, which is typed escaping.
  static func read(_ url: URL, progress: @escaping (Double) -> Void = { _ in }) throws -> [Float] {
    let file: AVAudioFile
    do {
      file = try AVAudioFile(forReading: url)
    } catch {
      throw AudioDecodingError.unreadable
    }
    let source = file.processingFormat
    let channels = Int(source.channelCount)
    let block = AVAudioFrameCount(min(max(file.length, 1), 1 << 18))
    guard
      let input = AVAudioPCMBuffer(pcmFormat: source, frameCapacity: block),
      let monoFormat = AVAudioFormat(standardFormatWithSampleRate: source.sampleRate, channels: 1),
      let mono = AVAudioPCMBuffer(pcmFormat: monoFormat, frameCapacity: block),
      let target = AVAudioFormat(standardFormatWithSampleRate: sampleRate, channels: 1),
      let output = AVAudioPCMBuffer(pcmFormat: target, frameCapacity: 1 << 16)
    else { throw AudioDecodingError.unreadable }
    let converter =
      source.sampleRate == sampleRate ? nil : AVAudioConverter(from: monoFormat, to: target)

    var samples: [Float] = []
    samples.reserveCapacity(Int(Double(file.length) * sampleRate / source.sampleRate) + 1)
    var finished = false

    /// The next block, its channels averaged into `mono`; false at the end of the file.
    func nextBlock() throws -> Bool {
      // An hour takes seconds to decode; a cancelled job stops at the next block.
      try Task.checkCancellation()
      guard file.framePosition < file.length else { return false }
      // A read may stop short of the buffer; the next call carries on from there.
      try file.read(into: input, frameCount: block)
      let frames = Int(input.frameLength)
      guard frames > 0, let data = input.floatChannelData, let out = mono.floatChannelData
      else {
        // Empty before the end: truncated or corrupt. Shorter audio would pass for complete.
        throw AudioDecodingError.unreadable
      }
      let scale = 1 / Float(channels)
      for frame in 0..<frames {
        var sum: Float = 0
        for channel in 0..<channels { sum += data[channel][frame] }
        out[0][frame] = sum * scale
      }
      mono.frameLength = AVAudioFrameCount(frames)
      progress(Double(file.framePosition) / Double(max(file.length, 1)))
      return true
    }

    guard let converter else {
      while try nextBlock() {
        samples += UnsafeBufferPointer(
          start: mono.floatChannelData![0], count: Int(mono.frameLength))
      }
      return samples
    }

    var readError: Error?
    while true {
      output.frameLength = 0
      var error: NSError?
      let status = converter.convert(to: output, error: &error) { _, state in
        if finished {
          state.pointee = .endOfStream
          return nil
        }
        do {
          guard try nextBlock() else {
            finished = true
            state.pointee = .endOfStream
            return nil
          }
        } catch {
          readError = error
          finished = true
          state.pointee = .endOfStream
          return nil
        }
        state.pointee = .haveData
        return mono
      }
      if let readError { throw readError }
      if status == .error { throw error ?? AudioDecodingError.unreadable }
      samples += UnsafeBufferPointer(
        start: output.floatChannelData![0], count: Int(output.frameLength))
      if status == .endOfStream { return samples }
    }
  }

  /// Mono `samples` at `rate`, resampled to 16 kHz.
  static func resample(_ samples: [Float], from rate: Double) throws -> [Float] {
    guard rate != sampleRate, !samples.isEmpty else { return samples }
    guard
      let input = AVAudioFormat(standardFormatWithSampleRate: rate, channels: 1),
      let target = AVAudioFormat(standardFormatWithSampleRate: sampleRate, channels: 1),
      let converter = AVAudioConverter(from: input, to: target),
      let buffer = AVAudioPCMBuffer(
        pcmFormat: input, frameCapacity: AVAudioFrameCount(samples.count)),
      let output = AVAudioPCMBuffer(pcmFormat: target, frameCapacity: 1 << 16)
    else { throw AudioDecodingError.unreadable }
    buffer.frameLength = AVAudioFrameCount(samples.count)
    samples.withUnsafeBufferPointer {
      buffer.floatChannelData![0].update(from: $0.baseAddress!, count: samples.count)
    }
    var result: [Float] = []
    var fed = false
    while true {
      output.frameLength = 0
      var error: NSError?
      let status = converter.convert(to: output, error: &error) { _, state in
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
        start: output.floatChannelData![0], count: Int(output.frameLength))
      if status == .endOfStream { return result }
    }
  }
}
