import AVFoundation
import AudioModels

/// Audio as Basic Pitch hears it: one channel, the mean of the two as librosa makes it, at
/// 22.05 kHz.
enum BasicPitchInput {
  static func mono22k(_ audio: StereoAudio) throws -> [Float] {
    guard audio.count > 0 else { return [] }
    var mono = [Float](repeating: 0, count: audio.count)
    for i in 0..<audio.count { mono[i] = (audio.left[i] + audio.right[i]) / 2 }
    guard
      let source = AVAudioFormat(
        commonFormat: .pcmFormatFloat32, sampleRate: StereoAudio.sampleRate, channels: 1,
        interleaved: false),
      let target = AVAudioFormat(
        commonFormat: .pcmFormatFloat32, sampleRate: Double(BasicPitchDecoding.sampleRate),
        channels: 1, interleaved: false),
      let converter = AVAudioConverter(from: source, to: target),
      let input = AVAudioPCMBuffer(pcmFormat: source, frameCapacity: AVAudioFrameCount(mono.count)),
      let output = AVAudioPCMBuffer(pcmFormat: target, frameCapacity: 65_536),
      let inputChannel = input.floatChannelData
    else { throw TranscriptionError.unreadableAudio }
    converter.sampleRateConverterQuality = AVAudioQuality.max.rawValue
    input.frameLength = AVAudioFrameCount(mono.count)
    mono.withUnsafeBufferPointer { inputChannel[0].update(from: $0.baseAddress!, count: $0.count) }

    // As StereoAudio(contentsOf:) does: one output buffer's worth per call, appended, until
    // the converter says it is done.
    var result: [Float] = []
    result.reserveCapacity(mono.count / 2 + 1)
    var fed = false
    convert: while true {
      output.frameLength = 0
      var error: NSError?
      let status = converter.convert(to: output, error: &error) { _, state in
        if fed {
          state.pointee = .endOfStream
          return nil
        }
        fed = true
        state.pointee = .haveData
        return input
      }
      switch status {
      case .haveData, .endOfStream, .inputRanDry:
        if let data = output.floatChannelData {
          result.append(
            contentsOf: UnsafeBufferPointer(start: data[0], count: Int(output.frameLength)))
        }
        if status != .haveData { break convert }
      case .error:
        throw error ?? TranscriptionError.unreadableAudio
      @unknown default:
        throw TranscriptionError.unreadableAudio
      }
    }
    return result
  }
}
