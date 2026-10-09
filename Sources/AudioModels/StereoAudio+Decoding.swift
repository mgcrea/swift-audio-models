import AVFoundation

public enum AudioDecodingError: Error, Equatable, LocalizedError {
  case unreadable

  public var errorDescription: String? { "That file couldn't be read as audio." }
}

extension StereoAudio {
  /// Any file AVFoundation reads, as 44.1 kHz stereo floats: what a `StemSeparator` takes. A
  /// mono file is copied to both channels. Reads the whole file into memory: an hour of
  /// stereo is about 1.3 GB, so a caller with long files should check the duration first.
  public init(contentsOf url: URL) throws {
    let file = try AVAudioFile(forReading: url)
    let source = file.processingFormat
    guard
      let input = AVAudioPCMBuffer(
        pcmFormat: source, frameCapacity: AVAudioFrameCount(file.length)),
      let target = AVAudioFormat(
        commonFormat: .pcmFormatFloat32, sampleRate: StereoAudio.sampleRate, channels: 2,
        interleaved: false),
      let converter = AVAudioConverter(from: source, to: target)
    else { throw AudioDecodingError.unreadable }
    // A single `AVAudioFile.read(into:)` call is not guaranteed to fill `input`: it can stop
    // partway through, and a further call fills the buffer with just the next chunk instead
    // of appending to what is already there. Reading into a fresh chunk buffer each time and
    // copying its channels into `input` at the right offset accounts for both.
    guard let channels = input.floatChannelData else { throw AudioDecodingError.unreadable }
    var read: AVAudioFramePosition = 0
    while read < file.length {
      guard
        let chunk = AVAudioPCMBuffer(
          pcmFormat: source, frameCapacity: AVAudioFrameCount(file.length - read))
      else { throw AudioDecodingError.unreadable }
      try file.read(into: chunk)
      // A read that comes back empty before the file is exhausted means the file is
      // truncated or corrupt: reporting shorter audio instead of failing would feed Demucs
      // a silently incomplete song.
      guard chunk.frameLength > 0, let chunkChannels = chunk.floatChannelData else {
        throw AudioDecodingError.unreadable
      }
      for c in 0..<Int(source.channelCount) {
        (channels[c] + Int(read)).update(
          from: chunkChannels[c], count: Int(chunk.frameLength))
      }
      read += AVAudioFramePosition(chunk.frameLength)
    }
    input.frameLength = AVAudioFrameCount(read)
    if source.channelCount == 1 { converter.channelMap = [0, 0] }

    // `convert(to:error:withInputFrom:)` fills at most one buffer's worth of output per
    // call: with a fixed-size `output`, a long song needs several calls, each appended to
    // the result, until the converter reports `.endOfStream` (or `.inputRanDry`, once the
    // input has already been handed over and it still has nothing left to give). A single
    // call and reading `output.frameLength` once, as if the whole file always fit, silently
    // drops every frame past the first buffer.
    guard
      let output = AVAudioPCMBuffer(pcmFormat: target, frameCapacity: 65_536)
    else { throw AudioDecodingError.unreadable }
    var left: [Float] = []
    var right: [Float] = []
    var fed = false
    convertLoop: while true {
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
          let n = Int(output.frameLength)
          left.append(contentsOf: UnsafeBufferPointer(start: data[0], count: n))
          right.append(contentsOf: UnsafeBufferPointer(start: data[1], count: n))
        }
        if status != .haveData { break convertLoop }
      case .error:
        throw error ?? AudioDecodingError.unreadable
      @unknown default:
        throw AudioDecodingError.unreadable
      }
    }
    self.init(left: left, right: right)
  }
}
