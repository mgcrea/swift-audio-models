import Accelerate
import AudioModels

/// Running Demucs over a whole song as demucs 4's `separate` does it with `--shifts 0`:
/// normalise by the mono mix, then `apply_model(split=True, overlap=0.25)`, which cuts
/// fixed-length chunks with a 25% overlap, weights each chunk with a triangle, and divides by
/// the summed weights. The model itself is a closure, so the Core ML and MLX separators share
/// this and it is tested without a model.
///
/// Two details are demucs' own and easy to get wrong, because a simpler scheme passes every
/// test that compares Swift with a script written to match the Swift:
///
/// - A chunk that runs past the end of the song is *centred* in the model's window
///   (`TensorChunk.padded`): the window starts half the shortfall before the chunk, so the
///   model sees real audio on its left and zeros only past the song's end, and the chunk's
///   samples are read back from the middle of the output (`center_trim`). Every chunk whose
///   offset lies within a segment of the end is one of these, and there can be two.
/// - Its triangle is still the first `count` weights, rising only: demucs trims the output
///   first and weights what is left from the start of the triangle.
///
/// Not followed: the shift trick (`shifts=1`, demucs' default), which pads by half a second
/// and offsets the song by a *random* amount, so its output differs from run to run; and the
/// standard deviation, which demucs takes with N - 1 and vDSP with N, a relative difference of
/// one over twice the song's length.
enum DemucsChunking {
  /// What a model returned for one chunk: adds `count` samples of one stem's channel, read
  /// from sample `from` of the model's output, times `weights`, into `destination` from
  /// `start`.
  typealias ChunkOutput = (
    _ stem: Int, _ channel: Int, _ from: Int, _ count: Int, _ weights: [Float],
    _ destination: UnsafeMutableBufferPointer<Float>, _ start: Int
  ) throws -> Void

  /// One model call. The song's samples `offset ..< offset + count` are this chunk's share of
  /// the result; the model sees them inside a `segment`-long window that begins at song
  /// sample `start`, which is negative when the window begins before the song.
  struct Window: Equatable {
    var offset: Int
    var count: Int
    var start: Int
    /// Where the chunk's own samples sit in the window, and so in the model's output.
    var lead: Int { offset - start }
  }

  /// Separates `audio` with `predict`, which gets one normalised window (left then right,
  /// `segment` samples each, zeros wherever it reaches past the song) and returns its stems
  /// in `names` order.
  static func separate(
    _ audio: StereoAudio, names: [String], segment: Int,
    progress: @Sendable (Int, Int) -> Void,
    predict: (_ chunk: [Float]) async throws -> ChunkOutput
  ) async throws -> Stems {
    let total = audio.count
    let stemCount = names.count
    guard total > 0 else {
      return Stems(names: names, audio: names.map { _ in StereoAudio(left: [], right: []) })
    }
    let (mean, std) = normalisation(left: audio.left, right: audio.right)
    let windows = windows(total: total, segment: segment)
    let weights = weights(segment: segment)
    // One array per stem per channel, filled chunk by chunk, de-normalised in place below and
    // moved into the result — never duplicated into a second, equally large structure.
    var left = [[Float]](repeating: [Float](repeating: 0, count: total), count: stemCount)
    var right = [[Float]](repeating: [Float](repeating: 0, count: total), count: stemCount)
    var weightSum = [Float](repeating: 0, count: total)
    var chunk = [Float](repeating: 0, count: 2 * segment)

    for (index, window) in windows.enumerated() {
      try Task.checkCancellation()
      chunk.withUnsafeMutableBufferPointer { buffer in
        for (channel, samples) in [audio.left, audio.right].enumerated() {
          fill(
            buffer, at: channel * segment, segment: segment, from: samples,
            start: window.start, mean: mean, std: std)
        }
      }
      let output = try await predict(chunk)
      let (from, count, offset) = (window.lead, window.count, window.offset)
      for stem in 0..<stemCount {
        try left[stem].withUnsafeMutableBufferPointer { destination in
          try output(stem, 0, from, count, weights, destination, offset)
        }
        try right[stem].withUnsafeMutableBufferPointer { destination in
          try output(stem, 1, from, count, weights, destination, offset)
        }
      }
      addWeights(weights, count: count, into: &weightSum, at: offset)
      progress(index + 1, windows.count)
    }

    // De-normalise in place (divide by the summed weights, then undo the global mix
    // normalisation) and move each channel straight into its `StereoAudio`: `left[stem]` and
    // `right[stem]` are read once each and never written again, so this is a reference move
    // under copy-on-write, not a second full-size copy of the song.
    var stems: [StereoAudio] = []
    stems.reserveCapacity(stemCount)
    for stem in 0..<stemCount {
      denormalise(&left[stem], weightSum: weightSum, mean: mean, std: std)
      denormalise(&right[stem], weightSum: weightSum, mean: mean, std: std)
      stems.append(StereoAudio(left: left[stem], right: right[stem]))
    }
    return Stems(names: names, audio: stems)
  }

  /// `channel = channel / weightSum * std + mean`, entirely in place through raw pointers:
  /// `vDSP_vdiv` and `vDSP_vsmsa` both read a position before they write it, so the same
  /// buffer standing in as both source and destination is safe, and no second array of the
  /// song's length is ever allocated.
  private static func denormalise(
    _ channel: inout [Float], weightSum: [Float], mean: Float, std: Float
  ) {
    channel.withUnsafeMutableBufferPointer { buffer in
      weightSum.withUnsafeBufferPointer { sum in
        vDSP_vdiv(
          sum.baseAddress!, 1, buffer.baseAddress!, 1, buffer.baseAddress!, 1,
          vDSP_Length(buffer.count))
      }
      var scale = std
      var shift = mean
      vDSP_vsmsa(
        buffer.baseAddress!, 1, &scale, &shift, buffer.baseAddress!, 1, vDSP_Length(buffer.count))
    }
  }

  static func offsets(total: Int, segment: Int, overlap: Double = 0.25) -> [Int] {
    guard total > 0, segment > 0 else { return [] }
    let stride = max(1, Int((1 - overlap) * Double(segment)))
    return Array(Swift.stride(from: 0, to: total, by: stride))
  }

  /// The model call at each offset, placed as `TensorChunk(mix, offset, segment)
  /// .padded(segment)` places it: a full chunk is its own window; a short one is centred, its
  /// window starting `(segment - count) / 2` samples early (Swift's `/` and Python's `//`
  /// agree on a non-negative number).
  static func windows(total: Int, segment: Int, overlap: Double = 0.25) -> [Window] {
    offsets(total: total, segment: segment, overlap: overlap).map { offset in
      let count = min(segment, total - offset)
      return Window(offset: offset, count: count, start: offset - (segment - count) / 2)
    }
  }

  /// 1, 2, …, n/2, n/2, …, 2, 1, scaled so the peak is 1.
  static func weights(segment: Int) -> [Float] {
    let half = segment / 2
    var w = (0..<segment).map { i in Float(i < half ? i + 1 : segment - i) }
    let peak = w.max() ?? 1
    vDSP.divide(w, peak, result: &w)
    return w
  }

  /// Mean and standard deviation of the mono mix, the standard deviation clamped away from
  /// zero so silence does not produce NaN.
  static func normalisation(left: [Float], right: [Float]) -> (mean: Float, std: Float) {
    guard !left.isEmpty else { return (0, 1e-8) }
    let mono = vDSP.multiply(0.5, vDSP.add(left, right))
    var mean: Float = 0
    var std: Float = 0
    vDSP_normalize(mono, 1, nil, 1, &mean, &std, vDSP_Length(mono.count))
    return (mean, max(std, 1e-8))
  }

  /// Writes one channel of a model input window into `destination` at `base`: the song's
  /// samples `start ..< start + segment`, normalised as `(x - mean) / std`, with zeros for any
  /// position before the song's first sample or past its last. The same two operations the
  /// scalar form does, in the same order, through vDSP: a Debug build runs a per-sample Swift
  /// loop an order of magnitude slower than Release.
  static func fill(
    _ destination: UnsafeMutableBufferPointer<Float>, at base: Int, segment: Int,
    from samples: [Float], start: Int, mean: Float, std: Float
  ) {
    let target = destination.baseAddress! + base
    // The song's part of the window, clamped so a window wholly outside it is all zeros.
    let first = min(max(0, start), samples.count)
    let end = max(first, min(samples.count, start + segment))
    let before = min(segment, first - start)
    let count = min(segment - before, end - first)
    if before > 0 { target.update(repeating: 0, count: before) }
    if count > 0 {
      var shift = -mean
      var divisor = std
      samples.withUnsafeBufferPointer { source in
        vDSP_vsadd(source.baseAddress! + first, 1, &shift, target + before, 1, vDSP_Length(count))
      }
      vDSP_vsdiv(target + before, 1, &divisor, target + before, 1, vDSP_Length(count))
    }
    let after = segment - before - count
    if after > 0 { (target + before + count).update(repeating: 0, count: after) }
  }

  /// Adds the first `count` weights into `sum` at `start`.
  static func addWeights(_ weights: [Float], count: Int, into sum: inout [Float], at start: Int) {
    sum.withUnsafeMutableBufferPointer { sum in
      let target = sum.baseAddress! + start
      vDSP_vadd(target, 1, weights, 1, target, 1, vDSP_Length(count))
    }
  }

  /// Adds `count` samples of one stem and channel, from sample `from` of a model output laid
  /// out as (batch, stem, channel, sample) with any `strides`, times `weights`, into
  /// `destination` starting at `start`, through vDSP.
  static func accumulate(
    _ source: UnsafeBufferPointer<Float>, strides: [Int], stem: Int, channel: Int,
    from: Int = 0, count: Int, weights: [Float],
    into destination: UnsafeMutableBufferPointer<Float>, at start: Int
  ) {
    let base = stem * strides[1] + channel * strides[2] + from * strides[3]
    let target = destination.baseAddress! + start
    vDSP_vma(
      source.baseAddress! + base, vDSP_Stride(strides[3]), weights, 1, target, 1, target, 1,
      vDSP_Length(count))
  }
}
