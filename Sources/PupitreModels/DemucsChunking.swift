import Accelerate

/// Running Demucs over a whole song, as `demucs.separate` does it: normalise by the mono mix,
/// cut fixed-length chunks with a 25% overlap, weight each chunk with a triangle, and divide
/// by the summed weights. The model itself is a closure, so the Core ML and MLX separators
/// share this and it is tested without a model.
enum DemucsChunking {
  /// What a model returned for one chunk: adds the first `count` samples of one stem's
  /// channel, times `weights`, into `destination` from `start`.
  typealias ChunkOutput = (
    _ stem: Int, _ channel: Int, _ count: Int, _ weights: [Float],
    _ destination: UnsafeMutableBufferPointer<Float>, _ start: Int
  ) throws -> Void

  /// Separates `audio` with `predict`, which gets one normalised chunk (left then right,
  /// `segment` samples each, the tail zero-padded) and returns its stems in `names` order.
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
    let offsets = offsets(total: total, segment: segment)
    let weights = weights(segment: segment)
    // One array per stem per channel, filled chunk by chunk, de-normalised in place below and
    // moved into the result — never duplicated into a second, equally large structure.
    var left = [[Float]](repeating: [Float](repeating: 0, count: total), count: stemCount)
    var right = [[Float]](repeating: [Float](repeating: 0, count: total), count: stemCount)
    var weightSum = [Float](repeating: 0, count: total)
    var chunk = [Float](repeating: 0, count: 2 * segment)

    for (index, offset) in offsets.enumerated() {
      try Task.checkCancellation()
      let count = min(segment, total - offset)
      chunk.withUnsafeMutableBufferPointer { buffer in
        for (channel, samples) in [audio.left, audio.right].enumerated() {
          fill(
            buffer, at: channel * segment, segment: segment, from: samples, offset: offset,
            mean: mean, std: std)
        }
      }
      let output = try await predict(chunk)
      for stem in 0..<stemCount {
        try left[stem].withUnsafeMutableBufferPointer { destination in
          try output(stem, 0, count, weights, destination, offset)
        }
        try right[stem].withUnsafeMutableBufferPointer { destination in
          try output(stem, 1, count, weights, destination, offset)
        }
      }
      addWeights(weights, count: count, into: &weightSum, at: offset)
      progress(index + 1, offsets.count)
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

  /// Writes one channel of a model input chunk into `destination` at `base`: `count` samples
  /// of the song from `offset`, normalised as `(x - mean) / std`, then zeros up to `segment`.
  /// The same two operations the scalar form does, in the same order, through vDSP: a Debug
  /// build runs a per-sample Swift loop an order of magnitude slower than Release.
  static func fill(
    _ destination: UnsafeMutableBufferPointer<Float>, at base: Int, segment: Int,
    from samples: [Float], offset: Int, mean: Float, std: Float
  ) {
    let count = min(segment, samples.count - offset)
    let target = destination.baseAddress! + base
    var shift = -mean
    var divisor = std
    samples.withUnsafeBufferPointer { source in
      vDSP_vsadd(source.baseAddress! + offset, 1, &shift, target, 1, vDSP_Length(count))
    }
    vDSP_vsdiv(target, 1, &divisor, target, 1, vDSP_Length(count))
    if count < segment {
      (target + count).update(repeating: 0, count: segment - count)
    }
  }

  /// Adds the first `count` weights into `sum` at `start`.
  static func addWeights(_ weights: [Float], count: Int, into sum: inout [Float], at start: Int) {
    sum.withUnsafeMutableBufferPointer { sum in
      let target = sum.baseAddress! + start
      vDSP_vadd(target, 1, weights, 1, target, 1, vDSP_Length(count))
    }
  }

  /// Adds `count` samples of one stem and channel from a model output laid out as
  /// (batch, stem, channel, sample) with any `strides`, times `weights`, into `destination`
  /// starting at `start`. Float32, what the shipped packages return, goes through vDSP.
  static func accumulate(
    _ source: UnsafeBufferPointer<Float>, strides: [Int], stem: Int, channel: Int, count: Int,
    weights: [Float], into destination: UnsafeMutableBufferPointer<Float>, at start: Int
  ) {
    let base = stem * strides[1] + channel * strides[2]
    let target = destination.baseAddress! + start
    vDSP_vma(
      source.baseAddress! + base, vDSP_Stride(strides[3]), weights, 1, target, 1, target, 1,
      vDSP_Length(count))
  }

  /// The same for any other element type (the FP16 package's Float16), one sample at a time.
  static func accumulate<T: BinaryFloatingPoint>(
    _ source: UnsafeBufferPointer<T>, strides: [Int], stem: Int, channel: Int, count: Int,
    weights: [Float], into destination: UnsafeMutableBufferPointer<Float>, at start: Int
  ) {
    let base = stem * strides[1] + channel * strides[2]
    let step = strides[3]
    for i in 0..<count {
      destination[start + i] += Float(source[base + i * step]) * weights[i]
    }
  }
}
