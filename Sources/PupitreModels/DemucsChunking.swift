import Accelerate

/// The pure half of running Demucs over a whole song, as `demucs.separate` does it: normalise
/// by the mono mix, cut fixed-length chunks with a 25% overlap, weight each chunk with a
/// triangle, and divide by the summed weights. Kept apart from Core ML so it is tested without
/// a model.
enum DemucsChunking {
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
