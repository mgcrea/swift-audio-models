import AudioModels
import Foundation
import MLX

/// Hybrid Transformer Demucs's forward pass on one segment, in MLX. A port of demucs 4.1.0
/// (`HTDemucs.forward` and the layers it uses, MIT, Meta Platforms) for the configuration
/// `htdemucs` and `htdemucs_6s` ship with:
/// - complex-as-channels spectrogram (`cac`), no Wiener filtering;
/// - no group norms in the encoders and decoders, two-layer DConv branches;
/// - a cross-transformer with sine positional embeddings, `norm_first`, `norm_out` and layer
///   scale, and no bottom channels.
///
/// The weights are the PyTorch `state_dict` names with convolutions in MLX's channel-last
/// layout, as `Models/htdemucs-6s-mlx/export.py` writes them. Tensors are channel-last
/// throughout: the frequency branch is (B, Fr, T, C), the time branch (B, L, C).
///
/// Checked layer by layer against PyTorch at 100–126 dB, and at 86–122 dB per stem on a
/// real chunk (pupitre/docs/spikes/2026-09-27-htdemucs-mlx). Holds no mutable state:
/// everything that depends only on the segment length is computed once, in `init`.
final class HTDemucsNetwork {
  static let nfft = 4096
  static let hop = 1024
  static let heads = 8

  let sources: Int
  let segment: Int
  private let depth: Int
  private let transformerLayers: Int
  private let w: [String: MLXArray]
  /// Periodic Hann, as `torch.hann_window`.
  private let window: MLXArray
  /// Gathers for `spec`: the two reflect pads, then the STFT frames.
  private let padIndices: MLXArray
  private let centerIndices: MLXArray
  private let frameIndices: MLXArray
  /// The overlap-added squared window `ispec` divides by, (1, frames + 3, hop).
  private let envelope: MLXArray
  /// The transformer's positional embeddings, (T × Fr, C) and (T, C).
  private let embedding2d: MLXArray
  private let embedding1d: MLXArray

  /// Throws `SeparationError.unexpectedModel` unless the weights are exactly the tensors this
  /// port reads: a missing one, or one for a feature it does not implement (encoder norms,
  /// DConv LSTM or attention, bottom channels), is refused here rather than mis-run.
  init(weights: [String: MLXArray], segment: Int) throws {
    func count(_ key: (Int) -> String) -> Int {
      var n = 0
      while weights[key(n)] != nil { n += 1 }
      return n
    }
    depth = count { "encoder.\($0).conv.weight" }
    transformerLayers = count { "crosstransformer.layers.\($0).norm1.weight" }
    let expected = Self.expectedKeys(depth: depth, layers: transformerLayers) { prefix in
      count { "\(prefix).dconv.layers.\($0).0.weight" }
    }
    guard depth > 0, transformerLayers > 0, Set(weights.keys) == expected,
      let timeOut = weights["tdecoder.\(depth - 1).conv_tr.bias"],
      let freqOut = weights["decoder.\(depth - 1).conv_tr.bias"],
      let channels = weights["crosstransformer.norm_in.weight"]?.dim(0)
    else { throw SeparationError.unexpectedModel("not an HTDemucs this version runs") }
    sources = timeOut.dim(0) / 2
    guard freqOut.dim(0) == sources * 4, segment > 0, channels % 4 == 0 else {
      throw SeparationError.unexpectedModel("its layers disagree on their sizes")
    }
    self.segment = segment
    w = weights

    let (nfft, hop) = (Self.nfft, Self.hop)
    window = MLXArray(
      (0..<nfft).map { Float(0.5 - 0.5 * cos(2 * Double.pi * Double($0) / Double(nfft))) })
    let le = (segment + hop - 1) / hop
    let pad = hop / 2 * 3
    padIndices = Self.reflectIndices(length: segment, left: pad, right: pad + le * hop - segment)
    let paddedLength = le * hop + 2 * pad
    centerIndices = Self.reflectIndices(length: paddedLength, left: nfft / 2, right: nfft / 2)
    let frames = 1 + paddedLength / hop  // torch.stft: 1 + (paddedLength + nfft - nfft) / hop
    frameIndices = MLXArray(
      (0..<frames).flatMap { f in (0..<nfft).map { Int32(f * hop + $0) } }, [frames, nfft])
    let k = nfft / hop
    let squared = (window * window).reshaped(k, hop)
    var sum = MLXArray.zeros([frames + k - 1, hop])
    for j in 0..<k {
      sum = sum + padded(broadcast(squared[j], to: [frames, hop]), widths: [[j, k - 1 - j], 0])
    }
    envelope = sum.reshaped(1, -1, hop)
    // The bottom of the network: frequencies divided by 4 per level, time frames unchanged;
    // the time branch divided by 4 per level, rounded up.
    var timeLength = segment
    for _ in 0..<depth { timeLength = (timeLength + 3) / 4 }
    embedding2d = Self.embedding2d(channels: channels, height: (nfft / 2) >> (2 * depth), width: le)
    embedding1d = Self.embedding1d(length: timeLength, channels: channels)
    eval(window, padIndices, centerIndices, frameIndices, envelope, embedding2d, embedding1d)
  }

  /// Every tensor name the forward pass reads, for `depth` levels, `layers` transformer layers
  /// and each prefix's DConv depth.
  private static func expectedKeys(
    depth: Int, layers: Int, dconvDepth: (String) -> Int
  ) -> Set<String> {
    var keys: Set<String> = ["freq_emb"]
    func affine(_ name: String) { keys.formUnion(["\(name).weight", "\(name).bias"]) }
    func dconv(_ prefix: String) {
      for d in 0..<dconvDepth(prefix) {
        let l = "\(prefix).dconv.layers.\(d)"
        for part in ["0", "1", "3", "4"] { affine("\(l).\(part)") }
        keys.insert("\(l).6.scale")
      }
    }
    for i in 0..<depth {
      for prefix in ["encoder.\(i)", "tencoder.\(i)"] {
        affine("\(prefix).conv")
        affine("\(prefix).rewrite")
        dconv(prefix)
      }
      for prefix in ["decoder.\(i)", "tdecoder.\(i)"] {
        affine("\(prefix).conv_tr")
        affine("\(prefix).rewrite")
        dconv(prefix)
      }
    }
    affine("crosstransformer.norm_in")
    affine("crosstransformer.norm_in_t")
    for i in 0..<layers {
      for branch in ["layers", "layers_t"] {
        let l = "crosstransformer.\(branch).\(i)"
        let attention = i % 2 == 0 ? "self_attn" : "cross_attn"
        keys.formUnion(["\(l).\(attention).in_proj_weight", "\(l).\(attention).in_proj_bias"])
        affine("\(l).\(attention).out_proj")
        for name in ["linear1", "linear2", "norm1", "norm2", "norm_out"] { affine("\(l).\(name)") }
        if i % 2 == 1 { affine("\(l).norm3") }
        keys.formUnion(["\(l).gamma_1.scale", "\(l).gamma_2.scale"])
      }
    }
    return keys
  }

  /// Indices reflecting `length` samples by `left` and `right`, without repeating the edge,
  /// as `F.pad(mode="reflect")`.
  private static func reflectIndices(length n: Int, left: Int, right: Int) -> MLXArray {
    MLXArray(
      (0..<left).map { Int32(left - $0) } + (0..<n).map { Int32($0) }
        + (0..<right).map { Int32(n - 2 - $0) })
  }

  private func p(_ name: String) -> MLXArray {
    guard let a = w[name] else { preconditionFailure("missing weight \(name)") }
    return a
  }

  private func has(_ name: String) -> Bool { w[name] != nil }

  // MARK: - Building blocks

  /// Exact (erf) GELU, as `F.gelu`.
  private func gelu(_ x: MLXArray) -> MLXArray { x * 0.5 * (1 + erf(x * Float(0.5.squareRoot()))) }

  /// GLU over the channel (last) axis: the first half times the sigmoid of the second.
  private func glu(_ x: MLXArray) -> MLXArray {
    let (a, b) = x.split(axis: -1)
    return a * sigmoid(b)
  }

  /// GroupNorm with one group: statistics over every non-batch axis, affine per channel.
  private func groupNorm1(_ x: MLXArray, _ name: String) -> MLXArray {
    let axes = Array(1..<x.ndim)
    let mean = x.mean(axes: axes, keepDims: true)
    let variance = x.variance(axes: axes, keepDims: true)
    return (x - mean) * rsqrt(variance + 1e-5) * p(name + ".weight") + p(name + ".bias")
  }

  private func conv1(
    _ x: MLXArray, _ name: String, stride: Int = 1, padding: Int = 0, dilation: Int = 1
  ) -> MLXArray {
    conv1d(x, p(name + ".weight"), stride: stride, padding: padding, dilation: dilation)
      + p(name + ".bias")
  }

  private func conv2(_ x: MLXArray, _ name: String, stride: IntOrPair = 1, padding: IntOrPair = 0)
    -> MLXArray
  {
    conv2d(x, p(name + ".weight"), stride: stride, padding: padding) + p(name + ".bias")
  }

  /// DConv: residual branches with dilation 1, 2, 4…, on (N, L, C).
  private func dconv(_ x: MLXArray, _ prefix: String) -> MLXArray {
    var x = x
    var d = 0
    while has("\(prefix).dconv.layers.\(d).0.weight") {
      let l = "\(prefix).dconv.layers.\(d)"
      let dilation = 1 << d
      var y = conv1(x, l + ".0", padding: dilation, dilation: dilation)
      y = gelu(groupNorm1(y, l + ".1"))
      y = glu(groupNorm1(conv1(y, l + ".3"), l + ".4"))
      x = x + y * p(l + ".6.scale")
      d += 1
    }
    return x
  }

  /// DConv on a frequency-branch tensor, each frequency row on its own, as PyTorch folds the
  /// frequencies into the batch.
  private func dconvFreq(_ y: MLXArray, _ prefix: String) -> MLXArray {
    let (b, fr, t, c) = (y.dim(0), y.dim(1), y.dim(2), y.dim(3))
    return dconv(y.reshaped(b * fr, t, c), prefix).reshaped(b, fr, t, c)
  }

  // MARK: - Encoders and decoders

  private func encodeFreq(_ x: MLXArray, _ i: Int) -> MLXArray {
    let n = "encoder.\(i)"
    let y = dconvFreq(gelu(conv2(x, n + ".conv", stride: [4, 1], padding: [2, 0])), n)
    return glu(conv2(y, n + ".rewrite"))
  }

  private func encodeTime(_ x: MLXArray, _ i: Int) -> MLXArray {
    let n = "tencoder.\(i)"
    var x = x
    let length = x.dim(1)
    if length % 4 != 0 { x = padded(x, widths: [0, [0, 4 - length % 4], 0]) }
    let y = dconv(gelu(conv1(x, n + ".conv", stride: 4, padding: 2)), n)
    return glu(conv1(y, n + ".rewrite"))
  }

  private func decodeFreq(_ x: MLXArray, skip: MLXArray, _ i: Int) -> MLXArray {
    let n = "decoder.\(i)"
    let y = dconvFreq(glu(conv2(x + skip, n + ".rewrite", padding: [1, 1])), n)
    var z = convTransposed2d(y, p(n + ".conv_tr.weight"), stride: [4, 1]) + p(n + ".conv_tr.bias")
    z = z[0..., 2..<(z.dim(1) - 2)]
    return i == depth - 1 ? z : gelu(z)
  }

  private func decodeTime(_ x: MLXArray, skip: MLXArray, length: Int, _ i: Int) -> MLXArray {
    let n = "tdecoder.\(i)"
    let y = dconv(glu(conv1(x + skip, n + ".rewrite", padding: 1)), n)
    var z = convTransposed1d(y, p(n + ".conv_tr.weight"), stride: 4) + p(n + ".conv_tr.bias")
    z = z[0..., 2..<(2 + length)]
    return i == depth - 1 ? z : gelu(z)
  }

  // MARK: - Transformer

  private func linear(_ x: MLXArray, _ name: String) -> MLXArray {
    matmul(x, p(name + ".weight").T) + p(name + ".bias")
  }

  private func layerNorm(_ x: MLXArray, _ name: String) -> MLXArray {
    MLX.layerNorm(x, weight: p(name + ".weight"), bias: p(name + ".bias"), eps: 1e-5)
  }

  /// `nn.MultiheadAttention` with `in_proj` packing queries, keys and values.
  private func attention(_ q: MLXArray, _ kv: MLXArray, _ name: String) -> MLXArray {
    let weight = p(name + ".in_proj_weight")
    let bias = p(name + ".in_proj_bias")
    let d = q.dim(2)
    let headDim = d / Self.heads
    func project(_ x: MLXArray, _ k: Int) -> MLXArray {
      let rows = (k * d)..<((k + 1) * d)
      return (matmul(x, weight[rows].T) + bias[rows])
        .reshaped(x.dim(0), x.dim(1), Self.heads, headDim).transposed(0, 2, 1, 3)
    }
    let o = scaledDotProductAttention(
      queries: project(q, 0), keys: project(kv, 1), values: project(kv, 2),
      scale: 1 / Float(headDim).squareRoot(), mask: nil)
    return linear(o.transposed(0, 2, 1, 3).reshaped(q.dim(0), q.dim(1), d), name + ".out_proj")
  }

  private func feedForward(_ x: MLXArray, _ l: String) -> MLXArray {
    linear(gelu(linear(x, l + ".linear1")), l + ".linear2")
  }

  private func selfLayer(_ x: MLXArray, _ l: String) -> MLXArray {
    let h = layerNorm(x, l + ".norm1")
    var x = x + attention(h, h, l + ".self_attn") * p(l + ".gamma_1.scale")
    x = x + feedForward(layerNorm(x, l + ".norm2"), l) * p(l + ".gamma_2.scale")
    return groupNorm1(x, l + ".norm_out")
  }

  private func crossLayer(_ q: MLXArray, _ k: MLXArray, _ l: String) -> MLXArray {
    let attended = attention(
      layerNorm(q, l + ".norm1"), layerNorm(k, l + ".norm2"), l + ".cross_attn")
    var x = q + attended * p(l + ".gamma_1.scale")
    x = x + feedForward(layerNorm(x, l + ".norm3"), l) * p(l + ".gamma_2.scale")
    return groupNorm1(x, l + ".norm_out")
  }

  /// `create_2d_sin_embedding` as (T × Fr, C), token t × Fr + f, in float32 as PyTorch
  /// computes it.
  private static func embedding2d(channels c: Int, height fr: Int, width t: Int) -> MLXArray {
    let half = c / 2
    var pe = [Float](repeating: 0, count: t * fr * c)
    for j in stride(from: 0, to: half, by: 2) {
      let div = Float(exp(Double(j) * -(log(10000.0) / Double(half))))
      for ti in 0..<t {
        for fi in 0..<fr {
          let base = (ti * fr + fi) * c
          pe[base + j] = sin(Float(ti) * div)
          pe[base + j + 1] = cos(Float(ti) * div)
          pe[base + half + j] = sin(Float(fi) * div)
          pe[base + half + j + 1] = cos(Float(fi) * div)
        }
      }
    }
    return MLXArray(pe, [t * fr, c])
  }

  /// `create_sin_embedding` with no shift, as (T, C).
  private static func embedding1d(length t: Int, channels c: Int) -> MLXArray {
    let half = c / 2
    var pe = [Float](repeating: 0, count: t * c)
    for a in 0..<half {
      let period = pow(Float(10000), Float(a) / Float(half - 1))
      for ti in 0..<t {
        let phase = Float(ti) / period
        pe[ti * c + a] = cos(phase)
        pe[ti * c + half + a] = sin(phase)
      }
    }
    return MLXArray(pe, [t, c])
  }

  private func crossTransformer(_ x: MLXArray, _ xt: MLXArray) -> (MLXArray, MLXArray) {
    let (b, fr, t1, c) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
    var x = x.transposed(0, 2, 1, 3).reshaped(b, t1 * fr, c)
    x = layerNorm(x, "crosstransformer.norm_in") + embedding2d
    var xt = layerNorm(xt, "crosstransformer.norm_in_t") + embedding1d
    for i in 0..<transformerLayers {
      let l = "crosstransformer.layers.\(i)"
      let lt = "crosstransformer.layers_t.\(i)"
      if i % 2 == 0 {
        x = selfLayer(x, l)
        xt = selfLayer(xt, lt)
      } else {
        let old = x
        x = crossLayer(x, xt, l)
        xt = crossLayer(xt, old, lt)
      }
    }
    return (x.reshaped(b, t1, fr, c).transposed(0, 2, 1, 3), xt)
  }

  // MARK: - Spectrogram

  /// `HTDemucs._spec`: (C, segment) audio to a complex (C, nfft / 2, ⌈segment / hop⌉)
  /// spectrogram, as `torch.stft` with a periodic Hann window, `normalized=True` and
  /// `center=True`.
  private func spec(_ x: MLXArray) -> MLXArray {
    let le = (segment + Self.hop - 1) / Self.hop
    let padded = x.take(padIndices, axis: -1).take(centerIndices, axis: -1)
    let framed = padded.take(frameIndices, axis: -1) * window
    let z = rfft(framed, axis: -1) / Float(Double(Self.nfft).squareRoot())
    return z.transposed(0, 2, 1)[0..., 0..<(Self.nfft / 2), 2..<(2 + le)]
  }

  /// `HTDemucs._ispec`: complex (N, nfft / 2, frames) to (N, segment) audio, as `torch.istft`
  /// with `normalized=True` and `center=True`, then HTDemucs's crop.
  private func ispec(_ z: MLXArray) -> MLXArray {
    let (nfft, hop) = (Self.nfft, Self.hop)
    let z = padded(z, widths: [0, [0, 1], [2, 2]]).transposed(0, 2, 1)  // (N, frames, bins)
    let n = z.dim(0)
    let frames = z.dim(1)
    let y = irfft(z, n: nfft, axis: -1) * Float(Double(nfft).squareRoot()) * window
    // Overlap-add with hop = nfft / 4: cut each frame into four hops and shift each one into
    // place, then divide by the squared window overlap-added the same way.
    let k = nfft / hop
    let hops = y.reshaped(n, frames, k, hop)
    var sum = MLXArray.zeros([n, frames + k - 1, hop])
    for j in 0..<k {
      sum = sum + padded(hops[0..., 0..., j], widths: [0, [j, k - 1 - j], 0])
    }
    let audio = (sum / envelope).reshaped(n, -1)
    // `center=True` drops nfft / 2, then HTDemucs drops its own padding.
    let start = nfft / 2 + hop / 2 * 3
    return audio[0..., start..<(start + segment)]
  }

  // MARK: - Forward

  /// One segment: `mix` (2, segment), already normalised by the caller as `demucs.separate`
  /// does. Returns (sources, 2, segment), lazily: the caller evaluates it.
  func callAsFunction(_ mix: MLXArray) -> MLXArray {
    precondition(mix.shape == [2, segment], "one stereo segment of \(segment) samples")
    let z = spec(mix)
    let (fq, t) = (z.dim(1), z.dim(2))
    // Complex as channels, [left re, left im, right re, right im], channel-last.
    var x = stacked(
      [z[0].realPart(), z[0].imaginaryPart(), z[1].realPart(), z[1].imaginaryPart()], axis: -1
    )[.newAxis]
    let mean = x.mean()
    let std = sqrt(x.variance(ddof: 1))
    x = (x - mean) / (1e-5 + std)
    let meanT = mix.mean()
    let stdT = sqrt(mix.variance(ddof: 1))
    var xt = ((mix - meanT) / (1e-5 + stdT)).T[.newAxis]

    var saved: [MLXArray] = []
    var savedT: [MLXArray] = []
    var lengthsT: [Int] = []
    for i in 0..<depth {
      lengthsT.append(xt.dim(1))
      xt = encodeTime(xt, i)
      savedT.append(xt)
      x = encodeFreq(x, i)
      if i == 0 { x = x + p("freq_emb").reshaped(1, -1, 1, x.dim(3)) }
      saved.append(x)
    }
    (x, xt) = crossTransformer(x, xt)
    for i in 0..<depth {
      x = decodeFreq(x, skip: saved.removeLast(), i)
      xt = decodeTime(xt, skip: savedT.removeLast(), length: lengthsT.removeLast(), i)
    }
    // Frequency branch: channel s × 4 + c × 2 + (re, im), to a complex (S × 2, Fr, T).
    x = (x * std + mean)[0].reshaped(fq, t, sources * 2, 2).transposed(2, 0, 1, 3)
    let frequencyAudio = ispec(x[.ellipsis, 0] + x[.ellipsis, 1].asImaginary())
    // Time branch: channel s × 2 + c.
    let timeAudio = (xt[0] * stdT + meanT).T
    return (timeAudio + frequencyAudio).reshaped(sources, 2, segment)
  }
}
