import Foundation
@preconcurrency import MLX
import MLXNN

/// What the speech tokenizer encoder's transformer is. Mimi's transformer as Qwen3-TTS
/// configures it: pre-norm LayerNorm, no biases, layer scales, RoPE, an ungated GELU MLP.
struct MimiTransformerConfig {
  let dModel: Int
  let numHeads: Int
  let numLayers: Int
  let maxPeriod: Int
  let dimFeedforward: Int

  var headDim: Int { dModel / numHeads }
}

/// Rewritten from mlx-audio-swift's Mimi `Transformer.swift` (MIT, see NOTICE.txt) for a
/// one-shot encode, and corrected against Python mlx-audio 0.5.9, which the Qwen3-TTS
/// encoder was checked on: RoPE is not "traditional" (interleaved), the MLP's GELU is the tanh
/// approximation, and the attention is causal over the whole clip with no sliding window and
/// no cache. Property names are the weight keys.
final class MimiAttention: Module {
  private let config: MimiTransformerConfig
  private let scale: Float
  @ModuleInfo(key: "in_proj") var inProj: Linear
  @ModuleInfo(key: "out_proj") var outProj: Linear
  @ModuleInfo var rope: RoPE

  init(config: MimiTransformerConfig) {
    self.config = config
    scale = 1 / Float(config.headDim).squareRoot()
    _inProj.wrappedValue = Linear(config.dModel, 3 * config.dModel, bias: false)
    _outProj.wrappedValue = Linear(config.dModel, config.dModel, bias: false)
    _rope.wrappedValue = RoPE(
      dimensions: config.headDim, traditional: false, base: Float(config.maxPeriod))
  }

  /// `xs` is [batch, time, dModel].
  func callAsFunction(_ xs: MLXArray) -> MLXArray {
    let (b, t) = (xs.dim(0), xs.dim(1))
    let qkv = inProj(xs).reshaped(b, t, 3, config.numHeads, config.headDim)
    let q = rope(qkv[0..., 0..., 0].transposed(0, 2, 1, 3))
    let k = rope(qkv[0..., 0..., 1].transposed(0, 2, 1, 3))
    let v = qkv[0..., 0..., 2].transposed(0, 2, 1, 3)
    let out = MLXFast.scaledDotProductAttention(
      queries: q, keys: k, values: v, scale: scale, mask: t > 1 ? .causal : .none)
    return outProj(out.transposed(0, 2, 1, 3).reshaped(b, t, config.dModel))
  }
}

final class MimiMLP: Module {
  @ModuleInfo var linear1: Linear
  @ModuleInfo var linear2: Linear

  init(config: MimiTransformerConfig) {
    _linear1.wrappedValue = Linear(config.dModel, config.dimFeedforward, bias: false)
    _linear2.wrappedValue = Linear(config.dimFeedforward, config.dModel, bias: false)
  }

  func callAsFunction(_ xs: MLXArray) -> MLXArray {
    linear2(geluApproximate(linear1(xs)))
  }
}

final class MimiLayerScale: Module {
  var scale: MLXArray

  init(dim: Int) {
    scale = MLXArray.ones([dim])
  }

  func callAsFunction(_ xs: MLXArray) -> MLXArray { xs * scale }
}

final class MimiTransformerLayer: Module {
  @ModuleInfo var gating: MimiMLP
  @ModuleInfo var norm1: LayerNorm
  @ModuleInfo var norm2: LayerNorm
  @ModuleInfo(key: "layer_scale_1") var layerScale1: MimiLayerScale
  @ModuleInfo(key: "layer_scale_2") var layerScale2: MimiLayerScale
  @ModuleInfo(key: "self_attn") var selfAttn: MimiAttention

  init(config: MimiTransformerConfig) {
    _gating.wrappedValue = MimiMLP(config: config)
    _norm1.wrappedValue = LayerNorm(dimensions: config.dModel, eps: 1e-5)
    _norm2.wrappedValue = LayerNorm(dimensions: config.dModel, eps: 1e-5)
    _layerScale1.wrappedValue = MimiLayerScale(dim: config.dModel)
    _layerScale2.wrappedValue = MimiLayerScale(dim: config.dModel)
    _selfAttn.wrappedValue = MimiAttention(config: config)
  }

  func callAsFunction(_ xs: MLXArray) -> MLXArray {
    let x = xs + layerScale1(selfAttn(norm1(xs)))
    return x + layerScale2(gating(norm2(x)))
  }
}

final class MimiTransformer: Module {
  @ModuleInfo var layers: [MimiTransformerLayer]

  init(config: MimiTransformerConfig) {
    _layers.wrappedValue = (0..<config.numLayers).map { _ in MimiTransformerLayer(config: config) }
  }

  func callAsFunction(_ xs: MLXArray) -> MLXArray {
    layers.reduce(xs) { x, layer in layer(x) }
  }
}

/// The transformer between SEANet and the downsample, in conv layout ([batch, channels,
/// time] in and out). Qwen3-TTS's has no input or output projection.
final class MimiProjectedTransformer: Module {
  @ModuleInfo var transformer: MimiTransformer

  init(config: MimiTransformerConfig) {
    _transformer.wrappedValue = MimiTransformer(config: config)
  }

  func callAsFunction(_ xs: MLXArray) -> MLXArray {
    transformer(xs.swappedAxes(1, 2)).swappedAxes(1, 2)
  }
}
