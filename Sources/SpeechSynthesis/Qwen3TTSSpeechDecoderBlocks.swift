// swift-format-ignore-file
// Vendored from mlx-audio-swift 244458d (MIT, Copyright (c) 2025 Prince Canuma; see
// Resources/NOTICE.txt): Sources/MLXAudioTTS/Models/Qwen3TTS/Qwen3TTSSpeechTokenizer.swift, lines 7-790.

import Foundation
@preconcurrency import MLX
import MLXSupport
import MLXNN

// MARK: - Vector Quantization

final class VectorQuantization: Module {
    @ModuleInfo(key: "project_out") var projectOut: Linear?
    @ModuleInfo var codebook: EuclideanCodebook
    let codebookDim: Int

    init(dim: Int, codebookSize: Int, codebookDim: Int? = nil) {
        let cbDim = codebookDim ?? dim
        self.codebookDim = cbDim
        if cbDim != dim {
            _projectOut.wrappedValue = Linear(cbDim, dim)
        } else {
            _projectOut.wrappedValue = nil
        }
        _codebook.wrappedValue = EuclideanCodebook(dim: cbDim, codebookSize: codebookSize)
    }

    func decode(_ codes: MLXArray) -> MLXArray {
        var quantized = codebook.decode(codes) // [batch, time, codebook_dim]
        if let proj = projectOut {
            quantized = proj(quantized)
        }
        return quantized.transposed(0, 2, 1) // [batch, dim, time]
    }
}

final class ResidualVectorQuantization: Module {
    @ModuleInfo var layers: [VectorQuantization]

    init(numQuantizers: Int, dim: Int, codebookSize: Int, codebookDim: Int? = nil) {
        _layers.wrappedValue = (0 ..< numQuantizers).map { _ in
            VectorQuantization(dim: dim, codebookSize: codebookSize, codebookDim: codebookDim)
        }
    }

    func decode(_ codes: MLXArray) -> MLXArray {
        // codes: [num_quantizers, batch, time]
        var quantized = MLXArray.zeros([codes.dim(1), layers[0].codebookDim, codes.dim(2)])
        for (idx, layer) in layers.enumerated() {
            // Codes can be transposed views; avoid scalar gather's empty Metal metadata.
            let layerCodes = codes[idx..<(idx + 1)].squeezed(axis: 0)
            quantized = quantized + layer.decode(layerCodes)
        }
        return quantized
    }
}

final class ResidualVectorQuantizer: Module {
    let dimension: Int
    @ModuleInfo(key: "input_proj") var inputProj: MLXNN.Conv1d?
    @ModuleInfo(key: "output_proj") var outputProj: MLXNN.Conv1d?
    @ModuleInfo var vq: ResidualVectorQuantization

    init(dimension: Int = 128, inputDimension: Int? = nil, outputDimension: Int? = nil,
         nQ: Int = 8, bins: Int = 1024, forceProjection: Bool = false) {
        let inDim = inputDimension ?? dimension
        let outDim = outputDimension ?? dimension
        self.dimension = dimension

        if inDim == dimension, !forceProjection {
            _inputProj.wrappedValue = nil
        } else {
            _inputProj.wrappedValue = MLXNN.Conv1d(inputChannels: inDim, outputChannels: dimension, kernelSize: 1, bias: false)
        }
        if outDim == dimension, !forceProjection {
            _outputProj.wrappedValue = nil
        } else {
            _outputProj.wrappedValue = MLXNN.Conv1d(inputChannels: dimension, outputChannels: outDim, kernelSize: 1, bias: false)
        }

        _vq.wrappedValue = ResidualVectorQuantization(numQuantizers: nQ, dim: dimension, codebookSize: bins)
    }

    func decode(_ codes: MLXArray) -> MLXArray {
        // codes: [batch, num_quantizers, time]
        let transposed = codes.transposed(1, 0, 2) // [num_quantizers, batch, time]
        var quantized = vq.decode(transposed) // [batch, dim, time]
        if let proj = outputProj {
            // Conv1d expects NLC: [batch, time, channels]
            quantized = proj(quantized.transposed(0, 2, 1)).transposed(0, 2, 1)
        }
        return quantized
    }
}

final class SplitResidualVectorQuantizer: Module {
    let nQSemantic: Int
    @ModuleInfo(key: "rvq_first") var rvqFirst: ResidualVectorQuantizer
    @ModuleInfo(key: "rvq_rest") var rvqRest: ResidualVectorQuantizer

    init(nQ: Int = 8, nQSemantic: Int = 1, dimension: Int = 128,
         inputDimension: Int? = nil, outputDimension: Int? = nil, bins: Int = 1024) {
        self.nQSemantic = nQSemantic
        _rvqFirst.wrappedValue = ResidualVectorQuantizer(
            dimension: dimension, inputDimension: inputDimension, outputDimension: outputDimension,
            nQ: nQSemantic, bins: bins, forceProjection: true
        )
        _rvqRest.wrappedValue = ResidualVectorQuantizer(
            dimension: dimension, inputDimension: inputDimension, outputDimension: outputDimension,
            nQ: nQ - nQSemantic, bins: bins, forceProjection: true
        )
    }

    func decode(_ codes: MLXArray) -> MLXArray {
        // codes: [batch, num_quantizers, time]
        var quantized = rvqFirst.decode(codes[0..., ..<nQSemantic])
        if codes.dim(1) > nQSemantic {
            quantized = quantized + rvqRest.decode(codes[0..., nQSemantic...])
        }
        return quantized
    }
}

// MARK: - Causal Convolutions

/// Container for depthwise conv weights to match PyTorch key structure
final class DepthwiseConvWeight: Module {
    var weight: MLXArray
    var bias: MLXArray

    init(outChannels: Int, kernelSize: Int, inPerGroup: Int) {
        self.weight = MLXArray.zeros([outChannels, kernelSize, inPerGroup])
        self.bias = MLXArray.zeros([outChannels])
    }
}

final class CausalConv1d: Module {
    let groups: Int
    let inChannels: Int
    let outChannels: Int
    let stride: Int
    let kernelSizeVal: Int
    let effectiveKernelSize: Int
    let dilation: Int
    let paddingAmount: Int

    // Use either regular conv or depthwise weight
    @ModuleInfo var conv: Module

    init(inChannels: Int, outChannels: Int, kernelSize: Int,
         stride: Int = 1, dilation: Int = 1, groups: Int = 1) {
        self.groups = groups
        self.inChannels = inChannels
        self.outChannels = outChannels
        self.stride = stride
        self.kernelSizeVal = kernelSize
        self.effectiveKernelSize = (kernelSize - 1) * dilation + 1
        self.dilation = dilation
        self.paddingAmount = effectiveKernelSize - stride

        if groups == 1 {
            _conv.wrappedValue = MLXNN.Conv1d(
                inputChannels: inChannels, outputChannels: outChannels,
                kernelSize: kernelSize, stride: stride, padding: 0, dilation: dilation
            )
        } else {
            let inPerGroup = inChannels / groups
            _conv.wrappedValue = DepthwiseConvWeight(outChannels: outChannels, kernelSize: kernelSize, inPerGroup: inPerGroup)
        }
    }

    private func getExtraPadding(_ length: Int) -> Int {
        let nFrames = Float(length - effectiveKernelSize + paddingAmount) / Float(stride) + 1
        let idealLength = (Int(ceil(nFrames)) - 1) * stride + (effectiveKernelSize - paddingAmount)
        return idealLength - length
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        // x: [batch, channels, time] (NCL format)
        let extra = getExtraPadding(x.dim(-1))
        var result = padded(x, widths: [.init(0), .init(0), .init((paddingAmount, extra))])

        if groups == 1 {
            // MLX Conv1d expects NLC
            result = result.transposed(0, 2, 1)
            result = (conv as! MLXNN.Conv1d)(result)
            return result.transposed(0, 2, 1)
        } else {
            // Depthwise convolution
            let dwConv = conv as! DepthwiseConvWeight
            let (_, channels, time) = (result.dim(0), result.dim(1), result.dim(2))
            let kSize = dwConv.weight.dim(1)
            let outputTime = time - kSize + 1

            let windows = stacked((0 ..< kSize).map { i in result[0..., 0..., i ..< (i + outputTime)] }, axis: -1)
            let w = dwConv.weight.squeezed(axis: -1) // [channels, kernel]
            let out = (windows * w.reshaped(1, channels, 1, kSize)).sum(axis: -1)
            return out + dwConv.bias.reshaped(1, channels, 1)
        }
    }
}

// MARK: - SnakeBeta activation

final class SnakeBeta: Module {
    var alpha: MLXArray
    var beta: MLXArray
    let eps: Float = 1e-9

    init(channels: Int) {
        self.alpha = MLXArray.zeros([channels])
        self.beta = MLXArray.zeros([channels])
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        // x: [batch, channels, time]
        let a = exp(alpha).reshaped(1, -1, 1)
        let b = exp(beta).reshaped(1, -1, 1)
        let sinVal = MLX.sin(x * a)
        return x + (1.0 / (b + eps)) * sinVal * sinVal
    }
}

// MARK: - ConvNeXt Block

final class ConvNeXtBlock: Module {
    @ModuleInfo var dwconv: CausalConv1d
    @ModuleInfo var norm: LayerNorm
    @ModuleInfo var pwconv1: Linear
    @ModuleInfo var pwconv2: Linear
    var gamma: MLXArray

    init(dim: Int) {
        _dwconv.wrappedValue = CausalConv1d(inChannels: dim, outChannels: dim, kernelSize: 7, groups: dim)
        _norm.wrappedValue = LayerNorm(dimensions: dim, eps: 1e-6)
        _pwconv1.wrappedValue = Linear(dim, 4 * dim)
        _pwconv2.wrappedValue = Linear(4 * dim, dim)
        self.gamma = MLXArray.ones([dim]) * 1e-6
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let residual = x
        var h = dwconv(x)
        h = h.transposed(0, 2, 1) // [B, T, C]
        h = norm(h)
        h = gelu(pwconv1(h))
        h = gamma * pwconv2(h)
        h = h.transposed(0, 2, 1) // [B, C, T]
        return residual + h
    }
}

// MARK: - Decoder Transformer

final class DecoderRMSNorm: Module, UnaryLayer {
    let weight: MLXArray
    let eps: Float

    init(dims: Int, eps: Float = 1e-6) {
        self.weight = MLXArray.ones([dims])
        self.eps = eps
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let xf = x.asType(.float32)
        let v = mean(xf * xf, axis: -1, keepDims: true)
        return (weight * (xf * rsqrt(v + eps))).asType(x.dtype)
    }
}

final class LayerScale: Module {
    var scale: MLXArray

    init(channels: Int, initialScale: Float = 0.01) {
        self.scale = MLXArray.ones([channels]) * initialScale
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        scale * x
    }
}

final class DecoderRotaryEmbedding: Module {
    let _invFreq: MLXArray

    init(dim: Int, maxPositionEmbeddings: Int = 8000, base: Float = 10000.0) {
        let arange = MLXArray(stride(from: 0, to: dim, by: 2)).asType(.float32)
        let exponent = arange / Float(dim)
        self._invFreq = 1.0 / MLXArray(base).pow(exponent)
    }

    func callAsFunction(_ x: MLXArray, positionIds: MLXArray) -> (MLXArray, MLXArray) {
        let inv = _invFreq.reshaped(1, -1, 1).asType(.float32)
        let pos = positionIds[0..., .newAxis, 0...].asType(.float32)
        let freqs = matmul(inv, pos).transposed(0, 2, 1)
        let emb = concatenated([freqs, freqs], axis: -1)
        return (MLX.cos(emb).asType(x.dtype), MLX.sin(emb).asType(x.dtype))
    }
}

func decoderRotateHalf(_ x: MLXArray) -> MLXArray {
    let half = x.dim(-1) / 2
    return concatenated([-x[.ellipsis, half...], x[.ellipsis, ..<half]], axis: -1)
}

final class DecoderAttention: Module {
    let headDim: Int
    let numHeads: Int
    let numKvHeads: Int
    let scale: Float

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear

    init(config: Qwen3TTSTokenizerDecoderConfig, layerIdx: Int) {
        self.headDim = config.headDim
        self.numHeads = config.numAttentionHeads
        self.numKvHeads = config.numKeyValueHeads
        self.scale = 1.0 / Foundation.sqrt(Float(headDim))

        _qProj.wrappedValue = Linear(config.hiddenSize, numHeads * headDim, bias: config.attentionBias)
        _kProj.wrappedValue = Linear(config.hiddenSize, numKvHeads * headDim, bias: config.attentionBias)
        _vProj.wrappedValue = Linear(config.hiddenSize, numKvHeads * headDim, bias: config.attentionBias)
        _oProj.wrappedValue = Linear(numHeads * headDim, config.hiddenSize, bias: config.attentionBias)
    }

    func callAsFunction(
        _ x: MLXArray,
        positionEmbeddings: (MLXArray, MLXArray),
        mask: MLXArray? = nil,
        cache: KVCache? = nil
    ) -> MLXArray {
        let (batch, seqLen, _) = (x.dim(0), x.dim(1), x.dim(2))

        var q = qProj(x).reshaped(batch, seqLen, numHeads, headDim).transposed(0, 2, 1, 3)
        var k = kProj(x).reshaped(batch, seqLen, numKvHeads, headDim).transposed(0, 2, 1, 3)
        var v = vProj(x).reshaped(batch, seqLen, numKvHeads, headDim).transposed(0, 2, 1, 3)

        let (cosVal, sinVal) = positionEmbeddings
        let cosE = expandedDimensions(cosVal, axis: 1)
        let sinE = expandedDimensions(sinVal, axis: 1)
        q = q * cosE + decoderRotateHalf(q) * sinE
        k = k * cosE + decoderRotateHalf(k) * sinE

        if let cache {
            (k, v) = cache.update(keys: k, values: v)
        }

        let output = MLXFast.scaledDotProductAttention(
            queries: q, keys: k, values: v, scale: scale, mask: mask
        )
        return oProj(output.transposed(0, 2, 1, 3).reshaped(batch, seqLen, -1))
    }
}

final class DecoderMLP: Module {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    init(config: Qwen3TTSTokenizerDecoderConfig) {
        _gateProj.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: false)
        _upProj.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: false)
        _downProj.wrappedValue = Linear(config.intermediateSize, config.hiddenSize, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        downProj(silu(gateProj(x)) * upProj(x))
    }
}

final class DecoderTransformerLayer: Module {
    @ModuleInfo(key: "self_attn") var selfAttn: DecoderAttention
    @ModuleInfo var mlp: DecoderMLP
    @ModuleInfo(key: "input_layernorm") var inputLayernorm: DecoderRMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayernorm: DecoderRMSNorm
    @ModuleInfo(key: "self_attn_layer_scale") var selfAttnLayerScale: LayerScale
    @ModuleInfo(key: "mlp_layer_scale") var mlpLayerScale: LayerScale

    init(config: Qwen3TTSTokenizerDecoderConfig, layerIdx: Int) {
        _selfAttn.wrappedValue = DecoderAttention(config: config, layerIdx: layerIdx)
        _mlp.wrappedValue = DecoderMLP(config: config)
        _inputLayernorm.wrappedValue = DecoderRMSNorm(dims: config.hiddenSize, eps: config.rmsNormEps)
        _postAttentionLayernorm.wrappedValue = DecoderRMSNorm(dims: config.hiddenSize, eps: config.rmsNormEps)
        _selfAttnLayerScale.wrappedValue = LayerScale(channels: config.hiddenSize, initialScale: config.layerScaleInitialScale)
        _mlpLayerScale.wrappedValue = LayerScale(channels: config.hiddenSize, initialScale: config.layerScaleInitialScale)
    }

    func callAsFunction(
        _ x: MLXArray,
        positionEmbeddings: (MLXArray, MLXArray),
        mask: MLXArray? = nil,
        cache: KVCache? = nil
    ) -> MLXArray {
        var out = x + selfAttnLayerScale(selfAttn(inputLayernorm(x), positionEmbeddings: positionEmbeddings, mask: mask, cache: cache))
        out = out + mlpLayerScale(mlp(postAttentionLayernorm(out)))
        return out
    }
}

final class DecoderTransformer: Module {
    let config: Qwen3TTSTokenizerDecoderConfig
    let layers: [DecoderTransformerLayer]
    @ModuleInfo var norm: DecoderRMSNorm
    let rotaryEmb: DecoderRotaryEmbedding
    @ModuleInfo(key: "input_proj") var inputProj: Linear
    @ModuleInfo(key: "output_proj") var outputProj: Linear

    init(config: Qwen3TTSTokenizerDecoderConfig) {
        self.config = config
        self.layers = (0 ..< config.numHiddenLayers).map { DecoderTransformerLayer(config: config, layerIdx: $0) }
        _norm.wrappedValue = DecoderRMSNorm(dims: config.hiddenSize, eps: config.rmsNormEps)
        self.rotaryEmb = DecoderRotaryEmbedding(dim: config.headDim, maxPositionEmbeddings: config.maxPositionEmbeddings, base: config.ropeTheta)
        _inputProj.wrappedValue = Linear(config.latentDim, config.hiddenSize)
        _outputProj.wrappedValue = Linear(config.hiddenSize, config.latentDim)
    }

    /// `inputsEmbeds` [batch, time, latent], the first at position `start`. Each code attends to
    /// the `slidingWindow` codes ending at itself, as Qwen's reference decoder does on every
    /// layer ("All layer in code2wav should be sliding attention").
    func callAsFunction(_ inputsEmbeds: MLXArray, start: Int = 0) -> MLXArray {
        let (batch, seqLen) = (inputsEmbeds.dim(0), inputsEmbeds.dim(1))

        var x = inputProj(inputsEmbeds)

        let posIds = broadcast(
            MLXArray(Int32(start) ..< Int32(start + seqLen)).reshaped(1, seqLen),
            to: [batch, seqLen]
        )
        let posEmb = rotaryEmb(x, positionIds: posIds)

        var causalMask: MLXArray?
        if seqLen > 1 {
            let query = MLXArray(Int32(0) ..< Int32(seqLen)).reshaped(seqLen, 1)
            let key = MLXArray(Int32(0) ..< Int32(seqLen)).reshaped(1, seqLen)
            let allowed = (key .<= query) .&& (key .> query - Int32(config.slidingWindow))
            causalMask = MLX.where(allowed, MLXArray(Float(0)), MLXArray(-Float.infinity))
                .asType(x.dtype)
        }

        for layer in layers {
            x = layer(x, positionEmbeddings: posEmb, mask: causalMask, cache: nil)
        }
        return outputProj(norm(x))
    }
}

// MARK: - Decoder Blocks

final class DecoderResidualUnit: Module {
    @ModuleInfo var act1: SnakeBeta
    @ModuleInfo var conv1: CausalConv1d
    @ModuleInfo var act2: SnakeBeta
    @ModuleInfo var conv2: CausalConv1d

    init(dim: Int, dilation: Int = 1) {
        _act1.wrappedValue = SnakeBeta(channels: dim)
        _conv1.wrappedValue = CausalConv1d(inChannels: dim, outChannels: dim, kernelSize: 7, dilation: dilation)
        _act2.wrappedValue = SnakeBeta(channels: dim)
        _conv2.wrappedValue = CausalConv1d(inChannels: dim, outChannels: dim, kernelSize: 1)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        x + conv2(act2(conv1(act1(x))))
    }
}

/// Upsample conv wrapper matching PyTorch key structure: block.1.conv.*
final class DecoderBlockUpsample: Module {
    @ModuleInfo var conv: ConvTransposed1d
    let stride: Int

    init(inDim: Int, outDim: Int, upsampleRate: Int) {
        _conv.wrappedValue = ConvTransposed1d(inputChannels: inDim, outputChannels: outDim, kernelSize: 2 * upsampleRate, stride: upsampleRate, padding: 0)
        self.stride = upsampleRate
    }

    /// The transposed convolution with its right `kernel - stride` samples cut, as one matrix
    /// product and an overlap-add. The kernel is twice the stride, so output frame `t·s + j`
    /// is input `t` through tap `j` plus input `t - 1` through tap `s + j`. Same sums as
    /// `ConvTransposed1d`, whose input dilation took ~6× the output's memory on top.
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        // x: NCL. The weight is [out, kernel, in].
        let (batch, length) = (x.dim(0), x.dim(2))
        let outChannels = conv.weight.dim(0)
        let taps = matmul(
            x.transposed(0, 2, 1),
            conv.weight.transposed(2, 1, 0).reshaped(-1, 2 * stride * outChannels)
        ).reshaped(batch, length, 2 * stride, outChannels)
        let current = taps[0..., 0..., ..<stride, 0...]
        let previous = padded(
            taps[0..., ..<(length - 1), stride..., 0...],
            widths: [.init(0), .init((1, 0)), .init(0), .init(0)])
        let frames = (current + previous).reshaped(batch, length * stride, outChannels)
        return (frames + conv.bias!).transposed(0, 2, 1)
    }
}

final class DecoderBlock: Module {
    @ModuleInfo var block: [Module]

    init(config: Qwen3TTSTokenizerDecoderConfig, layerIdx: Int) {
        let inDim = config.decoderDim / (1 << layerIdx)
        let outDim = config.decoderDim / (1 << (layerIdx + 1))
        let upsampleRate = config.upsampleRates[layerIdx]

        _block.wrappedValue = [
            SnakeBeta(channels: inDim),
            DecoderBlockUpsample(inDim: inDim, outDim: outDim, upsampleRate: upsampleRate),
            DecoderResidualUnit(dim: outDim, dilation: 1),
            DecoderResidualUnit(dim: outDim, dilation: 3),
            DecoderResidualUnit(dim: outDim, dilation: 9),
        ]
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = x
        apply(to: x) { h = $0 }
        return h
    }

    /// Runs the block one layer at a time, handing each layer's output to `next`, which
    /// gives back nothing: the caller keeps the running value, and may evaluate it.
    func apply(to x: MLXArray, then next: (MLXArray) -> Void) {
        var h = x
        for layer in block {
            if let snake = layer as? SnakeBeta { h = snake(h) }
            else if let upsample = layer as? DecoderBlockUpsample { h = upsample(h) }
            else if let resUnit = layer as? DecoderResidualUnit { h = resUnit(h) }
            next(h)
        }
    }
}

/// Initial conv: decoder.decoder.0.conv.*
final class DecoderInitialConv: Module {
    @ModuleInfo var conv: MLXNN.Conv1d
    let kernelSize: Int

    init(latentDim: Int, decoderDim: Int, kernelSize: Int = 7) {
        _conv.wrappedValue = MLXNN.Conv1d(inputChannels: latentDim, outputChannels: decoderDim, kernelSize: kernelSize, padding: 0)
        self.kernelSize = kernelSize
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        // x: NCL, left-pad for causal
        let h = padded(x, widths: [.init(0), .init(0), .init((kernelSize - 1, 0))])
        return conv(h.transposed(0, 2, 1)).transposed(0, 2, 1)
    }
}

/// Output snake: decoder.decoder.5.*
final class DecoderOutputSnake: Module {
    var alpha: MLXArray
    var beta: MLXArray
    let eps: Float = 1e-9

    init(channels: Int) {
        self.alpha = MLXArray.zeros([channels])
        self.beta = MLXArray.zeros([channels])
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let a = exp(alpha).reshaped(1, -1, 1)
        let b = exp(beta).reshaped(1, -1, 1)
        let sinVal = MLX.sin(x * a)
        return x + (1.0 / (b + eps)) * sinVal * sinVal
    }
}

/// Output conv: decoder.decoder.6.conv.*
final class DecoderOutputConv: Module {
    @ModuleInfo var conv: MLXNN.Conv1d
    let kernelSize: Int

    init(channels: Int, kernelSize: Int = 7) {
        _conv.wrappedValue = MLXNN.Conv1d(inputChannels: channels, outputChannels: 1, kernelSize: kernelSize, padding: 0)
        self.kernelSize = kernelSize
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let h = padded(x, widths: [.init(0), .init(0), .init((kernelSize - 1, 0))])
        return conv(h.transposed(0, 2, 1)).transposed(0, 2, 1)
    }
}

// MARK: - Causal Transpose Conv (for upsampling blocks)

final class CausalTransposeConv1d: Module {
    @ModuleInfo var conv: ConvTransposed1d
    let trimRight: Int

    init(inChannels: Int, outChannels: Int, kernelSize: Int, stride: Int = 1) {
        _conv.wrappedValue = ConvTransposed1d(inputChannels: inChannels, outputChannels: outChannels, kernelSize: kernelSize, stride: stride, padding: 0)
        self.trimRight = kernelSize - stride
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = conv(x.transposed(0, 2, 1)).transposed(0, 2, 1)
        if trimRight > 0 {
            h = h[0..., 0..., ..<(-trimRight)]
        }
        return h
    }
}

// MARK: - Upsample Layer (CausalTransposeConv + ConvNeXt)

final class UpsampleLayer: Module {
    @ModuleInfo var layers: [Module]

    init(latentDim: Int, factor: Int) {
        _layers.wrappedValue = [
            CausalTransposeConv1d(inChannels: latentDim, outChannels: latentDim,
                                  kernelSize: factor, stride: factor),
            ConvNeXtBlock(dim: latentDim),
        ]
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = x
        for layer in layers {
            if let ct = layer as? CausalTransposeConv1d { h = ct(h) }
            else if let cn = layer as? ConvNeXtBlock { h = cn(h) }
        }
        return h
    }
}
