import Foundation
@preconcurrency import MLX
import MLXNN

// The speech tokenizer: 24 kHz audio to 16 code groups at 12.5 Hz, and back. Rewritten from
// mlx-audio-swift's Qwen3TTSSpeechTokenizer.swift (MIT, see NOTICE.txt), lines 794-1100, for
// one-shot use: no streaming state, the vendored Mimi encoder under its renamed types, and
// decoding as Python mlx-audio's `decode` does. Property names are the weight keys.

/// The encoder, used only to clone: Mimi's SEANet (24 kHz to 25 Hz), its causal transformer,
/// a stride-2 downsample to 12.5 Hz, then split residual vector quantization, of which the
/// first `validNumQuantizers` code groups are kept.
final class Qwen3TTSSpeechTokenizerEncoder: Module {
  let validNumQuantizers: Int
  @ModuleInfo var encoder: MimiSeanetEncoder
  @ModuleInfo(key: "encoder_transformer") var encoderTransformer: MimiProjectedTransformer
  @ModuleInfo var downsample: MimiConvDownsample1d
  @ModuleInfo var quantizer: MimiSplitResidualVectorQuantizer

  init(config: Qwen3TTSTokenizerEncoderConfig, validNumQuantizers: Int) {
    precondition(
      config.numAttentionHeads == config.numKeyValueHeads, "Mimi attention repeats no keys")
    self.validNumQuantizers = validNumQuantizers
    let encoderFrameRate =
      Double(config.samplingRate) / Double(config.upsamplingRatios.reduce(1, *))
    _encoder.wrappedValue = MimiSeanetEncoder(
      cfg: MimiSeanetConfig(
        dimension: config.hiddenSize, channels: config.audioChannels,
        causal: config.useCausalConv, nfilters: config.numFilters,
        nresidualLayers: config.numResidualLayers, ratios: config.upsamplingRatios,
        ksize: config.kernelSize, residualKsize: config.residualKernelSize,
        lastKsize: config.lastKernelSize, dilationBase: config.dilationGrowthRate,
        padMode: .constant, trueSkip: !config.useConvShortcut, compress: config.compress))
    _encoderTransformer.wrappedValue = MimiProjectedTransformer(
      config: MimiTransformerConfig(
        dModel: config.hiddenSize, numHeads: config.numAttentionHeads,
        numLayers: config.numHiddenLayers, maxPeriod: Int(config.ropeTheta),
        dimFeedforward: config.intermediateSize))
    _downsample.wrappedValue = MimiConvDownsample1d(
      stride: max(1, Int(encoderFrameRate / config.frameRate)), dim: config.hiddenSize,
      causal: config.useCausalConv)
    _quantizer.wrappedValue = MimiSplitResidualVectorQuantizer(
      dim: config.codebookDim, inputDim: config.hiddenSize, outputDim: config.hiddenSize,
      nq: config.numQuantizers, bins: config.codebookSize)
  }

  /// `audio` is [1, 1, samples] at 24 kHz; the codes are [1, validNumQuantizers, frames].
  func encode(_ audio: MLXArray) -> MLXArray {
    var hidden = encoder(audio)
    hidden = encoderTransformer(hidden)
    hidden = downsample(hidden)
    let codes = quantizer.encode(hidden)
    return codes[0..., 0..<min(validNumQuantizers, codes.dim(1)), 0...]
  }
}

/// The decoder: codes to a 24 kHz waveform in [-1, 1], 1920 samples per code.
final class Qwen3TTSSpeechTokenizerDecoder: Module {
  let totalUpsample: Int
  @ModuleInfo(key: "pre_transformer") var preTransformer: DecoderTransformer
  @ModuleInfo var quantizer: SplitResidualVectorQuantizer
  @ModuleInfo(key: "pre_conv") var preConv: CausalConv1d
  @ModuleInfo var upsample: [UpsampleLayer]
  @ModuleInfo var decoder: [Module]

  init(config: Qwen3TTSTokenizerDecoderConfig) {
    totalUpsample = (config.upsampleRates + config.upsamplingRatios).reduce(1, *)
    _preTransformer.wrappedValue = DecoderTransformer(config: config)
    _quantizer.wrappedValue = SplitResidualVectorQuantizer(
      nQ: config.numQuantizers, nQSemantic: config.numSemanticQuantizers,
      dimension: config.codebookDim / 2, inputDimension: config.codebookDim,
      outputDimension: config.codebookDim, bins: config.codebookSize)
    _preConv.wrappedValue = CausalConv1d(
      inChannels: config.codebookDim, outChannels: config.latentDim, kernelSize: 3)
    _upsample.wrappedValue = config.upsamplingRatios.map {
      UpsampleLayer(latentDim: config.latentDim, factor: $0)
    }
    let outputDim = config.decoderDim / (1 << config.upsampleRates.count)
    var blocks: [Module] = [
      DecoderInitialConv(latentDim: config.latentDim, decoderDim: config.decoderDim)
    ]
    for index in config.upsampleRates.indices {
      blocks.append(DecoderBlock(config: config, layerIdx: index))
    }
    blocks.append(DecoderOutputSnake(channels: outputDim))
    blocks.append(DecoderOutputConv(channels: outputDim))
    _decoder.wrappedValue = blocks
  }

  /// `codes` is [batch, groups, time]; the waveform is [batch, 1, time × totalUpsample].
  func callAsFunction(_ codes: MLXArray) -> MLXArray {
    var hidden = quantizer.decode(codes)
    hidden = preConv(hidden).transposed(0, 2, 1)
    hidden = preTransformer(hidden).transposed(0, 2, 1)
    for layer in upsample { hidden = layer(hidden) }
    for layer in decoder {
      switch layer {
      case let conv as DecoderInitialConv: hidden = conv(hidden)
      case let block as DecoderBlock: hidden = block(hidden)
      case let snake as DecoderOutputSnake: hidden = snake(hidden)
      case let conv as DecoderOutputConv: hidden = conv(hidden)
      default: preconditionFailure("init builds only these four layer types")
      }
    }
    return clip(hidden, min: -1, max: 1)
  }

  /// Python mlx-audio's `chunked_decode`: 300 codes at a time, each chunk decoded with up to
  /// 25 codes before it as context and that context's audio dropped.
  func chunkedDecode(_ codes: MLXArray, chunkSize: Int = 300, leftContext: Int = 25)
    -> MLXArray
  {
    var chunks: [MLXArray] = []
    var start = 0
    let total = codes.dim(-1)
    while start < total {
      let end = min(start + chunkSize, total)
      let context = start - leftContext > 0 ? leftContext : start
      let wav = self(codes[0..., 0..., (start - context)..<end])
      chunks.append(wav[0..., 0..., (context * totalUpsample)...])
      start = end
    }
    return concatenated(chunks, axis: -1)
  }
}

final class Qwen3TTSSpeechTokenizer: Module {
  /// Samples per code, 1920 at 24 kHz and 12.5 Hz.
  let decodeUpsampleRate: Int
  @ModuleInfo var decoder: Qwen3TTSSpeechTokenizerDecoder
  @ModuleInfo(key: "encoder_model") var encoderModel: Qwen3TTSSpeechTokenizerEncoder

  init(config: Qwen3TTSTokenizerConfig, encoderConfig: Qwen3TTSTokenizerEncoderConfig) {
    decodeUpsampleRate = config.decodeUpsampleRate
    _decoder.wrappedValue = Qwen3TTSSpeechTokenizerDecoder(config: config.decoderConfig)
    _encoderModel.wrappedValue = Qwen3TTSSpeechTokenizerEncoder(
      config: encoderConfig, validNumQuantizers: config.encoderValidNumQuantizers)
  }

  /// `samples` at 24 kHz to codes [1, 16, frames].
  func encode(_ samples: MLXArray) -> MLXArray {
    encoderModel.encode(samples.reshaped(1, 1, -1))
  }

  /// Codes [1, time, 16] to a waveform [samples], cut to the codes whose first group is not 0,
  /// as Python mlx-audio's `decode` and its caller do.
  func decode(_ codes: MLXArray) -> MLXArray {
    var wav = decoder.chunkedDecode(codes.transposed(0, 2, 1))[0, 0]
    let valid = Int((codes[0, 0..., 0] .> 0).sum().item(Int32.self)) * decodeUpsampleRate
    if valid > 0, valid < wav.dim(0) { wav = wav[..<valid] }
    return wav
  }
}
