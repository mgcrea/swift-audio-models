import Foundation
@preconcurrency import MLX
import MLXNN
import MLXSupport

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

  /// `codes` is [batch, groups, time]; the waveform is [batch, 1, time × totalUpsample], in
  /// one pass. Every intermediate is alive at once, so this is for short inputs and tests;
  /// `segmentedDecode` gives the same samples in bounded memory.
  func callAsFunction(_ codes: MLXArray) -> MLXArray {
    let latent = preConv(quantizer.decode(codes)).transposed(0, 2, 1)
    return convolutions(preTransformer(latent).transposed(0, 2, 1))
  }

  /// Everything after the transformer: upsampling and the decoder blocks, all causal, from
  /// [batch, latent, time] to a waveform [batch, 1, time × totalUpsample] in [-1, 1].
  /// `stepwise` evaluates after every layer and residual unit: the same arithmetic, but MLX
  /// scheduling the whole stack as one graph kept ~4× more intermediates alive at once.
  func convolutions(_ x: MLXArray, stepwise: Bool = false) -> MLXArray {
    var hidden = x
    func next(_ value: MLXArray) {
      hidden = value
      if stepwise { eval(hidden) }
    }
    for layer in upsample { next(layer(hidden)) }
    for layer in decoder {
      switch layer {
      case let conv as DecoderInitialConv: next(conv(hidden))
      case let block as DecoderBlock: block.apply(to: hidden, then: next)
      case let snake as DecoderOutputSnake: next(snake(hidden))
      case let conv as DecoderOutputConv: next(conv(hidden))
      default: preconditionFailure("init builds only these four layer types")
      }
    }
    return clip(hidden, min: -1, max: 1)
  }

  /// Codes the convolutions look back over, with room to spare: their causal kernels reach
  /// about 9.3 codes (two ConvNeXt blocks, the initial conv, the residual units and the
  /// transposed convs' one-frame overlap, each at its own rate).
  static let convolutionContext = 16

  /// The waveform of `callAsFunction`, `segment` codes at a time, each segment evaluated and
  /// its memory released before the next. Exact, not an approximation: each transformer
  /// segment re-reads the `layers × (window - 1)` codes before it, everything a code can
  /// attend to through stacked sliding windows, and each convolution segment the
  /// `convolutionContext` codes its kernels reach. Memory follows `segment`, not the length.
  /// (Python's `chunked_decode`, 300 codes with 25 of context, cut both short.)
  func segmentedDecode(
    _ codes: MLXArray, segment: Int = 32, gpuAvailable: (@Sendable () -> Bool)? = nil
  ) throws -> MLXArray {
    let total = codes.dim(-1)
    let latent = preConv(quantizer.decode(codes)).transposed(0, 2, 1)  // [batch, time, latent]
    let reach = preTransformer.config.numHiddenLayers * (preTransformer.config.slidingWindow - 1)
    var hidden: [MLXArray] = []
    var start = 0
    while start < total {
      try GPUGate.wait(until: gpuAvailable)
      let end = min(start + segment, total)
      let from = max(0, start - reach)
      let out = preTransformer(latent[0..., from..<end, 0...], start: from)
      let kept = out[0..., (start - from)..., 0...]
      eval(kept)
      hidden.append(kept)
      start = end
    }
    let transformed = concatenated(hidden, axis: 1).transposed(0, 2, 1)  // [batch, latent, time]
    eval(transformed)
    Memory.clearCache()

    var chunks: [MLXArray] = []
    start = 0
    while start < total {
      try GPUGate.wait(until: gpuAvailable)
      let end = min(start + segment, total)
      let from = max(0, start - Self.convolutionContext)
      let wav = convolutions(transformed[0..., 0..., from..<end], stepwise: true)[
        0..., 0..., ((start - from) * totalUpsample)...]
      eval(wav)
      Memory.clearCache()
      chunks.append(wav)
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

  /// Codes [1, time, 16] to a waveform [samples], cut to the codes whose first group is a
  /// code (`>= 0`; 0 is one), as Python mlx-audio 0.6.10's `decode` and its caller do: only a
  /// batch's padding is cut, and one utterance has none.
  func decode(_ codes: MLXArray, gpuAvailable: (@Sendable () -> Bool)? = nil) throws -> MLXArray {
    var wav = try decoder.segmentedDecode(codes.transposed(0, 2, 1), gpuAvailable: gpuAvailable)[
      0, 0]
    let valid = Int((codes[0, 0..., 0] .>= 0).sum().item(Int32.self)) * decodeUpsampleRate
    if valid > 0, valid < wav.dim(0) { wav = wav[..<valid] }
    return wav
  }
}
