import Foundation

// The checkpoint's configuration: `config.json`, `speech_tokenizer/config.json` and
// `generation_config.json`. Field names are the vendored network's; every field has the
// default Qwen3-TTS 12 Hz 0.6B uses, so a key the checkpoint leaves out (most of the speaker
// encoder's) reads as upstream reads it. The 1.7B Base differs only in keys it states: the
// talker's `hidden_size` (2048) and `intermediate_size` (6144), the speaker encoder's
// `enc_dim` (2048), and no `quantization`. Trimmed from mlx-audio-swift's
// Qwen3TTSConfig.swift: no CustomVoice speakers or dialects, and no mlx-swift-lm types.

extension KeyedDecodingContainer {
  fileprivate func decode<T: Decodable>(_ key: Key, or fallback: T) throws -> T {
    try decodeIfPresent(T.self, forKey: key) ?? fallback
  }
}

struct Qwen3TTSTalkerCodePredictorConfig: Decodable, Sendable {
  var vocabSize = 2048
  var hiddenSize = 1024
  var intermediateSize = 3072
  var numHiddenLayers = 5
  var numAttentionHeads = 16
  var numKeyValueHeads = 8
  var headDim = 128
  var maxPositionEmbeddings = 65_536
  var rmsNormEps: Float = 1e-6
  var ropeTheta: Float = 1_000_000
  var attentionBias = false
  var numCodeGroups = 16

  enum CodingKeys: String, CodingKey {
    case vocabSize = "vocab_size"
    case hiddenSize = "hidden_size"
    case intermediateSize = "intermediate_size"
    case numHiddenLayers = "num_hidden_layers"
    case numAttentionHeads = "num_attention_heads"
    case numKeyValueHeads = "num_key_value_heads"
    case headDim = "head_dim"
    case maxPositionEmbeddings = "max_position_embeddings"
    case rmsNormEps = "rms_norm_eps"
    case ropeTheta = "rope_theta"
    case attentionBias = "attention_bias"
    case numCodeGroups = "num_code_groups"
  }

  init() {}

  init(from decoder: any Decoder) throws {
    let c = try decoder.container(keyedBy: CodingKeys.self)
    vocabSize = try c.decode(.vocabSize, or: vocabSize)
    hiddenSize = try c.decode(.hiddenSize, or: hiddenSize)
    intermediateSize = try c.decode(.intermediateSize, or: intermediateSize)
    numHiddenLayers = try c.decode(.numHiddenLayers, or: numHiddenLayers)
    numAttentionHeads = try c.decode(.numAttentionHeads, or: numAttentionHeads)
    numKeyValueHeads = try c.decode(.numKeyValueHeads, or: numKeyValueHeads)
    headDim = try c.decode(.headDim, or: headDim)
    maxPositionEmbeddings = try c.decode(.maxPositionEmbeddings, or: maxPositionEmbeddings)
    rmsNormEps = try c.decode(.rmsNormEps, or: rmsNormEps)
    ropeTheta = try c.decode(.ropeTheta, or: ropeTheta)
    attentionBias = try c.decode(.attentionBias, or: attentionBias)
    numCodeGroups = try c.decode(.numCodeGroups, or: numCodeGroups)
  }
}

struct Qwen3TTSSpeakerEncoderConfig: Decodable, Sendable {
  var melDim = 128
  var encDim = 1024
  var encChannels = [512, 512, 512, 512, 1536]
  var encKernelSizes = [5, 3, 3, 3, 1]
  var encDilations = [1, 2, 3, 4, 1]
  var encAttentionChannels = 128
  var encRes2netScale = 8
  var encSeChannels = 128
  var sampleRate = 24_000

  enum CodingKeys: String, CodingKey {
    case melDim = "mel_dim"
    case encDim = "enc_dim"
    case encChannels = "enc_channels"
    case encKernelSizes = "enc_kernel_sizes"
    case encDilations = "enc_dilations"
    case encAttentionChannels = "enc_attention_channels"
    case encRes2netScale = "enc_res2net_scale"
    case encSeChannels = "enc_se_channels"
    case sampleRate = "sample_rate"
  }

  init() {}

  init(from decoder: any Decoder) throws {
    let c = try decoder.container(keyedBy: CodingKeys.self)
    melDim = try c.decode(.melDim, or: melDim)
    encDim = try c.decode(.encDim, or: encDim)
    encChannels = try c.decode(.encChannels, or: encChannels)
    encKernelSizes = try c.decode(.encKernelSizes, or: encKernelSizes)
    encDilations = try c.decode(.encDilations, or: encDilations)
    encAttentionChannels = try c.decode(.encAttentionChannels, or: encAttentionChannels)
    encRes2netScale = try c.decode(.encRes2netScale, or: encRes2netScale)
    encSeChannels = try c.decode(.encSeChannels, or: encSeChannels)
    sampleRate = try c.decode(.sampleRate, or: sampleRate)
  }
}

struct Qwen3TTSTalkerConfig: Decodable, Sendable {
  var codePredictorConfig: Qwen3TTSTalkerCodePredictorConfig?
  var vocabSize = 3072
  var hiddenSize = 1024
  var intermediateSize = 3072
  var numHiddenLayers = 28
  var numAttentionHeads = 16
  var numKeyValueHeads = 8
  var headDim = 128
  var maxPositionEmbeddings = 32_768
  var rmsNormEps: Float = 1e-6
  var ropeTheta: Float = 1_000_000
  var attentionBias = false
  var numCodeGroups = 16
  var textHiddenSize = 2048
  var textVocabSize = 151_936
  var codecEosTokenId = 2150
  var codecThinkId = 2154
  var codecNothinkId = 2155
  var codecThinkBosId = 2156
  var codecThinkEosId = 2157
  var codecPadId = 2148
  var codecBosId = 2149
  /// Language name ("french") to the codec token that asks for it.
  var codecLanguageId: [String: Int] = [:]
  /// `rope_scaling.mrope_section`: how the rotary dimensions split between the three
  /// position streams.
  var mropeSection: [Int]?
  /// A CustomVoice checkpoint's voices, lowercased name to the codec token that stands for the
  /// voice in its prompt. Empty for Base, which takes an x-vector there instead.
  var spkId: [String: Int] = [:]
  /// The voices that speak a Chinese dialect, to the `codec_language_id` key that asks for it.
  /// The config writes `false` for every other voice, which is left out here.
  var spkIsDialect: [String: String] = [:]

  enum CodingKeys: String, CodingKey {
    case codePredictorConfig = "code_predictor_config"
    case vocabSize = "vocab_size"
    case hiddenSize = "hidden_size"
    case intermediateSize = "intermediate_size"
    case numHiddenLayers = "num_hidden_layers"
    case numAttentionHeads = "num_attention_heads"
    case numKeyValueHeads = "num_key_value_heads"
    case headDim = "head_dim"
    case maxPositionEmbeddings = "max_position_embeddings"
    case rmsNormEps = "rms_norm_eps"
    case ropeTheta = "rope_theta"
    case ropeScaling = "rope_scaling"
    case attentionBias = "attention_bias"
    case numCodeGroups = "num_code_groups"
    case textHiddenSize = "text_hidden_size"
    case textVocabSize = "text_vocab_size"
    case codecEosTokenId = "codec_eos_token_id"
    case codecThinkId = "codec_think_id"
    case codecNothinkId = "codec_nothink_id"
    case codecThinkBosId = "codec_think_bos_id"
    case codecThinkEosId = "codec_think_eos_id"
    case codecPadId = "codec_pad_id"
    case codecBosId = "codec_bos_id"
    case codecLanguageId = "codec_language_id"
    case spkId = "spk_id"
    case spkIsDialect = "spk_is_dialect"
  }

  /// A `spk_is_dialect` value: `false`, or the dialect's name.
  private struct Dialect: Decodable {
    let name: String?
    init(from decoder: any Decoder) throws {
      let c = try decoder.singleValueContainer()
      name = (try? c.decode(Bool.self)) != nil ? nil : try c.decode(String.self)
    }
  }

  private struct RopeScaling: Decodable {
    let mropeSection: [Int]?
    enum CodingKeys: String, CodingKey { case mropeSection = "mrope_section" }
  }

  init() {}

  init(from decoder: any Decoder) throws {
    let c = try decoder.container(keyedBy: CodingKeys.self)
    codePredictorConfig = try c.decodeIfPresent(
      Qwen3TTSTalkerCodePredictorConfig.self, forKey: .codePredictorConfig)
    vocabSize = try c.decode(.vocabSize, or: vocabSize)
    hiddenSize = try c.decode(.hiddenSize, or: hiddenSize)
    intermediateSize = try c.decode(.intermediateSize, or: intermediateSize)
    numHiddenLayers = try c.decode(.numHiddenLayers, or: numHiddenLayers)
    numAttentionHeads = try c.decode(.numAttentionHeads, or: numAttentionHeads)
    numKeyValueHeads = try c.decode(.numKeyValueHeads, or: numKeyValueHeads)
    headDim = try c.decode(.headDim, or: headDim)
    maxPositionEmbeddings = try c.decode(.maxPositionEmbeddings, or: maxPositionEmbeddings)
    rmsNormEps = try c.decode(.rmsNormEps, or: rmsNormEps)
    ropeTheta = try c.decode(.ropeTheta, or: ropeTheta)
    attentionBias = try c.decode(.attentionBias, or: attentionBias)
    numCodeGroups = try c.decode(.numCodeGroups, or: numCodeGroups)
    textHiddenSize = try c.decode(.textHiddenSize, or: textHiddenSize)
    textVocabSize = try c.decode(.textVocabSize, or: textVocabSize)
    codecEosTokenId = try c.decode(.codecEosTokenId, or: codecEosTokenId)
    codecThinkId = try c.decode(.codecThinkId, or: codecThinkId)
    codecNothinkId = try c.decode(.codecNothinkId, or: codecNothinkId)
    codecThinkBosId = try c.decode(.codecThinkBosId, or: codecThinkBosId)
    codecThinkEosId = try c.decode(.codecThinkEosId, or: codecThinkEosId)
    codecPadId = try c.decode(.codecPadId, or: codecPadId)
    codecBosId = try c.decode(.codecBosId, or: codecBosId)
    codecLanguageId = try c.decode(.codecLanguageId, or: codecLanguageId)
    mropeSection = try c.decodeIfPresent(RopeScaling.self, forKey: .ropeScaling)?.mropeSection
    spkId = try c.decode(.spkId, or: spkId)
    spkIsDialect =
      try c.decodeIfPresent([String: Dialect].self, forKey: .spkIsDialect)?
      .compactMapValues(\.name) ?? [:]
  }
}

struct Qwen3TTSTokenizerDecoderConfig: Decodable, Sendable {
  var attentionBias = false
  var latentDim = 1024
  var codebookDim = 512
  var codebookSize = 2048
  var decoderDim = 1536
  var hiddenSize = 512
  var intermediateSize = 1024
  var layerScaleInitialScale: Float = 0.01
  var maxPositionEmbeddings = 8000
  var headDim = 64
  var numAttentionHeads = 16
  var numHiddenLayers = 8
  var numKeyValueHeads = 16
  var numQuantizers = 16
  var numSemanticQuantizers = 1
  var rmsNormEps: Float = 1e-5
  var ropeTheta: Float = 10_000
  /// Every decoder transformer layer attends to this many codes, its own included.
  var slidingWindow = 72
  var upsampleRates = [8, 5, 4, 3]
  var upsamplingRatios = [2, 2]

  enum CodingKeys: String, CodingKey {
    case attentionBias = "attention_bias"
    case latentDim = "latent_dim"
    case codebookDim = "codebook_dim"
    case codebookSize = "codebook_size"
    case decoderDim = "decoder_dim"
    case hiddenSize = "hidden_size"
    case intermediateSize = "intermediate_size"
    case layerScaleInitialScale = "layer_scale_initial_scale"
    case maxPositionEmbeddings = "max_position_embeddings"
    case headDim = "head_dim"
    case numAttentionHeads = "num_attention_heads"
    case numHiddenLayers = "num_hidden_layers"
    case numKeyValueHeads = "num_key_value_heads"
    case numQuantizers = "num_quantizers"
    case numSemanticQuantizers = "num_semantic_quantizers"
    case rmsNormEps = "rms_norm_eps"
    case ropeTheta = "rope_theta"
    case slidingWindow = "sliding_window"
    case upsampleRates = "upsample_rates"
    case upsamplingRatios = "upsampling_ratios"
  }

  init() {}

  init(from decoder: any Decoder) throws {
    let c = try decoder.container(keyedBy: CodingKeys.self)
    attentionBias = try c.decode(.attentionBias, or: attentionBias)
    latentDim = try c.decode(.latentDim, or: latentDim)
    codebookDim = try c.decode(.codebookDim, or: codebookDim)
    codebookSize = try c.decode(.codebookSize, or: codebookSize)
    decoderDim = try c.decode(.decoderDim, or: decoderDim)
    hiddenSize = try c.decode(.hiddenSize, or: hiddenSize)
    intermediateSize = try c.decode(.intermediateSize, or: intermediateSize)
    layerScaleInitialScale = try c.decode(.layerScaleInitialScale, or: layerScaleInitialScale)
    maxPositionEmbeddings = try c.decode(.maxPositionEmbeddings, or: maxPositionEmbeddings)
    headDim = try c.decode(.headDim, or: headDim)
    numAttentionHeads = try c.decode(.numAttentionHeads, or: numAttentionHeads)
    numHiddenLayers = try c.decode(.numHiddenLayers, or: numHiddenLayers)
    numKeyValueHeads = try c.decode(.numKeyValueHeads, or: numKeyValueHeads)
    numQuantizers = try c.decode(.numQuantizers, or: numQuantizers)
    numSemanticQuantizers = try c.decode(.numSemanticQuantizers, or: numSemanticQuantizers)
    rmsNormEps = try c.decode(.rmsNormEps, or: rmsNormEps)
    ropeTheta = try c.decode(.ropeTheta, or: ropeTheta)
    slidingWindow = try c.decode(.slidingWindow, or: slidingWindow)
    upsampleRates = try c.decode(.upsampleRates, or: upsampleRates)
    upsamplingRatios = try c.decode(.upsamplingRatios, or: upsamplingRatios)
  }
}

struct Qwen3TTSTokenizerEncoderConfig: Decodable, Sendable {
  /// Codes per second after the downsample. The checkpoint spells it `_frame_rate`.
  var frameRate = 12.5
  var audioChannels = 1
  var codebookDim = 256
  var codebookSize = 2048
  var compress = 2
  var dilationGrowthRate = 2
  var hiddenSize = 512
  var intermediateSize = 2048
  var kernelSize = 7
  var lastKernelSize = 3
  var numAttentionHeads = 8
  var numFilters = 64
  var numHiddenLayers = 8
  var numKeyValueHeads = 8
  var numQuantizers = 32
  var numResidualLayers = 1
  var residualKernelSize = 3
  var ropeTheta: Float = 10_000
  var samplingRate = 24_000
  var upsamplingRatios = [8, 6, 5, 4]
  var useCausalConv = true
  var useConvShortcut = false

  enum CodingKeys: String, CodingKey {
    case frameRate = "_frame_rate"
    case audioChannels = "audio_channels"
    case codebookDim = "codebook_dim"
    case codebookSize = "codebook_size"
    case compress
    case dilationGrowthRate = "dilation_growth_rate"
    case hiddenSize = "hidden_size"
    case intermediateSize = "intermediate_size"
    case kernelSize = "kernel_size"
    case lastKernelSize = "last_kernel_size"
    case numAttentionHeads = "num_attention_heads"
    case numFilters = "num_filters"
    case numHiddenLayers = "num_hidden_layers"
    case numKeyValueHeads = "num_key_value_heads"
    case numQuantizers = "num_quantizers"
    case numResidualLayers = "num_residual_layers"
    case residualKernelSize = "residual_kernel_size"
    case ropeTheta = "rope_theta"
    case samplingRate = "sampling_rate"
    case upsamplingRatios = "upsampling_ratios"
    case useCausalConv = "use_causal_conv"
    case useConvShortcut = "use_conv_shortcut"
  }

  init() {}

  init(from decoder: any Decoder) throws {
    let c = try decoder.container(keyedBy: CodingKeys.self)
    frameRate = try c.decode(.frameRate, or: frameRate)
    audioChannels = try c.decode(.audioChannels, or: audioChannels)
    codebookDim = try c.decode(.codebookDim, or: codebookDim)
    codebookSize = try c.decode(.codebookSize, or: codebookSize)
    compress = try c.decode(.compress, or: compress)
    dilationGrowthRate = try c.decode(.dilationGrowthRate, or: dilationGrowthRate)
    hiddenSize = try c.decode(.hiddenSize, or: hiddenSize)
    intermediateSize = try c.decode(.intermediateSize, or: intermediateSize)
    kernelSize = try c.decode(.kernelSize, or: kernelSize)
    lastKernelSize = try c.decode(.lastKernelSize, or: lastKernelSize)
    numAttentionHeads = try c.decode(.numAttentionHeads, or: numAttentionHeads)
    numFilters = try c.decode(.numFilters, or: numFilters)
    numHiddenLayers = try c.decode(.numHiddenLayers, or: numHiddenLayers)
    numKeyValueHeads = try c.decode(.numKeyValueHeads, or: numKeyValueHeads)
    numQuantizers = try c.decode(.numQuantizers, or: numQuantizers)
    numResidualLayers = try c.decode(.numResidualLayers, or: numResidualLayers)
    residualKernelSize = try c.decode(.residualKernelSize, or: residualKernelSize)
    ropeTheta = try c.decode(.ropeTheta, or: ropeTheta)
    samplingRate = try c.decode(.samplingRate, or: samplingRate)
    upsamplingRatios = try c.decode(.upsamplingRatios, or: upsamplingRatios)
    useCausalConv = try c.decode(.useCausalConv, or: useCausalConv)
    useConvShortcut = try c.decode(.useConvShortcut, or: useConvShortcut)
  }
}

/// `speech_tokenizer/config.json`.
struct Qwen3TTSTokenizerConfig: Decodable, Sendable {
  /// Absent from a checkpoint that cannot clone: the loader refuses it.
  var encoderConfig: Qwen3TTSTokenizerEncoderConfig?
  var decoderConfig = Qwen3TTSTokenizerDecoderConfig()
  var encoderValidNumQuantizers = 16
  var decodeUpsampleRate = 1920

  enum CodingKeys: String, CodingKey {
    case encoderConfig = "encoder_config"
    case decoderConfig = "decoder_config"
    case encoderValidNumQuantizers = "encoder_valid_num_quantizers"
    case decodeUpsampleRate = "decode_upsample_rate"
  }

  init(from decoder: any Decoder) throws {
    let c = try decoder.container(keyedBy: CodingKeys.self)
    encoderConfig = try c.decodeIfPresent(
      Qwen3TTSTokenizerEncoderConfig.self, forKey: .encoderConfig)
    decoderConfig = try c.decode(.decoderConfig, or: decoderConfig)
    encoderValidNumQuantizers = try c.decode(
      .encoderValidNumQuantizers, or: encoderValidNumQuantizers)
    decodeUpsampleRate = try c.decode(.decodeUpsampleRate, or: decodeUpsampleRate)
  }
}

/// `config.json`.
struct Qwen3TTSModelConfig: Decodable, Sendable {
  /// How the talker's linear layers are quantized: `quantization` (or its duplicate
  /// `quantization_config`). The 8-bit checkpoint says 64, 8, "affine"; the bfloat16 one has
  /// none.
  struct Quantization: Decodable, Sendable, Equatable {
    var groupSize: Int
    var bits: Int
    var mode: String = "affine"

    enum CodingKeys: String, CodingKey {
      case groupSize = "group_size"
      case bits
      case mode
    }

    init(groupSize: Int, bits: Int, mode: String = "affine") {
      self.groupSize = groupSize
      self.bits = bits
      self.mode = mode
    }

    init(from decoder: any Decoder) throws {
      let c = try decoder.container(keyedBy: CodingKeys.self)
      groupSize = try c.decode(Int.self, forKey: .groupSize)
      bits = try c.decode(Int.self, forKey: .bits)
      mode = try c.decode(.mode, or: mode)
    }
  }

  var talkerConfig = Qwen3TTSTalkerConfig()
  var speakerEncoderConfig = Qwen3TTSSpeakerEncoderConfig()
  var quantization: Quantization?
  /// "base" clones; "custom_voice" speaks in the voices `talkerConfig.spkId` names;
  /// "voice_design" is a checkpoint this port does not run.
  var ttsModelType = "base"
  var assistantTokenId = 77_091
  var imStartTokenId = 151_644
  var imEndTokenId = 151_645
  var ttsPadTokenId = 151_671
  var ttsBosTokenId = 151_672
  var ttsEosTokenId = 151_673

  enum CodingKeys: String, CodingKey {
    case talkerConfig = "talker_config"
    case speakerEncoderConfig = "speaker_encoder_config"
    case quantization
    case quantizationConfig = "quantization_config"
    case ttsModelType = "tts_model_type"
    case assistantTokenId = "assistant_token_id"
    case imStartTokenId = "im_start_token_id"
    case imEndTokenId = "im_end_token_id"
    case ttsPadTokenId = "tts_pad_token_id"
    case ttsBosTokenId = "tts_bos_token_id"
    case ttsEosTokenId = "tts_eos_token_id"
  }

  init() {}

  init(from decoder: any Decoder) throws {
    let c = try decoder.container(keyedBy: CodingKeys.self)
    talkerConfig = try c.decode(.talkerConfig, or: talkerConfig)
    speakerEncoderConfig = try c.decode(.speakerEncoderConfig, or: speakerEncoderConfig)
    quantization =
      try c.decodeIfPresent(Quantization.self, forKey: .quantization)
      ?? c.decodeIfPresent(Quantization.self, forKey: .quantizationConfig)
    ttsModelType = try c.decode(.ttsModelType, or: ttsModelType)
    assistantTokenId = try c.decode(.assistantTokenId, or: assistantTokenId)
    imStartTokenId = try c.decode(.imStartTokenId, or: imStartTokenId)
    imEndTokenId = try c.decode(.imEndTokenId, or: imEndTokenId)
    ttsPadTokenId = try c.decode(.ttsPadTokenId, or: ttsPadTokenId)
    ttsBosTokenId = try c.decode(.ttsBosTokenId, or: ttsBosTokenId)
    ttsEosTokenId = try c.decode(.ttsEosTokenId, or: ttsEosTokenId)
  }
}

/// `generation_config.json`: the sampling the checkpoint was published with.
struct Qwen3TTSGenerationConfig: Decodable, Sendable, Equatable {
  var temperature: Float = 0.9
  var topK = 50
  var topP: Float = 1.0
  var repetitionPenalty: Float = 1.05
  var maxNewTokens = 8192

  enum CodingKeys: String, CodingKey {
    case temperature
    case topK = "top_k"
    case topP = "top_p"
    case repetitionPenalty = "repetition_penalty"
    case maxNewTokens = "max_new_tokens"
  }

  init() {}

  init(from decoder: any Decoder) throws {
    let c = try decoder.container(keyedBy: CodingKeys.self)
    temperature = try c.decode(.temperature, or: temperature)
    topK = try c.decode(.topK, or: topK)
    topP = try c.decode(.topP, or: topP)
    repetitionPenalty = try c.decode(.repetitionPenalty, or: repetitionPenalty)
    maxNewTokens = try c.decode(.maxNewTokens, or: maxNewTokens)
  }
}
