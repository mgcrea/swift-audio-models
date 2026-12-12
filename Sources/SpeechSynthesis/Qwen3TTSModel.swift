import Foundation
@preconcurrency import MLX
import MLXNN
import MLXSupport

/// What a reference clip gives the model, computed once per clip.
struct ReferenceAudio {
  /// The speaker encoder's x-vector, [1, talker width]: 1024 for the 0.6B, 2048 for the 1.7B.
  let speakerEmbedding: MLXArray
  /// The speech tokenizer's codes, [1, 16, frames].
  let codes: MLXArray
}

/// Qwen3-TTS Base (0.6B 8-bit or 1.7B bfloat16), cloning only: the talker and its code
/// predictor, the speaker encoder, the speech tokenizer and the text tokenizer, read from an
/// installed checkpoint.
/// Rewritten from mlx-audio-swift's Qwen3TTS.swift (MIT, see NOTICE.txt): its in-context
/// ("ICL") path as Python mlx-audio 0.5.9's `_generate_icl` runs it, without CustomVoice,
/// VoiceDesign, streaming or downloading.
final class Qwen3TTSModel: @unchecked Sendable {
  // @unchecked: MLX modules and arrays, used by one SpeechSynthesizer, one call at a time.
  static let sampleRate = 24_000.0

  let config: Qwen3TTSModelConfig
  let generation: Qwen3TTSGenerationConfig
  let talker: Qwen3TTSTalkerForConditionalGeneration
  let speakerEncoder: Qwen3TTSSpeakerEncoder
  let speechTokenizer: Qwen3TTSSpeechTokenizer
  let tokenizer: QwenTokenizer

  /// Reads `folder`, an installed checkpoint, and writes nothing to it. Sets MLX's precision
  /// first, as the first MLX work in a process must (`MLXPrecision`), and throws
  /// `SpeechSynthesisError.imprecise` when the GPU still computes float32 as TF32.
  init(folder: URL) throws {
    MLXPrecision.configure()
    let error = MLXPrecision.matmulError()
    guard error < MLXPrecision.tolerance else { throw SpeechSynthesisError.imprecise(error) }
    func decode<T: Decodable>(_ type: T.Type, _ path: String) throws -> T {
      let url = folder.appending(path: path)
      guard let data = try? Data(contentsOf: url) else {
        throw SpeechSynthesisError.unexpectedModel("\(path) is missing")
      }
      do {
        return try JSONDecoder().decode(type, from: data)
      } catch {
        throw SpeechSynthesisError.unexpectedModel("\(path) is unreadable")
      }
    }
    config = try decode(Qwen3TTSModelConfig.self, "config.json")
    guard config.ttsModelType == "base" else {
      throw SpeechSynthesisError.unexpectedModel(
        "a \(config.ttsModelType) checkpoint, and cloning a voice needs the base one")
    }
    generation = try decode(Qwen3TTSGenerationConfig.self, "generation_config.json")
    let tokenizerConfig = try decode(Qwen3TTSTokenizerConfig.self, "speech_tokenizer/config.json")
    do {
      tokenizer = try QwenTokenizer(folder: folder)
    } catch {
      throw SpeechSynthesisError.unexpectedModel("its text tokenizer: \(error)")
    }

    (talker, speakerEncoder, speechTokenizer) = try Self.assemble(
      config: config, tokenizerConfig: tokenizerConfig, weights: try Self.loadWeights(in: folder),
      speechWeights: try Self.loadWeights(in: folder.appending(path: "speech_tokenizer")))
    eval(talker.parameters(), speakerEncoder.parameters(), speechTokenizer.parameters())
  }

  /// The three networks with the checkpoint's tensors in place, not yet evaluated: every
  /// tensor checked for its name and shape, none missing and none left over. `weights` are
  /// `model.safetensors`' (the talker's and the speaker encoder's), `speechWeights`
  /// `speech_tokenizer/model.safetensors`', both as stored.
  static func assemble(
    config: Qwen3TTSModelConfig, tokenizerConfig: Qwen3TTSTokenizerConfig,
    weights: [String: MLXArray], speechWeights: [String: MLXArray]
  ) throws -> (
    Qwen3TTSTalkerForConditionalGeneration, Qwen3TTSSpeakerEncoder, Qwen3TTSSpeechTokenizer
  ) {
    guard let encoderConfig = tokenizerConfig.encoderConfig else {
      throw SpeechSynthesisError.unexpectedModel("its speech tokenizer has no encoder")
    }
    // The x-vector takes a place in the talker's prompt, so it is as wide as the talker.
    guard config.speakerEncoderConfig.encDim == config.talkerConfig.hiddenSize else {
      throw SpeechSynthesisError.unexpectedModel(
        "a \(config.speakerEncoderConfig.encDim)-wide x-vector for a "
          + "\(config.talkerConfig.hiddenSize)-wide talker")
    }
    let talker = Qwen3TTSTalkerForConditionalGeneration(config: config.talkerConfig)
    let talkerWeights = Qwen3TTSTalkerForConditionalGeneration.sanitize(weights: weights)
    // Only the talker's linear layers are quantized, each one with `.scales` beside it.
    if let quantization = config.quantization {
      guard let mode = QuantizationMode(rawValue: quantization.mode) else {
        throw SpeechSynthesisError.unexpectedModel("quantization mode \(quantization.mode)")
      }
      quantize(model: talker) { path, _ in
        talkerWeights["\(path).scales"] == nil
          ? nil : (quantization.groupSize, quantization.bits, mode)
      }
    }
    let speakerEncoder = Qwen3TTSSpeakerEncoder(config: config.speakerEncoderConfig)
    let speechTokenizer = Qwen3TTSSpeechTokenizer(
      config: tokenizerConfig, encoderConfig: encoderConfig)
    try load(talkerWeights, into: talker, "talker")
    try load(
      Qwen3TTSSpeakerEncoder.sanitize(weights: weights), into: speakerEncoder, "speaker encoder")
    try load(
      Qwen3TTSSpeechTokenizer.sanitize(weights: speechWeights), into: speechTokenizer,
      "speech tokenizer")
    return (talker, speakerEncoder, speechTokenizer)
  }

  /// Every `.safetensors` file directly in `folder`, merged.
  private static func loadWeights(in folder: URL) throws -> [String: MLXArray] {
    let files =
      (try? FileManager.default.contentsOfDirectory(
        at: folder, includingPropertiesForKeys: nil)) ?? []
    var weights: [String: MLXArray] = [:]
    for file in files where file.pathExtension == "safetensors" {
      weights.merge(try loadArrays(url: file)) { _, new in new }
    }
    guard !weights.isEmpty else {
      throw SpeechSynthesisError.unexpectedModel(
        "no weights in \(folder.lastPathComponent)")
    }
    return weights
  }

  /// Puts `weights` into `module`, refusing any tensor it lacks, does not use, or shapes
  /// otherwise.
  private static func load(_ weights: [String: MLXArray], into module: Module, _ name: String)
    throws
  {
    do {
      try module.update(
        parameters: ModuleParameters.unflattened(weights.map { ($0.key, $0.value) }),
        verify: .all)
    } catch {
      throw SpeechSynthesisError.unexpectedModel("the \(name)'s weights: \(error)")
    }
  }

  /// A reference clip's x-vector and codes. `samples` are 24 kHz mono.
  func reference(_ samples: [Float]) -> ReferenceAudio {
    let embedding = speakerEncoder(SpeakerMel.compute(samples))
    let codes = speechTokenizer.encode(MLXArray(samples))
    eval(embedding, codes)
    return ReferenceAudio(speakerEmbedding: embedding, codes: codes)
  }

  /// The codec token asking for `language`, nil for automatic.
  func languageID(_ language: SpeechLanguage) throws -> Int? {
    guard language != .auto else { return nil }
    guard let id = config.talkerConfig.codecLanguageId[language.rawValue] else {
      throw SpeechSynthesisError.unexpectedModel("it has no \(language.rawValue)")
    }
    return id
  }

  /// The audio of `generated` codes alone: decoded after the reference's codes, as the model
  /// was trained to continue them, with the reference's share of the samples cut off.
  func decode(_ generated: MLXArray, after reference: ReferenceAudio) -> [Float] {
    let referenceCodes = reference.codes.transposed(0, 2, 1)
    let codes = concatenated([referenceCodes, generated], axis: 1)
    var audio = speechTokenizer.decode(codes)
    let cut = Int(
      Double(referenceCodes.dim(1)) / Double(max(codes.dim(1), 1)) * Double(audio.dim(0)))
    if cut > 0, cut < audio.dim(0) { audio = audio[cut...] }
    let samples = audio.asArray(Float.self)
    Memory.clearCache()
    return samples
  }
}
