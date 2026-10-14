import Foundation
import MLX
import MLXNN
import Testing

@testable import SpeechSynthesis

/// The loader against the checkpoint's own tensor names and shapes (Fixtures/tensors.json, from
/// the two files' safetensors headers), with zeros in place of the 2 GB of weights: every
/// tensor must find its place in the vendored network, renamed Mimi types included, and the
/// zeros are never computed. The real weights are loaded by the live suite.
@Suite("Qwen3-TTS loading", .serialized)
struct Qwen3TTSLoadingTests {
  init() { MLXTestSupport.metalLibrary }

  private func zeros(_ file: String) throws -> [String: MLXArray] {
    let layout = try Fixtures.tensors()
    let dtypes: [String: DType] = ["BF16": .bfloat16, "F32": .float32, "U32": .uint32]
    return try #require(layout[file]).mapValues {
      MLXArray.zeros($0.shape, dtype: dtypes[$0.dtype]!)
    }
  }

  private func configs() throws -> (Qwen3TTSModelConfig, Qwen3TTSTokenizerConfig) {
    (
      try Fixtures.json(
        Qwen3TTSModelConfig.self, Fixtures.checkpoint.appending(path: "config.json")),
      try Fixtures.json(
        Qwen3TTSTokenizerConfig.self,
        Fixtures.checkpoint.appending(path: "speech_tokenizer/config.json"))
    )
  }

  @Test func everyTensorOfTheCheckpointFindsItsPlace() throws {
    let (config, tokenizerConfig) = try configs()
    let weights = try zeros("model.safetensors")
    let speechWeights = try zeros("speech_tokenizer/model.safetensors")
    #expect(weights.count == 976)
    #expect(speechWeights.count == 496)
    let (talker, _, _) = try Qwen3TTSModel.assemble(
      config: config, tokenizerConfig: tokenizerConfig, weights: weights,
      speechWeights: speechWeights)
    // The talker's 249 linear layers are 8-bit, each where its `.scales` is; no embedding is.
    let layers = talker.leafModules().flattened().map(\.1)
    #expect(layers.filter { $0 is QuantizedLinear }.count == 249)
    #expect(!layers.contains { $0 is QuantizedEmbedding })
  }

  @Test func aMissingTensorIsRefused() throws {
    let (config, tokenizerConfig) = try configs()
    var speechWeights = try zeros("speech_tokenizer/model.safetensors")
    let dropped = try #require(speechWeights.keys.sorted().first)
    speechWeights[dropped] = nil
    #expect(throws: SpeechSynthesisError.self) {
      _ = try Qwen3TTSModel.assemble(
        config: config, tokenizerConfig: tokenizerConfig, weights: try zeros("model.safetensors"),
        speechWeights: speechWeights)
    }
  }

  @Test func aSpeechTokenizerWithoutItsEncoderIsRefused() throws {
    var (config, tokenizerConfig) = try configs()
    tokenizerConfig.encoderConfig = nil
    config.quantization = nil
    #expect(throws: SpeechSynthesisError.unexpectedModel("its speech tokenizer has no encoder")) {
      _ = try Qwen3TTSModel.assemble(
        config: config, tokenizerConfig: tokenizerConfig, weights: [:], speechWeights: [:])
    }
  }
}
