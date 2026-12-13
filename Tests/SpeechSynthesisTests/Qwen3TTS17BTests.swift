import AudioModels
import CryptoKit
import Foundation
import MLX
import MLXNN
import Testing

@testable import SpeechSynthesis

/// Qwen3-TTS 1.7B Base in bfloat16, offline: its entry, its config (Fixtures/checkpoint-1.7b,
/// byte for byte the pinned one) and its tensors' names and shapes (Fixtures/tensors-1.7b.json,
/// from the 3.9 GB file's safetensors header) against the network, with zeros for weights.
/// Every other small file of the checkpoint is the 0.6B's, which Fixtures/checkpoint holds.
@Suite("Qwen3-TTS 1.7B", .serialized)
struct Qwen3TTS17BTests {
  init() { MLXTestSupport.metalLibrary }

  private let hex = Set("0123456789abcdef")
  private let entry = ModelEntry.qwen3TTS17BBaseBF16

  private func config() throws -> Qwen3TTSModelConfig {
    try Fixtures.json(
      Qwen3TTSModelConfig.self, Fixtures.checkpoint17B.appending(path: "config.json"))
  }

  // MARK: Entry

  @Test func isPinnedAndChecked() throws {
    let source = try #require(entry.huggingFace)
    #expect(source.repo == "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16")
    #expect(source.revision == "a6eb4f68e4b056f1215157bb696209bc82a6db48")
    #expect(source.packagePath == "")
    #expect(source.format == .mlx)
    for file in source.files {
      #expect(file.bytes > 0, "\(file.path) has no size")
      #expect(file.sha256.count == 64 && file.sha256.allSatisfy(hex.contains), "\(file.path)")
    }
    #expect(entry.totalBytes == 4_544_171_015)
  }

  /// The same files as the 0.6B's, and all but the config and the weights byte for byte its.
  @Test func pinsTheSameFilesAsTheSmallerModel() throws {
    let source = try #require(entry.huggingFace)
    let small = try #require(ModelEntry.qwen3TTS06BBase8bit.huggingFace)
    #expect(source.files.map(\.path) == small.files.map(\.path))
    let smallHashes = Dictionary(uniqueKeysWithValues: small.files.map { ($0.path, $0.sha256) })
    for file in source.files where !["config.json", "model.safetensors"].contains(file.path) {
      #expect(file.sha256 == smallHashes[file.path], "\(file.path)")
    }
  }

  @Test func theConfigFixtureIsThePinnedOne() throws {
    let pinned = try #require(entry.huggingFace?.files.first { $0.path == "config.json" })
    let data = try Data(contentsOf: Fixtures.checkpoint17B.appending(path: "config.json"))
    let hash = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    #expect(hash == pinned.sha256)
    #expect(data.count == pinned.bytes)
  }

  @Test func isASpeakEntryOfItsOwn() {
    #expect(entry.id == "qwen3-tts-1.7b-base-bf16")
    #expect(entry.id != ModelEntry.qwen3TTS06BBase8bit.id)
    #expect(entry.step == .speak)
    #expect(entry.license == .apache2)
    #expect(entry.attribution?.contains("Qwen3-TTS-12Hz-1.7B-Base") == true)
    #expect(!entry.summary.contains("—"))
  }

  // MARK: Config

  @Test func theConfigIsTheWiderUnquantizedBase() throws {
    let config = try config()
    #expect(config.ttsModelType == "base")
    #expect(config.quantization == nil)
    #expect(config.speakerEncoderConfig.encDim == 2048)
    let talker = config.talkerConfig
    #expect(talker.hiddenSize == 2048)
    #expect(talker.intermediateSize == 6144)
    #expect(talker.numHiddenLayers == 28)
    #expect(talker.mropeSection == [24, 20, 20])
    // The code predictor stays 1024 wide, so the talker reaches it through a projection.
    #expect(talker.codePredictorConfig?.hiddenSize == 1024)
    let named = SpeechLanguage.allCases.filter { $0 != .auto }.map(\.rawValue)
    #expect(Set(named) == Set(talker.codecLanguageId.keys))
  }

  // MARK: Loading

  @Test func everyTensorOfTheCheckpointFindsItsPlace() throws {
    let layout = try Fixtures.json(
      [String: [String: Fixtures.Tensor]].self, Fixtures.root.appending(path: "tensors-1.7b.json"))
    let tensors = try #require(layout["model.safetensors"])
    #expect(tensors.count == 480)
    #expect(tensors.values.allSatisfy { $0.dtype == "BF16" })
    let weights = tensors.mapValues { MLXArray.zeros($0.shape, dtype: .bfloat16) }
    let dtypes: [String: DType] = ["BF16": .bfloat16, "F32": .float32, "U32": .uint32]
    let speechWeights = try #require(try Fixtures.tensors()["speech_tokenizer/model.safetensors"])
      .mapValues { MLXArray.zeros($0.shape, dtype: dtypes[$0.dtype]!) }
    let tokenizerConfig = try Fixtures.json(
      Qwen3TTSTokenizerConfig.self,
      Fixtures.checkpoint.appending(path: "speech_tokenizer/config.json"))
    let (talker, speakerEncoder, _) = try Qwen3TTSModel.assemble(
      config: try config(), tokenizerConfig: tokenizerConfig, weights: weights,
      speechWeights: speechWeights)
    let layers = talker.leafModules().flattened().map(\.1)
    #expect(!layers.contains { $0 is QuantizedLinear })
    #expect(talker.codePredictor.projection != nil)
    #expect(talker.codecHead.weight.shape == [3072, 2048])
    // The x-vector is as wide as the talker it is placed in.
    #expect(
      try #require(speakerEncoder).parameters().flattened().contains {
        $0.0 == "fc.weight" && $0.1.dim(0) == 2048
      })
  }

  @Test func anXVectorNarrowerThanTheTalkerIsRefused() throws {
    var config = try config()
    config.speakerEncoderConfig.encDim = 1024
    let tokenizerConfig = try Fixtures.json(
      Qwen3TTSTokenizerConfig.self,
      Fixtures.checkpoint.appending(path: "speech_tokenizer/config.json"))
    #expect(
      throws: SpeechSynthesisError.unexpectedModel("a 1024-wide x-vector for a 2048-wide talker")
    ) {
      _ = try Qwen3TTSModel.assemble(
        config: config, tokenizerConfig: tokenizerConfig, weights: [:], speechWeights: [:])
    }
  }
}
