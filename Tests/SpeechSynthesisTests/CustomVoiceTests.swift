import AudioModels
import CryptoKit
import Foundation
import MLX
import MLXNN
import Testing

@testable import SpeechSynthesis

/// Qwen3-TTS 0.6B CustomVoice 8-bit, offline: its entry, its config (Fixtures/checkpoint-customvoice,
/// byte for byte the pinned one), its tensors' names and shapes (Fixtures/tensors-customvoice.json,
/// from the 1.3 GB file's safetensors header) against the network with zeros for weights, its
/// voices and its prompt. Every other small file of the checkpoint is the Base 0.6B's, which
/// Fixtures/checkpoint holds.
@Suite("Qwen3-TTS CustomVoice", .serialized)
struct CustomVoiceTests {
  init() { MLXTestSupport.metalLibrary }

  private let hex = Set("0123456789abcdef")
  private let entry = ModelEntry.qwen3TTS06BCustomVoice8bit

  private func config() throws -> Qwen3TTSModelConfig {
    try Fixtures.json(
      Qwen3TTSModelConfig.self, Fixtures.checkpointCustomVoice.appending(path: "config.json"))
  }

  private func tokenizerConfig() throws -> Qwen3TTSTokenizerConfig {
    try Fixtures.json(
      Qwen3TTSTokenizerConfig.self,
      Fixtures.checkpoint.appending(path: "speech_tokenizer/config.json"))
  }

  // MARK: Entry

  @Test func isPinnedAndChecked() throws {
    let source = try #require(entry.huggingFace)
    #expect(source.repo == "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit")
    #expect(source.revision == "049ef77fe8816b536193c0c25f9a214d17921282")
    #expect(source.packagePath == "")
    #expect(source.format == .mlx)
    for file in source.files {
      #expect(file.bytes > 0, "\(file.path) has no size")
      #expect(file.sha256.count == 64 && file.sha256.allSatisfy(hex.contains), "\(file.path)")
    }
    #expect(entry.totalBytes == 1_973_500_917)
  }

  /// The Base 0.6B's files, all but the config and the talker's weights byte for byte its: the
  /// 682 MB speech tokenizer among them.
  @Test func sharesEverythingButItsTalkerWithBase() throws {
    let source = try #require(entry.huggingFace)
    let base = try #require(ModelEntry.qwen3TTS06BBase8bit.huggingFace)
    #expect(source.files.map(\.path) == base.files.map(\.path))
    let baseHashes = Dictionary(uniqueKeysWithValues: base.files.map { ($0.path, $0.sha256) })
    for file in source.files {
      let same = file.sha256 == baseHashes[file.path]
      #expect(same == !["config.json", "model.safetensors"].contains(file.path), "\(file.path)")
    }
  }

  @Test func theConfigFixtureIsThePinnedOne() throws {
    let pinned = try #require(entry.huggingFace?.files.first { $0.path == "config.json" })
    let data = try Data(
      contentsOf: Fixtures.checkpointCustomVoice.appending(path: "config.json"))
    let hash = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    #expect(hash == pinned.sha256)
    #expect(data.count == pinned.bytes)
  }

  @Test func isASpeakEntryOfItsOwn() {
    #expect(entry.id == "qwen3-tts-0.6b-customvoice-8bit")
    #expect(entry.id != ModelEntry.qwen3TTS06BBase8bit.id)
    #expect(entry.displayName != ModelEntry.qwen3TTS06BBase8bit.displayName)
    #expect(entry.step == .speak)
    #expect(entry.license == .apache2)
    #expect(entry.attribution?.contains("Qwen3-TTS-12Hz-0.6B-CustomVoice") == true)
    #expect(!entry.summary.contains("—"))
  }

  // MARK: Config

  @Test func theConfigNamesNineVoicesAndTwoDialects() throws {
    let config = try config()
    #expect(config.ttsModelType == "custom_voice")
    #expect(config.quantization == .init(groupSize: 64, bits: 8))
    let talker = config.talkerConfig
    #expect(
      Set(talker.spkId.keys)
        == ["aiden", "dylan", "eric", "ono_anna", "ryan", "serena", "sohee", "uncle_fu", "vivian"])
    #expect(talker.spkId["ryan"] == 3061)
    #expect(talker.spkIsDialect == ["eric": "sichuan_dialect", "dylan": "beijing_dialect"])
    let named = SpeechLanguage.allCases.filter { $0 != .auto }.map(\.rawValue)
    #expect(Set(named).isSubset(of: Set(talker.codecLanguageId.keys)))
  }

  @Test func aBaseConfigHasNoVoices() throws {
    let base = try Fixtures.json(
      Qwen3TTSModelConfig.self, Fixtures.checkpoint.appending(path: "config.json"))
    #expect(base.talkerConfig.spkId.isEmpty)
    #expect(base.talkerConfig.spkIsDialect.isEmpty)
  }

  @Test func onlyBaseAndCustomVoiceRun() {
    #expect(Qwen3TTSModel.runs("base"))
    #expect(Qwen3TTSModel.runs("custom_voice"))
    #expect(!Qwen3TTSModel.runs("voice_design"))
  }

  // MARK: Loading

  /// Every tensor finds its place in the talker; there is no speaker encoder to load, and none
  /// is made.
  @Test func everyTensorOfTheCheckpointFindsItsPlaceAndNoSpeakerEncoderIsMade() throws {
    let layout = try Fixtures.json(
      [String: [String: Fixtures.Tensor]].self,
      Fixtures.root.appending(path: "tensors-customvoice.json"))
    let tensors = try #require(layout["model.safetensors"])
    #expect(tensors.keys.allSatisfy { $0.hasPrefix("talker.") })
    let dtypes: [String: DType] = ["BF16": .bfloat16, "F32": .float32, "U32": .uint32]
    let weights = tensors.mapValues { MLXArray.zeros($0.shape, dtype: dtypes[$0.dtype]!) }
    let speechWeights = try #require(try Fixtures.tensors()["speech_tokenizer/model.safetensors"])
      .mapValues { MLXArray.zeros($0.shape, dtype: dtypes[$0.dtype]!) }
    let (talker, speakerEncoder, _) = try Qwen3TTSModel.assemble(
      config: try config(), tokenizerConfig: try tokenizerConfig(), weights: weights,
      speechWeights: speechWeights)
    #expect(speakerEncoder == nil)
    #expect(talker.leafModules().flattened().map(\.1).contains { $0 is QuantizedLinear })
  }

  @Test func aCustomVoiceConfigWithoutVoicesIsRefused() throws {
    var config = try config()
    config.talkerConfig.spkId = [:]
    #expect(
      throws: SpeechSynthesisError.unexpectedModel("a custom_voice checkpoint with no voices")
    ) {
      _ = try Qwen3TTSModel.assemble(
        config: config, tokenizerConfig: try tokenizerConfig(), weights: [:], speechWeights: [:])
    }
  }

  // MARK: Voices

  @Test func aVoiceIsFoundInAnyCaseWithItsLanguage() throws {
    let talker = try config().talkerConfig
    let french = try Qwen3TTSModel.presetVoice("Ryan", language: .french, config: talker)
    #expect(french.speakerID == 3061)
    #expect(french.languageID == talker.codecLanguageId["french"])
    let automatic = try Qwen3TTSModel.presetVoice("vivian", language: .auto, config: talker)
    #expect(automatic.languageID == nil)
  }

  /// As Python: a dialect voice speaks its dialect for Chinese or automatic, and the language
  /// asked for otherwise.
  @Test func aDialectVoiceSpeaksItsDialectInChinese() throws {
    let talker = try config().talkerConfig
    let sichuan = try #require(talker.codecLanguageId["sichuan_dialect"])
    #expect(
      try Qwen3TTSModel.presetVoice("Eric", language: .chinese, config: talker).languageID
        == sichuan)
    #expect(
      try Qwen3TTSModel.presetVoice("eric", language: .auto, config: talker).languageID
        == sichuan)
    #expect(
      try Qwen3TTSModel.presetVoice("eric", language: .english, config: talker).languageID
        == talker.codecLanguageId["english"])
  }

  @Test func anUnknownVoiceIsRefused() throws {
    let talker = try config().talkerConfig
    #expect(throws: SpeechSynthesisError.unknownVoice("Marie")) {
      _ = try Qwen3TTSModel.presetVoice("Marie", language: .french, config: talker)
    }
  }

  // MARK: Prompt

  @Test func theIDsAreTheTextsAlone() throws {
    let tokenizer = try QwenTokenizer(folder: Fixtures.checkpoint)
    let ids = Qwen3TTSPrompt.ids(text: "Bonjour, les enfants.", tokenizer: tokenizer)
    #expect(ids.role == [151_644, 77_091, 198])
    #expect(ids.text == tokenizer.encode("Bonjour, les enfants."))
  }

  /// Role (3), the codec prefix less its last position (think, think-bos, language, think-eos,
  /// voice, pad: 6), the words and end-of-text (2 + 1), then codec bos (1). Without a language
  /// the prefix is one shorter. The last position is a text pad over the codec bos.
  @Test func thePromptHasPythonsLayout() {
    let (talker, config) = TinyTalker.make()
    let ids = Qwen3TTSPrompt.IDs(role: [151_644, 77_091, 198], text: [9, 10])
    let french = Qwen3TTSPrompt(
      talker: talker, config: config, ids: ids, speakerID: 7, languageID: 2061)
    #expect(french.inputs.shape == [1, 13, 16])
    #expect(french.inputs.dtype == .bfloat16)
    let automatic = Qwen3TTSPrompt(
      talker: talker, config: config, ids: ids, speakerID: 7, languageID: nil)
    #expect(automatic.inputs.shape == [1, 12, 16])

    let codec = talker.getInputEmbeddings()
    let bos = codec(MLXArray([Int32(config.talkerConfig.codecBosId)])[.newAxis])
    let last = french.inputs[0..., (-1)..., 0...]
    #expect(allClose(last, french.textPad + bos).item(Bool.self))
    // The voice's token sits fifth in the codec prefix, under a text pad.
    let voice = codec(MLXArray([Int32(7)])[.newAxis])
    #expect(allClose(french.inputs[0..., 7..<8, 0...], french.textPad + voice).item(Bool.self))
  }

  // MARK: Length

  @Test func maxDurationCapsTheCodes() {
    let parameters = SamplingParameters(checkpoint: Qwen3TTSGenerationConfig())
    #expect(parameters.repetitionPenalty == 1.05)
    #expect(parameters.maxTokens == 8192)
    #expect(SpeechSynthesizer.capped(parameters, nil).maxTokens == 8192)
    #expect(SpeechSynthesizer.capped(parameters, 10).maxTokens == 125)
    #expect(SpeechSynthesizer.capped(parameters, 0).maxTokens == 1)
    #expect(SpeechSynthesizer.capped(parameters, 10_000).maxTokens == 8192)
    // No cap, rather than a crash converting to Int.
    #expect(SpeechSynthesizer.capped(parameters, .infinity).maxTokens == 8192)
    #expect(SpeechSynthesizer.capped(parameters, .nan).maxTokens == 8192)
    #expect(SpeechSynthesizer.capped(parameters, 1e300).maxTokens == 8192)
  }
}
