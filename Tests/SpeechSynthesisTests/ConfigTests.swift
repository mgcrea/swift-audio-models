import Foundation
import Testing

@testable import SpeechSynthesis

/// The checkpoint's configuration files (Fixtures/checkpoint, byte for byte the pinned ones).
@Suite("Qwen3-TTS configuration")
struct ConfigTests {
  private func decode<T: Decodable>(_ type: T.Type, _ path: String) throws -> T {
    try Fixtures.json(type, Fixtures.checkpoint.appending(path: path))
  }

  @Test func theModelConfigIsTheBaseCheckpointQuantizedTo8Bits() throws {
    let config = try decode(Qwen3TTSModelConfig.self, "config.json")
    #expect(config.ttsModelType == "base")
    #expect(config.quantization == .init(groupSize: 64, bits: 8, mode: "affine"))
    #expect(config.assistantTokenId == 77_091)
    #expect(config.imStartTokenId == 151_644)
    #expect(config.imEndTokenId == 151_645)
    #expect(config.ttsPadTokenId == 151_671)
    #expect(config.ttsBosTokenId == 151_672)
    #expect(config.ttsEosTokenId == 151_673)
    #expect(config.speakerEncoderConfig.encDim == 1024)
    #expect(config.speakerEncoderConfig.sampleRate == 24_000)
    // The rest of the speaker encoder is the defaults: the checkpoint leaves them out.
    #expect(config.speakerEncoderConfig.encChannels == [512, 512, 512, 512, 1536])
  }

  @Test func theTalkerReadsItsMRoPEAndCodecTokens() throws {
    let talker = try decode(Qwen3TTSModelConfig.self, "config.json").talkerConfig
    #expect(talker.numHiddenLayers == 28)
    #expect(talker.hiddenSize == 1024)
    #expect(talker.textHiddenSize == 2048)
    #expect(talker.vocabSize == 3072)
    #expect(talker.numCodeGroups == 16)
    #expect(talker.mropeSection == [24, 20, 20])
    #expect(talker.codecEosTokenId == 2150)
    #expect(talker.codecPadId == 2148 && talker.codecBosId == 2149)
    #expect(talker.codePredictorConfig?.numHiddenLayers == 5)
    #expect(talker.codePredictorConfig?.vocabSize == 2048)
  }

  /// `SpeechLanguage`'s raw values are the checkpoint's keys, every one of them: "fr" would
  /// silently mean no language.
  @Test func everySpeechLanguageIsACheckpointKey() throws {
    let languages = try decode(Qwen3TTSModelConfig.self, "config.json").talkerConfig
      .codecLanguageId
    #expect(languages["french"] == 2061)
    let named = SpeechLanguage.allCases.filter { $0 != .auto }.map(\.rawValue)
    #expect(Set(named) == Set(languages.keys))
  }

  @Test func theSpeechTokenizerHasItsEncoder() throws {
    let config = try decode(Qwen3TTSTokenizerConfig.self, "speech_tokenizer/config.json")
    let encoder = try #require(config.encoderConfig)
    #expect(encoder.frameRate == 12.5)
    #expect(encoder.upsamplingRatios == [8, 6, 5, 4])
    #expect(encoder.numQuantizers == 32)
    #expect(config.encoderValidNumQuantizers == 16)
    #expect(config.decodeUpsampleRate == 1920)
    #expect(config.decoderConfig.upsampleRates == [8, 5, 4, 3])
    #expect(config.decoderConfig.numQuantizers == 16)
  }

  @Test func theGenerationConfigIsTheCheckpoints() throws {
    let generation = try decode(Qwen3TTSGenerationConfig.self, "generation_config.json")
    #expect(generation.temperature == 0.9)
    #expect(generation.topK == 50)
    #expect(generation.topP == 1)
    #expect(generation.repetitionPenalty == 1.05)
    #expect(generation.maxNewTokens == 8192)
  }

  @Test func anEmptyConfigReadsAsTheDefaults() throws {
    let config = try JSONDecoder().decode(Qwen3TTSModelConfig.self, from: Data("{}".utf8))
    #expect(config.ttsModelType == "base")
    #expect(config.quantization == nil)
    #expect(config.talkerConfig.numHiddenLayers == 28)
  }
}
