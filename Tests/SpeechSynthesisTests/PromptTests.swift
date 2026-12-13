import MLX
import MLXNN
import Testing

@testable import SpeechSynthesis

/// The cloning prompt's layout, on a tiny randomly initialised talker cast to bfloat16 as the
/// checkpoint's is.
@Suite("Cloning prompt", .serialized)
struct PromptTests {
  init() { MLXTestSupport.metalLibrary }

  private func reference(groups: Int = 4, frames: Int = 5) -> ReferenceAudio {
    ReferenceAudio(
      speakerEmbedding: MLXRandom.normal([1, 16]),  // float32, as the encoder gives it
      codes: MLXArray((0..<(groups * frames)).map { Int32($0 % 7) }, [1, groups, frames]))
  }

  /// Fix 5: the x-vector joins the prompt as bfloat16, as Python casts it; float32 would
  /// promote the whole prompt and change every number after it.
  @Test func thePromptStaysInTheEmbeddingsDtype() {
    let (talker, config) = TinyTalker.make()
    let prompt = Qwen3TTSPrompt(
      talker: talker, config: config, ids: .init(role: [151_644, 77_091, 198], text: [9, 10]),
      reference: reference(), languageID: 2061)
    #expect(prompt.inputs.dtype == .bfloat16)
    #expect(prompt.textPad.shape == [1, 1, 16])
  }

  /// Role (3), the codec prefix less its last position (think, think-bos, language, think-eos,
  /// x-vector, pad: 6), the words and end-of-text (2 + 1), codec bos and the clip's frames
  /// (1 + 5). Without a language the prefix is one shorter.
  @Test func thePromptHasPythonsLength() {
    let (talker, config) = TinyTalker.make()
    let ids = Qwen3TTSPrompt.IDs(role: [151_644, 77_091, 198], text: [9, 10])
    let french = Qwen3TTSPrompt(
      talker: talker, config: config, ids: ids, reference: reference(), languageID: 2061)
    #expect(french.inputs.shape == [1, 18, 16])
    let automatic = Qwen3TTSPrompt(
      talker: talker, config: config, ids: ids, reference: reference(), languageID: nil)
    #expect(automatic.inputs.shape == [1, 17, 16])
  }

  /// The transcript's ids, then the text's, cut out of the ChatML strings as Python cuts them.
  @Test func theIDsAreTheTranscriptsThenTheTexts() throws {
    let tokenizer = try QwenTokenizer(folder: Fixtures.checkpoint)
    let ids = Qwen3TTSPrompt.ids(
      text: "Bonjour, les enfants.", referenceText: "Il était une fois.", tokenizer: tokenizer)
    #expect(ids.role == [151_644, 77_091, 198])
    #expect(
      ids.text
        == tokenizer.encode("Il était une fois.") + tokenizer.encode("Bonjour, les enfants."))
  }
}
