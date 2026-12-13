import Foundation
@preconcurrency import MLX
import MLXNN

/// The talker's prompt. For cloning, as Python's `_prepare_icl_generation_inputs` builds it:
/// the role tokens; the codec prefix (language, x-vector, pad, bos) under text-side pads; the
/// reference transcript and the new text, each position over a codec pad; then the
/// reference's codes, each position over a text pad.
struct Qwen3TTSPrompt {
  /// The token ids the prompt is made of.
  struct IDs: Equatable {
    /// `<|im_start|>assistant\n`.
    var role: [Int]
    /// The reference transcript's, then the new text's.
    var text: [Int]
  }

  /// [1, positions, 1024]: the talker's prefill.
  let inputs: MLXArray
  /// [1, 1, 1024]: the text side of every generated position, a pad.
  let textPad: MLXArray

  /// The ChatML strings Python tokenizes, cut as it cuts them: the transcript between the role
  /// and `<|im_end|>\n`, the text between the role and `<|im_end|>\n<|im_start|>assistant\n`.
  static func ids(text: String, referenceText: String, tokenizer: QwenTokenizer) -> IDs {
    let reference = tokenizer.encode("<|im_start|>assistant\n\(referenceText)<|im_end|>\n")
    let target = tokenizer.encode(
      "<|im_start|>assistant\n\(text)<|im_end|>\n<|im_start|>assistant\n")
    return IDs(
      role: Array(target.prefix(3)),
      text: Array(reference.dropFirst(3).dropLast(2)) + Array(target.dropFirst(3).dropLast(5)))
  }

  init(
    talker: Qwen3TTSTalkerForConditionalGeneration, config: Qwen3TTSModelConfig, ids: IDs,
    reference: ReferenceAudio, languageID: Int?
  ) {
    let talkerConfig = config.talkerConfig
    let codec = talker.getInputEmbeddings()
    func text(_ ids: [Int]) -> MLXArray {
      talker.textProjection(talker.getTextEmbeddings()(MLXArray(ids.map(Int32.init))[.newAxis]))
    }
    func codecTokens(_ ids: [Int]) -> MLXArray {
      codec(MLXArray(ids.map(Int32.init))[.newAxis])
    }
    let special = text([config.ttsBosTokenId, config.ttsEosTokenId, config.ttsPadTokenId])
    let (bos, eos, pad) = (
      special[0..., 0..<1, 0...], special[0..., 1..<2, 0...], special[0..., 2..<3, 0...]
    )

    // The transcripts, then end-of-text, each over a codec pad.
    let words = concatenated([text(ids.text), eos], axis: 1)
    let codecPad = codecTokens([talkerConfig.codecPadId])
    let wordsOverPad = words + broadcast(codecPad, to: words.shape)
    // The reference's codes, all groups summed, after a codec bos, each over a text pad.
    var referenceCodes = codec(reference.codes[0..., 0, 0...])
    for group in 1..<min(talkerConfig.numCodeGroups, reference.codes.dim(1)) {
      referenceCodes =
        referenceCodes
        + talker.codePredictor.codecEmbedding[group - 1](reference.codes[0..., group, 0...])
    }
    let voice = concatenated([codecTokens([talkerConfig.codecBosId]), referenceCodes], axis: 1)
    let voiceOverPad = voice + broadcast(pad, to: voice.shape)

    // The codec prefix: think (with the language) or no-think, then the x-vector in the
    // codec embedding's dtype (bfloat16), as Python casts it, then pad and bos.
    let prefill =
      languageID.map {
        [talkerConfig.codecThinkId, talkerConfig.codecThinkBosId, $0, talkerConfig.codecThinkEosId]
      }
      ?? [talkerConfig.codecNothinkId, talkerConfig.codecThinkBosId, talkerConfig.codecThinkEosId]
    let head = codecTokens(prefill)
    let prefix = concatenated(
      [
        head, reference.speakerEmbedding.asType(head.dtype).reshaped(1, 1, -1),
        codecTokens([talkerConfig.codecPadId, talkerConfig.codecBosId]),
      ], axis: 1)
    let textSide = concatenated(
      [broadcast(pad, to: [1, prefix.dim(1) - 2, pad.dim(-1)]), bos], axis: 1)
    let prefixed = textSide + prefix[0..., ..<(prefix.dim(1) - 1), 0...]

    inputs = concatenated([text(ids.role), prefixed, wordsOverPad, voiceOverPad], axis: 1)
    textPad = pad
  }

  /// The token ids of `text` alone, for a CustomVoice prompt: the role, then the text, cut
  /// from the ChatML string as Python cuts it.
  static func ids(text: String, tokenizer: QwenTokenizer) -> IDs {
    let target = tokenizer.encode(
      "<|im_start|>assistant\n\(text)<|im_end|>\n<|im_start|>assistant\n")
    return IDs(role: Array(target.prefix(3)), text: Array(target.dropFirst(3).dropLast(5)))
  }

  /// CustomVoice's prompt, as Python's `_prepare_generation_inputs` builds it without an
  /// instruction: the role tokens; the codec prefix (language, the voice's token, pad, bos)
  /// under text-side pads and a bos; the text and end-of-text, each position over a codec pad;
  /// then a text pad over the codec bos. The whole text is in the prompt, so every generated
  /// position's text side is a pad.
  init(
    talker: Qwen3TTSTalkerForConditionalGeneration, config: Qwen3TTSModelConfig, ids: IDs,
    speakerID: Int, languageID: Int?
  ) {
    let talkerConfig = config.talkerConfig
    let codec = talker.getInputEmbeddings()
    func text(_ ids: [Int]) -> MLXArray {
      talker.textProjection(talker.getTextEmbeddings()(MLXArray(ids.map(Int32.init))[.newAxis]))
    }
    func codecTokens(_ ids: [Int]) -> MLXArray {
      codec(MLXArray(ids.map(Int32.init))[.newAxis])
    }
    let special = text([config.ttsBosTokenId, config.ttsEosTokenId, config.ttsPadTokenId])
    let (bos, eos, pad) = (
      special[0..., 0..<1, 0...], special[0..., 1..<2, 0...], special[0..., 2..<3, 0...]
    )

    let think =
      languageID.map {
        [talkerConfig.codecThinkId, talkerConfig.codecThinkBosId, $0, talkerConfig.codecThinkEosId]
      }
      ?? [talkerConfig.codecNothinkId, talkerConfig.codecThinkBosId, talkerConfig.codecThinkEosId]
    let prefix = codecTokens(
      think + [speakerID, talkerConfig.codecPadId, talkerConfig.codecBosId])
    let textSide = concatenated(
      [broadcast(pad, to: [1, prefix.dim(1) - 2, pad.dim(-1)]), bos], axis: 1)
    let prefixed = textSide + prefix[0..., ..<(prefix.dim(1) - 1), 0...]

    let words = concatenated([text(ids.text), eos], axis: 1)
    let codecPad = codecTokens([talkerConfig.codecPadId])
    let wordsOverPad = words + broadcast(codecPad, to: words.shape)
    let last = pad + codecTokens([talkerConfig.codecBosId])

    inputs = concatenated([text(ids.role), prefixed, wordsOverPad, last], axis: 1)
    textPad = pad
  }
}
