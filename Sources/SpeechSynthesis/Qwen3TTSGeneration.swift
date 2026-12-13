import Foundation
@preconcurrency import MLX
import MLXNN
import MLXSupport

/// The generation loop, as Python mlx-audio 0.5.9's `_generate_icl` runs it (and 0.6.10's
/// `_generate_with_instruct`, the same loop with every position's text side a pad): the talker
/// picks each step's first code group, the code predictor the 15 others, and the next step's
/// input is all 16 groups' embeddings summed over a text pad.
extension Qwen3TTSModel {
  /// Sees each token as it is chosen, from the logits it was chosen from (the talker's are
  /// group 0), and returns the token generation goes on with. Only a test sets one: to replay
  /// Python's picks and compare Swift's logits with Python's at every step.
  typealias Replay = (_ step: Int, _ group: Int, _ logits: MLXArray, _ picked: MLXArray) -> MLXArray

  /// The codes for `text` spoken in the reference's voice, [1, steps, 16]; nil when the very
  /// first token ends the speech.
  func generateCodes(
    _ text: String, referenceText: String, reference: ReferenceAudio, language: SpeechLanguage,
    parameters: SamplingParameters, random: MLXRandom.RandomState,
    gpuAvailable: (@Sendable () -> Bool)? = nil, replay: Replay? = nil
  ) throws -> MLXArray? {
    let prompt = Qwen3TTSPrompt(
      talker: talker, config: config,
      ids: Qwen3TTSPrompt.ids(text: text, referenceText: referenceText, tokenizer: tokenizer),
      reference: reference, languageID: try languageID(language))
    return try generateCodes(
      from: prompt, parameters: parameters, random: random, gpuAvailable: gpuAvailable,
      replay: replay)
  }

  /// The codes for `text` spoken in CustomVoice's `voice`, [1, steps, 16]; nil when the very
  /// first token ends the speech.
  func generateCodes(
    _ text: String, voice: String, language: SpeechLanguage, parameters: SamplingParameters,
    random: MLXRandom.RandomState, gpuAvailable: (@Sendable () -> Bool)? = nil,
    replay: Replay? = nil
  ) throws -> MLXArray? {
    let (speakerID, languageID) = try presetVoice(voice, language: language)
    let prompt = Qwen3TTSPrompt(
      talker: talker, config: config, ids: Qwen3TTSPrompt.ids(text: text, tokenizer: tokenizer),
      speakerID: speakerID, languageID: languageID)
    return try generateCodes(
      from: prompt, parameters: parameters, random: random, gpuAvailable: gpuAvailable,
      replay: replay)
  }

  /// The loop both prompts share. `gpuAvailable` is checked before every step (`GPUGate`).
  func generateCodes(
    from prompt: Qwen3TTSPrompt, parameters: SamplingParameters, random: MLXRandom.RandomState,
    gpuAvailable: (@Sendable () -> Bool)?, replay: Replay?
  ) throws -> MLXArray? {
    let talkerConfig = config.talkerConfig
    let cache = talker.makeCache()
    let codeCache = talker.codePredictor.makeCache()
    let eos = talkerConfig.codecEosTokenId
    let suppressed = (talkerConfig.vocabSize - 1024..<talkerConfig.vocabSize).filter { $0 != eos }
    var history: [Int] = []
    var generated: [MLXArray] = []
    var input = prompt.inputs
    defer { Memory.clearCache() }
    for step in 0..<parameters.maxTokens {
      try GPUGate.wait(until: gpuAvailable)
      let (logits, hidden) = talker(input, cache: cache)
      var first = TokenSampler.sample(
        logits, parameters: parameters, history: history, suppressed: suppressed, random: random)
      if let replay { first = replay(step, 0, logits, first) }
      // The 15 other groups, from the code predictor, restarted for each step.
      for layer in codeCache { layer.reset() }
      var codes = [first]
      for group in 0..<(talkerConfig.numCodeGroups - 1) {
        let groupInput =
          group == 0
          ? concatenated(
            [hidden[0..., (-1)..., 0...], talker.getInputEmbeddings()(first)], axis: 1)
          : talker.codePredictor.codecEmbedding[group - 1](codes[group])
        let (groupLogits, _, _) = talker.codePredictor(
          groupInput, cache: codeCache, generationStep: group)
        var code = TokenSampler.sample(groupLogits, parameters: parameters, random: random)
        if let replay { code = replay(step, group + 1, groupLogits, code) }
        codes.append(code)
      }
      var next = talker.getInputEmbeddings()(first)
      for (group, code) in codes.dropFirst().enumerated() {
        next = next + talker.codePredictor.codecEmbedding[group](code)
      }
      input = prompt.textPad + next
      eval(input, first)
      let token = Int(first.item(Int32.self))
      if token == eos { break }
      history.append(token)
      generated.append(concatenated(codes, axis: 1))
      if step > 0, step % 50 == 0 { Memory.clearCache() }
    }
    try Task.checkCancellation()
    return generated.isEmpty ? nil : stacked(generated, axis: 1)
  }
}
