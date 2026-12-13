import Foundation
@preconcurrency import MLX

/// How the talker and the code predictor pick each token, as Python mlx-audio's cloning path
/// (`_generate_icl` and `_sample_token`) does with the checkpoint's `generation_config.json`.
///
/// mlx-audio-swift sampled with top-k off, a repetition penalty of 1.05 over every token so
/// far, and the end-of-speech token kept past top-k; Python keeps the 50 likeliest, penalises
/// the last 64 first-group tokens by at least 1.5 when cloning, and filters end-of-speech like
/// any other token.
struct SamplingParameters: Equatable, Sendable {
  var temperature: Float
  var topK: Int
  var topP: Float
  var repetitionPenalty: Float
  /// First-group tokens the penalty looks back over.
  var repetitionContext = 64
  var maxTokens: Int

  /// The checkpoint's settings as Python's cloning path uses them: its repetition penalty
  /// raised to 1.5, which Python does for cloning against code degeneration on long
  /// references.
  init(cloning generation: Qwen3TTSGenerationConfig) {
    temperature = generation.temperature
    topK = generation.topK
    topP = generation.topP
    repetitionPenalty = max(generation.repetitionPenalty, 1.5)
    maxTokens = generation.maxNewTokens
  }

  /// The checkpoint's settings as they are, as Python's CustomVoice path uses them.
  init(checkpoint generation: Qwen3TTSGenerationConfig) {
    temperature = generation.temperature
    topK = generation.topK
    topP = generation.topP
    repetitionPenalty = generation.repetitionPenalty
    maxTokens = generation.maxNewTokens
  }

  init(temperature: Float, topK: Int, topP: Float, repetitionPenalty: Float, maxTokens: Int) {
    self.temperature = temperature
    self.topK = topK
    self.topP = topP
    self.repetitionPenalty = repetitionPenalty
    self.maxTokens = maxTokens
  }
}

enum TokenSampler {
  /// One token per row of `logits` ([batch, time, vocab], the last position read), [batch, 1].
  /// `history` is penalised, `suppressed` never chosen. Temperature 0 is greedy.
  static func sample(
    _ logits: MLXArray, parameters: SamplingParameters, history: [Int] = [],
    suppressed: [Int] = [], random: MLXRandom.RandomState
  ) -> MLXArray {
    // In the logits' own dtype (bfloat16 from the talker), as Python computes it: a penalty
    // rounded otherwise can flip a near tie.
    var scores = logits[0..., -1, 0...]
    let vocabulary = scores.dim(-1)
    if !suppressed.isEmpty {
      let indices = MLXArray(suppressed.map(Int32.init)).reshaped(1, -1)
      scores = putAlong(scores, indices, values: negativeInfinity(like: indices, scores), axis: -1)
    }
    if parameters.repetitionPenalty != 1, !history.isEmpty {
      let recent = Set(history.suffix(parameters.repetitionContext)).filter { $0 < vocabulary }
      if !recent.isEmpty {
        let indices = MLXArray(recent.sorted().map(Int32.init)).reshaped(1, -1)
        let selected = takeAlong(scores, indices, axis: -1)
        let penalised = which(
          selected .< 0, selected * parameters.repetitionPenalty,
          selected / parameters.repetitionPenalty)
        scores = putAlong(scores, indices, values: penalised, axis: -1)
      }
    }
    if parameters.temperature <= 0 {
      return argMax(scores, axis: -1, keepDims: true)
    }
    scores = scores / parameters.temperature
    if parameters.topK > 0, parameters.topK < vocabulary {
      let dropped = argPartition(-scores, kth: parameters.topK - 1, axis: -1)[
        0..., parameters.topK...]
      scores = putAlong(scores, dropped, values: negativeInfinity(like: dropped, scores), axis: -1)
    }
    if parameters.topP > 0, parameters.topP < 1 {
      scores = nucleus(scores, topP: parameters.topP)
    }
    return categorical(scores, key: random).reshaped(-1, 1)
  }

  /// −∞ in `scores`' dtype, shaped as `indices`.
  private static func negativeInfinity(like indices: MLXArray, _ scores: MLXArray) -> MLXArray {
    MLXArray.full(indices.shape, values: MLXArray(-Float.infinity), dtype: scores.dtype)
  }

  /// Keeps the smallest set of tokens whose probabilities add up to `topP`, as mlx-lm's
  /// `apply_top_p`. Unused with this checkpoint, whose top-p is 1.
  static func nucleus(_ scores: MLXArray, topP: Float) -> MLXArray {
    let probabilities = softmax(scores, axis: -1)
    let order = argSort(probabilities, axis: -1)
    let sorted = takeAlong(probabilities, order, axis: -1)
    let cumulative = cumsum(sorted, axis: -1)
    let keptSorted = which(
      cumulative .> (1 - topP), takeAlong(scores, order, axis: -1),
      negativeInfinity(like: order, scores))
    let inverse = putAlong(
      MLXArray.zeros(order.shape, type: Int32.self), order,
      values: MLXArray(0..<Int32(order.dim(-1))).reshaped(1, -1), axis: -1)
    return takeAlong(keptSorted, inverse, axis: -1)
  }
}
