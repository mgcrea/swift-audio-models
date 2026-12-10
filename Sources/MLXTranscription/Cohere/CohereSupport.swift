import Foundation
import MLX
import MLXFFT
import MLXFast
import MLXSupport

// What the vendored Cohere Transcribe 2 files took from mlx-audio-swift's MLXAudioCore and
// mlx-swift-lm, reduced to what they use: the errors, the attention step over a growing
// cache, and the centred STFT with zero padding. Source: mlx-audio-swift at ea001a1
// (`STTError`, `LM/Cache/AttentionUtils.swift`, `DSP.swift`), MIT, see NOTICE.txt.

/// Why a Cohere checkpoint or input was refused.
enum CohereError: Error, LocalizedError, Equatable {
  case invalidInput(String)
  case modelNotInitialized(String)

  var errorDescription: String? {
    switch self {
    case .invalidInput(let reason), .modelNotInitialized(let reason): reason
    }
  }
}

/// Appends this step's keys and values to `cache` and attends over every position so far.
/// Without a cache, plain attention.
func attentionWithCacheUpdate(
  queries: MLXArray, keys: MLXArray, values: MLXArray, cache: KVCache?, scale: Float,
  mask: MLXFast.ScaledDotProductAttentionMaskMode = .none
) -> MLXArray {
  guard let cache else {
    return MLXFast.scaledDotProductAttention(
      queries: queries, keys: keys, values: values, scale: scale, mask: mask)
  }
  let (cachedKeys, cachedValues) = cache.update(keys: keys, values: values)
  return MLXFast.scaledDotProductAttention(
    queries: queries, keys: cachedKeys, values: cachedValues, scale: scale, mask: mask)
}

/// Short-time Fourier transform of a mono signal, centred with `nFft / 2` zeros on each side:
/// `[frames, nFft / 2 + 1]` complex bins.
func stft(audio: MLXArray, window: MLXArray, nFft: Int, hopLength: Int) -> MLXArray {
  let padding = MLXArray.zeros([nFft / 2])
  let padded = MLX.concatenated([padding, audio, padding])
  let frames = 1 + (padded.dim(0) - nFft) / hopLength
  let stacked = asStrided(padded, [frames, nFft], strides: [hopLength, 1], offset: 0)
  return MLXFFT.rfft(stacked * window, axis: 1)
}
