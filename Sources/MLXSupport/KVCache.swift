@preconcurrency import MLX

/// One attention layer's keys and values, kept between calls so a new token attends to every
/// one before it. Stands in for mlx-swift-lm's `KVCacheSimple`, the only cache the vendored
/// networks (Qwen3-TTS, Cohere Transcribe 2) made, with the three members they used: `offset`,
/// `update`, and a reset (Qwen3-TTS called `trim(offset)`). The buffer grows 256 positions at a time, as `KVCacheSimple`'s does, so
/// the 28-layer talker does not copy its whole history at every token.
package final class KVCache {
  package init() {}

  private static let step = 256
  private var keys: MLXArray?
  private var values: MLXArray?
  /// Positions filled so far: the position the next token takes.
  package private(set) var offset = 0

  /// Appends `newKeys` and `newValues`, each [batch, heads, time, headDim], and returns every
  /// position so far.
  package func update(keys newKeys: MLXArray, values newValues: MLXArray) -> (MLXArray, MLXArray) {
    let previous = offset
    let count = newKeys.dim(2)
    if keys == nil || previous + count > keys!.dim(2) {
      let grown = (count + Self.step - 1) / Self.step * Self.step
      let (batch, heads) = (newKeys.dim(0), newKeys.dim(1))
      let moreKeys = MLXArray.zeros(
        [batch, heads, grown, newKeys.dim(3)], dtype: newKeys.dtype)
      let moreValues = MLXArray.zeros(
        [batch, heads, grown, newValues.dim(3)], dtype: newValues.dtype)
      if let keys, let values {
        // A reset left stale positions past `previous`: they go before growing.
        let kept = (keys[.ellipsis, ..<previous, 0...], values[.ellipsis, ..<previous, 0...])
        self.keys = concatenated([kept.0, moreKeys], axis: 2)
        self.values = concatenated([kept.1, moreValues], axis: 2)
      } else {
        keys = moreKeys
        values = moreValues
      }
    }
    offset += count
    keys![.ellipsis, previous..<offset, 0...] = newKeys
    values![.ellipsis, previous..<offset, 0...] = newValues
    return (keys![.ellipsis, ..<offset, 0...], values![.ellipsis, ..<offset, 0...])
  }

  /// Forgets every position and keeps the buffer, for the next code group or utterance.
  package func reset() {
    offset = 0
  }
}
