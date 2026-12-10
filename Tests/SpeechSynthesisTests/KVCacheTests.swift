import MLX
import MLXSupport
import Testing

@testable import SpeechSynthesis

@Suite("KV cache", .serialized)
struct KVCacheTests {
  init() { MLXTestSupport.metalLibrary }

  private func positions(_ range: Range<Int>, dims: Int = 4) -> MLXArray {
    // [1, 2 heads, positions, dims]; each value names its position, so order shows.
    let values = (0..<2).flatMap { head in
      range.flatMap { position in (0..<dims).map { Float(position * 100 + head * 10 + $0) } }
    }
    return MLXArray(values, [1, 2, range.count, dims])
  }

  @Test func updatesReturnEveryPositionInOrder() {
    let cache = KVCache()
    _ = cache.update(keys: positions(0..<3), values: positions(0..<3))
    let (keys, values) = cache.update(keys: positions(3..<4), values: positions(3..<4))
    #expect(cache.offset == 4)
    #expect(keys.shape == [1, 2, 4, 4])
    #expect(keys.asArray(Float.self) == positions(0..<4).asArray(Float.self))
    #expect(values.asArray(Float.self) == positions(0..<4).asArray(Float.self))
  }

  /// The buffer grows 256 positions at a time; crossing a boundary keeps what came before.
  @Test func growingPastTheBufferKeepsEveryPosition() {
    let cache = KVCache()
    _ = cache.update(keys: positions(0..<250), values: positions(0..<250))
    var last = (MLXArray(0), MLXArray(0))
    for position in 250..<300 {
      last = cache.update(
        keys: positions(position..<(position + 1)), values: positions(position..<(position + 1)))
    }
    #expect(cache.offset == 300)
    #expect(last.0.asArray(Float.self) == positions(0..<300).asArray(Float.self))
  }

  /// A reset forgets the positions: the next update starts at 0 and returns only its own.
  @Test func aResetStartsOver() {
    let cache = KVCache()
    _ = cache.update(keys: positions(0..<5), values: positions(0..<5))
    cache.reset()
    #expect(cache.offset == 0)
    let (keys, _) = cache.update(keys: positions(7..<9), values: positions(7..<9))
    #expect(cache.offset == 2)
    #expect(keys.asArray(Float.self) == positions(7..<9).asArray(Float.self))
  }
}
