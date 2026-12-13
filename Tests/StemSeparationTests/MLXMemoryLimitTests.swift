import Testing

@testable import StemSeparation

/// The limits reach MLX: an app's budget that silently stopped applying would leave MLX on
/// defaults that can stall the whole Mac.
@Suite("MLX memory limits")
struct MLXMemoryLimitTests {
  @Test func limitsReachMLX() {
    let before = MLXRuntime.memoryLimits
    defer { MLXRuntime.limitMemory(cache: before.cache, ceiling: before.ceiling) }
    MLXRuntime.limitMemory(cache: 256 << 20, ceiling: 8 << 30)
    #expect(MLXRuntime.memoryLimits.cache == 256 << 20)
    #expect(MLXRuntime.memoryLimits.ceiling == 8 << 30)
  }
}
