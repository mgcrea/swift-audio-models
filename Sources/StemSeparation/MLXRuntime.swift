import AudioModels
import Foundation
import MLX
import MLXSupport

/// Process-wide MLX set-up that the MLX separators depend on. The switch itself is
/// `MLXPrecision`, shared with SpeechSynthesis, so either product's first run sets it.
public enum MLXRuntime {
  /// Sets MLX's process-wide options (TF32 off: see `MLXPrecision`). Call it once, early in
  /// the app's launch, while no other thread can be reading the environment; every MLX entry
  /// point in this package calls `prepare()` too, which also checks the result.
  public static func configure() {
    MLXPrecision.configure()
  }

  /// Caps MLX's buffer cache and its allocation ceiling, in bytes, process-wide. Call it once
  /// at launch, before any model loads, with the numbers from `SupportKitMemory`'s
  /// `MemoryBudget.forThisMachine`, which this package does not depend on.
  ///
  /// MLX's defaults are a cache as large as the GPU's whole working set and a ceiling above
  /// physical memory, so a leak stalls the whole Mac instead of failing inside the app. Past
  /// the ceiling MLX blocks on allocation instead. An engine may lower the cache further while
  /// it runs (`CohereEngine.prepare`); none raises it.
  public static func limitMemory(cache: Int, ceiling: Int) {
    guard isSupported else { return }
    Memory.cacheLimit = cache
    Memory.memoryLimit = ceiling
  }

  /// Returns MLX's cached buffers to the system, as under memory pressure. A loaded model is
  /// left alone: only buffers nothing uses are freed.
  public static func clearCache() {
    guard isSupported else { return }
    Memory.clearCache()
  }

  /// The limits in force, for tests and diagnostics.
  public static var memoryLimits: (cache: Int, ceiling: Int) {
    guard isSupported else { return (0, 0) }
    return (Memory.cacheLimit, Memory.memoryLimit)
  }

  /// The iOS Simulator has no Metal device MLX can open: its first call aborts the process.
  static var isSupported: Bool {
    #if targetEnvironment(simulator)
      false
    #else
      true
    #endif
  }

  /// Largest relative error a float32 product may show here.
  static let tolerance = MLXPrecision.tolerance

  /// Sets MLX up, then checks that the GPU computes float32 at full precision. Throws when it
  /// does not: something ran MLX before `prepare()`, or an MLX update renamed the switch.
  static func prepare() throws {
    configure()
    let error = matmulError()
    guard error < tolerance else { throw SeparationError.imprecise(error) }
  }

  /// A float32 product's relative error against double precision (`MLXPrecision`).
  static func matmulError() -> Double {
    MLXPrecision.matmulError()
  }
}
