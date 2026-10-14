import AudioModels
import Foundation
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
