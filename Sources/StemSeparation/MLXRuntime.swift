import Accelerate
import AudioModels
import Foundation
import MLX

/// Process-wide MLX set-up that the MLX separators depend on.
public enum MLXRuntime {
  /// On GPUs with neural accelerators (M5 and later), MLX runs float32 matrix products and
  /// attention as TF32 unless MLX_ENABLE_TF32 is 0. That is about 1e-3 relative error, and it
  /// costs Demucs most of its accuracy: 23 dB against PyTorch instead of 86 dB (see
  /// pupitre/docs/spikes/2026-09-27-htdemucs-mlx). MLX reads the variable once, at the process's
  /// first matrix product, so it must be set before any MLX work. The app calls `configure()`
  /// at launch, while no other thread can be reading the environment; every MLX entry point
  /// in this package calls `prepare()` too, which also checks the result.
  private static let disableTF32: Void = { setenv("MLX_ENABLE_TF32", "0", 1) }()

  /// Sets MLX's process-wide options. Call it once, early in the app's launch.
  public static func configure() {
    _ = disableTF32
  }

  /// Largest relative error a float32 product may show here. It is about 1e-6 at full
  /// precision and about 1e-3 as TF32.
  static let tolerance = 1e-5

  /// Sets MLX up, then checks that the GPU computes float32 at full precision. Throws when it
  /// does not: something ran MLX before `prepare()`, or an MLX update renamed the switch.
  static func prepare() throws {
    configure()
    let error = matmulError()
    guard error < tolerance else { throw SeparationError.imprecise(error) }
  }

  /// A 256×256 float32 product on the default device, against the same product in double
  /// precision: the largest difference, relative to the largest element.
  static func matmulError() -> Double {
    let n = 256
    // A fixed pattern, not a random generator: the same matrices on every run.
    let a = (0..<(n * n)).map { Float(sin(Double($0) * 12.9898) / 2) }
    let b = (0..<(n * n)).map { Float(cos(Double($0) * 78.233) / 2) }
    let product = matmul(MLXArray(a, [n, n]), MLXArray(b, [n, n])).asArray(Float.self)
    var exact = [Double](repeating: 0, count: n * n)
    vDSP_mmulD(
      a.map(Double.init), 1, b.map(Double.init), 1, &exact, 1, vDSP_Length(n), vDSP_Length(n),
      vDSP_Length(n))
    let peak = exact.map(abs).max() ?? 1
    let worst = zip(product, exact).map { abs(Double($0) - $1) }.max() ?? 0
    return worst / peak
  }
}
