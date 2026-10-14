import Accelerate
import Foundation
import MLX

/// MLX's process-wide precision, shared by every product here that runs MLX: whichever runs
/// first sets it for the others.
///
/// On GPUs with neural accelerators (M5 and later), MLX runs float32 matrix products and
/// attention as TF32 unless MLX_ENABLE_TF32 is 0. That is about 1e-3 relative error, and it
/// costs Demucs most of its accuracy: 23 dB against PyTorch instead of 86 dB (see
/// pupitre/docs/spikes/2026-09-27-htdemucs-mlx). MLX reads the variable once, at the process's
/// first matrix product, so it must be set before any MLX work. Qwen3-TTS's speech tokenizer
/// runs in float32 too, and was checked against Python with TF32 off.
package enum MLXPrecision {
  private static let disableTF32: Void = { setenv("MLX_ENABLE_TF32", "0", 1) }()

  /// Turns TF32 off for the process. Safe to call any number of times.
  package static func configure() {
    _ = disableTF32
  }

  /// Largest relative error a float32 product may show here. It is about 1e-6 at full
  /// precision and about 1e-3 as TF32.
  package static let tolerance = 1e-5

  /// A 256×256 float32 product on the default device, against the same product in double
  /// precision: the largest difference, relative to the largest element.
  package static func matmulError() -> Double {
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
