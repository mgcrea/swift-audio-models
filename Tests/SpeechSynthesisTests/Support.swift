import Foundation
import MLX
import MLXNN
import MLXSupport

@testable import SpeechSynthesis

/// A scratch folder per test, removed when the test's value goes away. `@unchecked Sendable`:
/// it only ever holds an immutable `URL`.
final class TempDir: @unchecked Sendable {
  let url: URL
  init() {
    url = FileManager.default.temporaryDirectory
      .appending(path: "SpeechSynthesisTests-\(UUID().uuidString)", directoryHint: .isDirectory)
    try! FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
  }
  deinit { try? FileManager.default.removeItem(at: url) }
}

/// The fixtures Scripts/make_speech_synthesis_fixture.py writes.
enum Fixtures {
  static let root = Bundle.module.url(forResource: "Fixtures", withExtension: nil)!
  /// The checkpoint's small files, byte for byte: a model folder without its weights.
  static let checkpoint = root.appending(path: "checkpoint", directoryHint: .isDirectory)
  /// The 1.7B Base checkpoint's config.json, the one small file of it that is not the 0.6B's.
  static let checkpoint17B = root.appending(path: "checkpoint-1.7b", directoryHint: .isDirectory)
  /// The 0.6B CustomVoice checkpoint's config.json, the one small file of it that is not the
  /// Base 0.6B's.
  static let checkpointCustomVoice = root.appending(
    path: "checkpoint-customvoice", directoryHint: .isDirectory)
  /// What Python mlx-audio 0.5.9 computed, offline.
  static let python = root.appending(path: "python", directoryHint: .isDirectory)
  /// The live suite's, in Git LFS.
  static let live = root.appending(path: "live", directoryHint: .isDirectory)

  /// A raw little-endian float32 array.
  static func floats(_ url: URL) throws -> [Float] {
    try Data(contentsOf: url).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
  }

  static func json<T: Decodable>(_ type: T.Type, _ url: URL) throws -> T {
    try JSONDecoder().decode(type, from: Data(contentsOf: url))
  }

  /// One tensor of the checkpoint's weight files, as their safetensors headers describe it.
  struct Tensor: Decodable {
    let dtype: String
    let shape: [Int]
  }

  /// tensors.json: file name to tensor name to its dtype and shape.
  static func tensors() throws -> [String: [String: Tensor]] {
    try json([String: [String: Tensor]].self, root.appending(path: "tensors.json"))
  }
}

/// Every suite that runs MLX starts with this. `swift test` runs the tests from an `.xctest`
/// bundle, where MLX does not look for its Metal library; registering the build folder as a
/// bundle lets it find `mlx-swift_Cmlx.bundle` (as StemSeparationTests do). And TF32 goes off
/// before this target's first MLX operation: all the package's tests share one process, and
/// MLX reads the switch once, so a product here run with it on would leave Demucs' precision
/// check failing in StemSeparationTests.
enum MLXTestSupport {
  static let metalLibrary: Void = {
    MLXPrecision.configure()
    _ = Bundle(url: Bundle.module.bundleURL.deletingLastPathComponent())
  }()
}

/// Signal-to-noise ratio of `estimate` against `reference`, in dB.
func snr(_ reference: [Float], _ estimate: [Float]) -> Double {
  var signal = 0.0
  var noise = 0.0
  for (r, e) in zip(reference, estimate) {
    signal += Double(r * r)
    noise += Double((r - e) * (r - e))
  }
  return 10 * log10(signal / max(noise, 1e-30))
}

/// A tiny randomly initialised talker, cast to bfloat16 as the checkpoints' is, for the
/// prompts' layouts.
enum TinyTalker {
  static func make() -> (Qwen3TTSTalkerForConditionalGeneration, Qwen3TTSModelConfig) {
    var predictor = Qwen3TTSTalkerCodePredictorConfig()
    predictor.hiddenSize = 16
    predictor.intermediateSize = 32
    predictor.numHiddenLayers = 1
    predictor.numAttentionHeads = 2
    predictor.numKeyValueHeads = 1
    predictor.headDim = 8
    predictor.numCodeGroups = 4
    var talker = Qwen3TTSTalkerConfig()
    talker.codePredictorConfig = predictor
    talker.hiddenSize = 16
    talker.intermediateSize = 32
    talker.numHiddenLayers = 1
    talker.numAttentionHeads = 2
    talker.numKeyValueHeads = 1
    talker.headDim = 8
    talker.textHiddenSize = 8
    talker.numCodeGroups = 4
    talker.mropeSection = [2, 1, 1]
    var config = Qwen3TTSModelConfig()
    config.talkerConfig = talker
    let model = Qwen3TTSTalkerForConditionalGeneration(config: talker)
    model.update(parameters: model.parameters().mapValues { $0.asType(.bfloat16) })
    return (model, config)
  }
}
