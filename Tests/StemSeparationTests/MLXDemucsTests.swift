import AudioModels
import Foundation
import MLX
import Testing

@testable import StemSeparation

/// The MLX network and separator against PyTorch, offline, on a tiny randomly initialised
/// HTDemucs of htdemucs_6s's architecture (Fixtures/mlx, from Scripts/make_mlx_fixture.py).
/// The real model is checked the same way by the live suite.
// .serialized: MLX evaluates on one GPU stream per process; the tests don't share it.
@Suite("MLX Demucs", .serialized)
struct MLXDemucsTests {
  private static let fixtures = Bundle.module.url(
    forResource: "mlx", withExtension: nil, subdirectory: "Fixtures")!
  private var modelFolder: URL {
    Self.fixtures.appending(path: "model", directoryHint: .isDirectory)
  }

  private func reference() throws -> [String: MLXArray] {
    try loadArrays(url: Self.fixtures.appending(path: "reference.safetensors"))
  }

  private func entry(outputs: [String] = ["a", "b"]) -> ModelEntry {
    ModelEntry(
      id: "tiny", step: .separate, displayName: "Tiny", summary: "",
      source: .huggingFace(
        HuggingFaceSource(
          repo: "test/tiny", revision: String(repeating: "a", count: 40),
          packagePath: "tiny", files: [], format: .mlx)),
      license: .mit, outputs: outputs)
  }

  private func snr(_ reference: [Float], _ estimate: [Float]) -> Double {
    var signal = 0.0
    var noise = 0.0
    for (r, e) in zip(reference, estimate) {
      signal += Double(r * r)
      noise += Double((r - e) * (r - e))
    }
    return 10 * log10(signal / max(noise, 1e-30))
  }

  init() { MLXTestSupport.metalLibrary }

  @Test func theGPUComputesFloat32AtFullPrecision() throws {
    try MLXRuntime.prepare()
    #expect(MLXRuntime.matmulError() < MLXRuntime.tolerance)
  }

  @Test func theNetworkMatchesPyTorchOnOneSegment() throws {
    try MLXRuntime.prepare()
    let (weights, metadata) = try loadArraysAndMetadata(
      url: modelFolder.appending(path: "weights.safetensors"))
    let segment = try #require(metadata["segment"].flatMap(Int.init))
    let network = try HTDemucsNetwork(weights: weights, segment: segment)
    #expect(network.sources == 2)
    let reference = try reference()
    let output = network(try #require(reference["chunk"]))
    let expected = try #require(reference["chunk_out"])
    #expect(output.shape == expected.shape)
    for source in 0..<2 {
      let db = snr(expected[source].asArray(Float.self), output[source].asArray(Float.self))
      print("source \(source): \(db) dB against PyTorch")
      #expect(db > 90, "source \(source): \(db) dB against PyTorch")
    }
  }

  @Test func theSeparatorMatchesPyTorchOverAClip() async throws {
    let separator = try await MLXDemucsSeparator(weights: modelFolder, entry: entry())
    let reference = try reference()
    let clip = try #require(reference["clip"])
    let audio = StereoAudio(left: clip[0].asArray(Float.self), right: clip[1].asArray(Float.self))
    let stems = try await separator.separate(audio) { _, _ in }
    #expect(stems.names == ["a", "b"])
    let expected = try #require(reference["clip_out"])
    for (index, stem) in stems.audio.enumerated() {
      #expect(stem.count == audio.count)
      let db = snr(expected[index].asArray(Float.self), stem.left + stem.right)
      print("stem \(index): \(db) dB against PyTorch")
      #expect(db > 90, "stem \(index): \(db) dB against PyTorch")
    }
  }

  @Test func twoRunsAreBitIdentical() async throws {
    let separator = try await MLXDemucsSeparator(weights: modelFolder, entry: entry())
    let clip = try #require(try reference()["clip"])
    let audio = StereoAudio(left: clip[0].asArray(Float.self), right: clip[1].asArray(Float.self))
    let first = try await separator.separate(audio) { _, _ in }
    let second = try await separator.separate(audio) { _, _ in }
    #expect(first.audio == second.audio)
  }

  @Test func stemsTheRegistryDoesNotListAreRefused() async {
    await #expect(throws: SeparationError.self) {
      _ = try await MLXDemucsSeparator(weights: modelFolder, entry: entry(outputs: ["x", "y"]))
    }
  }

  /// A tensor this port does not read (here an encoder norm, as `norm_starts < depth` would
  /// make) means a feature it would silently skip; a missing one would crash mid-song.
  @Test func weightsThatAreNotExactlyThePortsAreRefused() throws {
    try MLXRuntime.prepare()
    let weights = try loadArrays(url: modelFolder.appending(path: "weights.safetensors"))
    var extra = weights
    extra["encoder.0.norm1.weight"] = MLXArray.ones([8])
    #expect(throws: SeparationError.self) {
      _ = try HTDemucsNetwork(weights: extra, segment: 22_050)
    }
    var missing = weights
    missing["crosstransformer.layers.1.norm3.bias"] = nil
    #expect(throws: SeparationError.self) {
      _ = try HTDemucsNetwork(weights: missing, segment: 22_050)
    }
  }

  @Test func aModelForAnotherSampleRateIsRefused() async throws {
    let (weights, metadata) = try loadArraysAndMetadata(
      url: modelFolder.appending(path: "weights.safetensors"))
    var other = metadata
    other["samplerate"] = "48000"
    let folder = TempDir()
    try save(arrays: weights, metadata: other, url: folder.url.appending(path: "w.safetensors"))
    await #expect(throws: SeparationError.self) {
      _ = try await MLXDemucsSeparator(weights: folder.url, entry: entry())
    }
  }

  @Test func aFolderWithoutWeightsIsRefused() async throws {
    let empty = TempDir()
    await #expect(throws: SeparationError.unexpectedModel("0 weight files in its folder")) {
      _ = try await MLXDemucsSeparator(weights: empty.url, entry: entry())
    }
  }
}

/// `swift test` runs the tests from an `.xctest` bundle, where MLX does not look for its Metal
/// library: it searches next to the binary, the main bundle, and each loaded bundle's resources
/// for `mlx-swift_Cmlx.bundle`. That bundle sits in the build folder, beside this target's own
/// resource bundle, so registering the build folder as a bundle is enough. An app, and
/// `xcodebuild test`, copy it into Resources and need none of this.
enum MLXTestSupport {
  static let metalLibrary: Void = {
    _ = Bundle(url: Bundle.module.bundleURL.deletingLastPathComponent())
  }()
}
