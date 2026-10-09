import AudioModels
import Foundation
import MLX

/// HTDemucs through MLX on the GPU, over a whole song. It loads the one `.safetensors` file in
/// an installed model folder, as `Models/htdemucs-6s-mlx/export.py` writes it.
///
/// Chosen over Core ML because, on macOS 27, Core ML's GPU path gives wrong stems whenever
/// another process uses the GPU. MLX runs its own Metal kernels: it matched PyTorch at
/// 101–121 dB on a whole song in 4.6 s on an M5 Max, bit-identical under GPU load
/// (pupitre/docs/spikes/2026-09-27-htdemucs-mlx).
public final class MLXDemucsSeparator: StemSeparator, @unchecked Sendable {
  // @unchecked: the network and MLX's arrays are used by one `separate` call at a time.
  private let network: HTDemucsNetwork
  private let names: [String]

  /// Loads the weights in `folder` and checks them against `entry`. Throws
  /// `SeparationError.imprecise` when the GPU does not compute float32 at full precision.
  @concurrent
  public init(weights folder: URL, entry: ModelEntry) async throws {
    try MLXRuntime.prepare()
    let files = try FileManager.default.contentsOfDirectory(
      at: folder, includingPropertiesForKeys: nil)
    let candidates = files.filter { $0.pathExtension == "safetensors" }
    guard candidates.count == 1, let file = candidates.first else {
      throw SeparationError.unexpectedModel("\(candidates.count) weight files in its folder")
    }
    let (weights, metadata) = try loadArraysAndMetadata(url: file)
    // "pupitre-htdemucs-mlx" is written inside the published weights: it names the format,
    // not an app, and changing it here would reject every installed model.
    guard metadata["format"] == "pupitre-htdemucs-mlx", metadata["version"] == "1",
      metadata["samplerate"] == String(Int(StereoAudio.sampleRate)),
      let segment = metadata["segment"].flatMap(Int.init),
      let sources = metadata["sources"]?.split(separator: ",").map(String.init)
    else { throw SeparationError.unexpectedModel("its weights are not in the expected format") }
    guard sources == entry.outputs else {
      throw SeparationError.unexpectedModel(
        "stems \(sources.joined(separator: ", ")), the registry lists "
          + entry.outputs.joined(separator: ", "))
    }
    network = try HTDemucsNetwork(weights: weights, segment: segment)
    guard network.sources == sources.count else {
      throw SeparationError.unexpectedModel(
        "\(network.sources) stems in the weights, \(sources.count) in the metadata")
    }
    names = sources
  }

  @concurrent
  public func separate(
    _ audio: StereoAudio, progress: @escaping @Sendable (Int, Int) -> Void
  ) async throws -> Stems {
    let segment = network.segment
    // MLX keeps freed GPU buffers for reuse: several gigabytes by the end of a song. Keeping
    // them makes the song twice as fast as a capped cache; giving them back afterwards keeps
    // them from outliving it.
    defer { Memory.clearCache() }
    return try await DemucsChunking.separate(
      audio, names: names, segment: segment, progress: progress
    ) { chunk in
      let output = network(MLXArray(chunk, [2, segment])).asArray(Float.self)
      // (stem, channel, sample), contiguous: strides as DemucsChunking.accumulate reads them,
      // with a leading batch of one.
      let strides = [output.count, 2 * segment, segment, 1]
      return { stem, channel, from, count, weights, destination, start in
        output.withUnsafeBufferPointer { source in
          DemucsChunking.accumulate(
            source, strides: strides, stem: stem, channel: channel, from: from, count: count,
            weights: weights, into: destination, at: start)
        }
      }
    }
  }
}
