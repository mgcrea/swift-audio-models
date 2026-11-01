import AudioModels
@preconcurrency import CoreML
import FluidAudio
import Foundation

/// Builds FluidAudio's `VadManager` from the folder an app's store installed `sileroVad` into,
/// offline. `VadManager`'s own folder initializer goes through FluidAudio's hub loader, which
/// looks under a `Models` subfolder, downloads what it does not find, and deletes and downloads
/// again a folder that fails to load. This one loads the compiled model itself and hands it
/// over, so nothing here can reach the network. Never hand a store-installed folder to
/// `VadManager(config:modelDirectory:)`: FluidAudio reads that repository at `main`, not the
/// pinned commit, so it can purge the folder and download it again.
enum SileroVad {
  /// Given to Core ML and to `VadConfig` by name, never left to a default parameter, which a
  /// FluidAudio release could change.
  static let computeUnits: MLComputeUnits = .cpuAndNeuralEngine

  /// `folder` is the installed folder, a FluidAudio models root. `threshold` is the speech
  /// probability `VadManager`'s own segmentation counts as speech; a caller reading the
  /// probabilities itself applies its own.
  static func manager(from folder: URL, threshold: Float) async throws -> VadManager {
    let entry = ModelEntry.sileroVad
    try FluidAudioFolder.requireInstalled(entry, in: folder)
    guard let directory = FluidAudioFolder.modelFolder(for: entry, in: folder) else {
      throw FluidAudioEngineError.wrongModel(entry.id)
    }
    let configuration = MLModelConfiguration()
    configuration.computeUnits = computeUnits
    let model = try await MLModel.load(
      contentsOf: directory.appending(path: ModelNames.VAD.sileroVadFile),
      configuration: configuration)
    return VadManager(
      config: VadConfig(defaultThreshold: threshold, computeUnits: computeUnits),
      vadModel: model)
  }
}
