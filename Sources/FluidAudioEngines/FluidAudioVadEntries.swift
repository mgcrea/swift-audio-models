import AudioModels
import Foundation

/// The speech detector FluidAudio runs, pinned the way `FluidAudioEntries.swift` pins its
/// speech models: to the commit read from the Hugging Face API (2026-11-02), never `main`, which
/// is where FluidAudio downloads it from. `bytes` sums what FluidAudio fetches: the one compiled
/// model `VadManager` loads and the root `config.json`, not the repository, which carries five
/// other builds of the model.
extension ModelEntry {
  /// Silero VAD 6.2.1, in the build that reads 256 ms of 16 kHz audio a call. It finds where
  /// speech starts and stops, so a live stream can be cut into utterances at its pauses.
  public static let sileroVad = ModelEntry(
    id: "silero-vad",
    step: .detectSpeech,
    displayName: "Silero VAD",
    summary: "Finds where speech starts and stops, for a 1 MB download.",
    author: "Silero Team",
    source: .sdk(
      SDKSource(
        sdk: FluidAudioFetcher.sdk,
        pins: [
          SDKSource.Pin(
            repo: "FluidInference/silero-vad-coreml",
            revision: "b419383c55c110e2c9271fa6ee0ea83d03c70d96")
        ],
        weights: [
          ModelFile(
            path: "silero-vad/silero-vad-unified-256ms-v6.2.1.mlmodelc/weights/weight.bin",
            bytes: 882_304,
            sha256: "53ecc8b5081146140ab654c89109cf001f2183abddd7a2411c5081feeffff063")
        ],
        bytes: 1_063_427, folderExtension: "fluid")),
    license: .mit,
    // The model card's own words: "Developed by: Silero Team (original), converted by
    // FluidAudio".
    attribution: "Silero VAD by Silero Team, Core ML conversion by FluidAudio")
}
