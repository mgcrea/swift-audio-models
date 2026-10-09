import AudioModels
import Foundation

/// The separation models this package runs. Hashes and sizes are copied from the files
/// themselves (`shasum -a 256`, `stat`) at the pinned revision, never from a web page. Which
/// of them an app offers, and which is its default, is the app's registry.
extension ModelEntry {
  static let demucsAttribution = """
    This product uses Hybrid Transformer Demucs by Meta Platforms, Inc., licensed under the \
    MIT License. Source: https://github.com/facebookresearch/demucs.
    """

  /// Our own export of the PyTorch weights for `HTDemucsNetwork` (Models/htdemucs-6s-mlx),
  /// published 2026-09-27 and checked against PyTorch on a real song: every stem above 100 dB.
  /// The id names the folder on disk and apps' defaults keys: it never changes.
  public static let demucs6Stem = ModelEntry(
    id: "demucs-6s-mlx",
    step: .separate,
    displayName: "Demucs, 6 stems",
    summary: "Splits a song into vocals, drums, bass, guitar, piano and everything else.",
    author: "Meta",
    source: .huggingFace(
      HuggingFaceSource(
        repo: "mgcrea/pupitre-models",
        revision: "ebd983f5636006a71e0fb4e2489f7114ed251870",
        packagePath: "htdemucs-6s-mlx",
        files: [
          ModelFile(
            path: "htdemucs-6s-mlx/htdemucs_6s.safetensors", bytes: 109_714_420,
            sha256: "c6769b2f77654ab88e4bc7d0952fa1ce65968862e8a0a28beea358468940b9ab")
        ],
        format: .mlx)),
    license: .mit,
    attribution: demucsAttribution,
    outputs: ["drums", "bass", "other", "vocals", "guitar", "piano"])
}
