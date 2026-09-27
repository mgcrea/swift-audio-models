import Foundation

/// Every model Pupitre knows about. Hashes and sizes are copied from the files themselves
/// (`shasum -a 256`, `stat`) at the pinned revision, never from a web page.
public enum ModelRegistry {
  public static let all: [ModelEntry] = [
    .demucs6StemMLX, .beatThis, .basicPitch, .btc,
  ]

  /// The model a step uses until the user picks another, when it is installed. Six stems for
  /// separation, because the piano is the part a Pupitre player most often wants.
  public static let defaultIDs: [PipelineStep: String] = [
    .separate: ModelEntry.demucs6StemMLX.id
  ]

  public static func entries(for step: PipelineStep) -> [ModelEntry] {
    all.filter { $0.step == step }
  }

  public static func entry(id: String) -> ModelEntry? {
    all.first { $0.id == id }
  }

  public static func defaultID(for step: PipelineStep) -> String? {
    defaultIDs[step]
  }
}

extension ModelEntry {
  static let demucsAttribution = """
    This product uses Hybrid Transformer Demucs by Meta Platforms, Inc., licensed under the \
    MIT License. Source: https://github.com/facebookresearch/demucs.
    """

  /// Our own export of the PyTorch weights for `HTDemucsNetwork` (docs/models/htdemucs-6s-mlx),
  /// published 2026-09-27 and checked against PyTorch on a real song: every stem above 100 dB.
  static let demucs6StemMLX = ModelEntry(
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

  static let beatThis = ModelEntry(
    id: "beat-this", step: .beats, displayName: "Beat This!",
    summary: "Finds beats and bar lines.", author: "JKU Linz", source: .planned,
    license: .mit)

  static let basicPitch = ModelEntry(
    id: "basic-pitch", step: .notes, displayName: "Basic Pitch",
    summary: "Turns an instrument's audio into notes.", author: "Spotify", source: .planned,
    license: .apache2)

  static let btc = ModelEntry(
    id: "btc", step: .chords, displayName: "BTC",
    summary: "Names the chords, including sevenths.", author: "Seoul National University",
    source: .planned, license: .mit)
}
