import Foundation

/// Every model Pupitre knows about. Hashes and sizes are copied from the files themselves
/// (`shasum -a 256`, `stat`) at the pinned revision, never from a web page.
public enum ModelRegistry {
  public static let all: [ModelEntry] = [
    .demucs6StemMLX, .demucs4Stem, .demucs6Stem, .beatThis, .basicPitch, .btc,
  ]

  /// The model a step uses until the user picks another, when it is installed. Six stems for
  /// separation, because the piano is the part a Pupitre player most often wants, through
  /// MLX, because Core ML's GPU path is wrong under load on macOS 27.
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
    MIT License. Source: https://github.com/facebookresearch/demucs. Core ML conversion by \
    Dejan Nikolic (MIT).
    """

  static let demucsMLXAttribution = """
    This product uses Hybrid Transformer Demucs by Meta Platforms, Inc., licensed under the \
    MIT License. Source: https://github.com/facebookresearch/demucs.
    """

  /// Our own export of the PyTorch weights for `HTDemucsNetwork` (docs/models/htdemucs-6s-mlx),
  /// published 2026-09-27 and checked against PyTorch on a real song: every stem above 100 dB.
  static let demucs6StemMLX = ModelEntry(
    id: "demucs-6s-mlx",
    step: .separate,
    displayName: "Demucs, 6 stems",
    summary: "Also separates piano and guitar, so you can learn the piano part.",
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
    attribution: demucsMLXAttribution,
    outputs: ["drums", "bass", "other", "vocals", "guitar", "piano"])

  /// Verified 2026-09-25: see docs/spikes/2026-09-25-htdemucs-coreml.
  static let demucs4Stem = ModelEntry(
    id: "demucs-4s-fp32",
    step: .separate,
    displayName: "Demucs, 4 stems",
    summary: "Splits a song into vocals, drums, bass and everything else.",
    source: .huggingFace(
      HuggingFaceSource(
        repo: "dexxdean/htdemucs-coreml",
        revision: "8b4d48132d579d5aa53fb0569de605c64318a2af",
        packagePath: "HTDemucs_CoreML.mlpackage",
        files: [
          ModelFile(
            path: "HTDemucs_CoreML.mlpackage/Manifest.json", bytes: 617,
            sha256: "2f02c634b94f7d97db7590766f6d3e15ba299c519dd40f5e476265fecf82a70c"),
          ModelFile(
            path: "HTDemucs_CoreML.mlpackage/Data/com.apple.CoreML/model.mlmodel",
            bytes: 42_821_996,
            sha256: "2df5b2241de48f4d9752403073488ab54d50ecb3a731acfa2e3e4ab3aac2f3c4"),
          ModelFile(
            path: "HTDemucs_CoreML.mlpackage/Data/com.apple.CoreML/weights/weight.bin",
            bytes: 378_366_080,
            sha256: "3b7c1b77a48919f4fa8fe744bdf487f46d6c91e00cae09134c8287d4dfa92d6f"),
        ])),
    license: .mit,
    attribution: demucsAttribution,
    outputs: ["vocals", "drums", "bass", "other"])

  /// Our own conversion with the same converter (docs/models/htdemucs-6s-fp32), published
  /// 2026-09-26 and checked against PyTorch on a real song: every stem above 70 dB.
  static let demucs6Stem = ModelEntry(
    id: "demucs-6s-fp32",
    step: .separate,
    displayName: "Demucs, 6 stems (Core ML)",
    summary: "The same six stems through Core ML, a larger download.",
    source: .huggingFace(
      HuggingFaceSource(
        repo: "mgcrea/pupitre-models",
        revision: "2e4838907a7a9eb0f06024568a1bcd7b11eebcff",
        packagePath: "htdemucs-6s-fp32/HTDemucs6s_CoreML.mlpackage",
        files: [
          ModelFile(
            path: "htdemucs-6s-fp32/HTDemucs6s_CoreML.mlpackage/Manifest.json", bytes: 617,
            sha256: "e97e7869a5d0c6d2decfb9cb02c3625568af09dd15623ca71c4c165532dd1e5f"),
          ModelFile(
            path:
              "htdemucs-6s-fp32/HTDemucs6s_CoreML.mlpackage/Data/com.apple.CoreML/model.mlmodel",
            bytes: 49_950_773,
            sha256: "684dc3c5b718941cf09bb7ad49418f584f6ecf3d09acb96a14711f960bfe6ca4"),
          ModelFile(
            path:
              "htdemucs-6s-fp32/HTDemucs6s_CoreML.mlpackage/Data/com.apple.CoreML/weights/weight.bin",
            bytes: 305_536_832,
            sha256: "766643e413cbba517d3ab665bb1bf530fc2cdecc9019564ff660c3f6697c5d1e"),
        ])),
    license: .mit,
    attribution: demucsAttribution,
    outputs: ["vocals", "drums", "bass", "other", "guitar", "piano"])

  static let beatThis = ModelEntry(
    id: "beat-this", step: .beats, displayName: "Beat This!",
    summary: "Finds beats and bar lines.", source: .planned, license: .mit)

  static let basicPitch = ModelEntry(
    id: "basic-pitch", step: .notes, displayName: "Basic Pitch",
    summary: "Turns an instrument's audio into notes.", source: .planned, license: .apache2)

  static let btc = ModelEntry(
    id: "btc", step: .chords, displayName: "BTC",
    summary: "Names the chords, including sevenths.", source: .planned, license: .mit)
}
