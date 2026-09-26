import Foundation

/// Every model Pupitre knows about. Hashes and sizes are copied from the files themselves
/// (`shasum -a 256`, `stat`) at the pinned revision, never from a web page.
public enum ModelRegistry {
  public static let all: [ModelEntry] = [
    .demucs4Stem, .demucs6Stem, .beatThis, .basicPitch, .btc,
  ]

  /// The model a step uses until the user picks another, when it is installed.
  public static let defaultIDs: [PipelineStep: String] = [
    .separate: ModelEntry.demucs4Stem.id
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

  static let demucs6Stem = ModelEntry(
    id: "demucs-6s-fp32",
    step: .separate,
    displayName: "Demucs, 6 stems",
    summary: "Also separates piano and guitar, so you can learn the piano part.",
    source: .planned,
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
