import AudioModels
import Foundation

/// Spotify's Basic Pitch, the ICASSP 2022 model as basic-pitch 0.4.0 ships it for Core ML,
/// inside this module (Models/basic-pitch/README.md says where its bytes came from).
public enum BasicPitch {
  /// The bundle holding the model and its licence.
  public static let bundle = Bundle.module

  /// The `.mlpackage`, uncompiled: `BasicPitchTranscriber` compiles it on first use.
  public static let modelURL: URL = {
    guard let url = Bundle.module.url(forResource: "nmp", withExtension: "mlpackage") else {
      preconditionFailure("NoteTranscription's bundle has no nmp.mlpackage")
    }
    return url
  }()
}

extension ModelEntry {
  /// Built in: nothing to download, nothing to remove.
  public static let basicPitch = ModelEntry(
    id: "basic-pitch",
    step: .notes,
    displayName: "Basic Pitch",
    summary: "Turns an instrument's audio into notes.",
    author: "Spotify",
    source: .packaged(BasicPitch.modelURL),
    license: .apache2,
    attribution: """
      This product uses Basic Pitch by Spotify AB, licensed under the Apache License 2.0. \
      Source: https://github.com/spotify/basic-pitch.
      """)
}
