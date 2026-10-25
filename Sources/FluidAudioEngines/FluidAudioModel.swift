import AudioModels
import FluidAudio
import Foundation

/// What an entry is in FluidAudio's own terms: the version and precision its ASR loader takes,
/// or which diarizer and preset. The entries stay plain `AudioModels` data; this is where they
/// meet FluidAudio's enums, so a wrong mapping fails a test rather than a user's download.
enum FluidAudioModel: Sendable {
  case asr(AsrModelVersion, ParakeetEncoderPrecision)
  case pyannote
  case nemotron(Nemotron3Config)

  /// Every entry this package runs on FluidAudio, which is every repository the fetcher pins.
  static let entries: [ModelEntry] = [
    .parakeetV3, .parakeetV3Int4, .parakeetUltra, .parakeetV2, .pyannoteDiarizer,
    .nemotron3Diarizer,
  ]

  /// Keyed by id, which never changes, so nil means the entry is not FluidAudio's.
  static func of(_ entry: ModelEntry) -> FluidAudioModel? {
    switch entry.id {
    case ModelEntry.parakeetV3.id: .asr(.v3, .int8)
    case ModelEntry.parakeetV3Int4.id: .asr(.v3, .int4)
    // Ultra's repository has one 8-bit encoder, loaded whatever precision is asked for.
    case ModelEntry.parakeetUltra.id: .asr(.ultra, .int8)
    case ModelEntry.parakeetV2.id: .asr(.v2, .int8)
    case ModelEntry.pyannoteDiarizer.id: .pyannote
    case ModelEntry.nemotron3Diarizer.id:
      Nemotron3Config.preset(named: "fast128").map(Self.nemotron)
    default: nil
    }
  }

  /// The entry whose source this is. Sources are compared whole: both v3 builds share a pin
  /// and differ in their weights.
  static func of(_ source: SDKSource) -> FluidAudioModel? {
    entries.first { $0.sdk == source }.flatMap(of)
  }

  /// The folder FluidAudio writes the model into, inside the models root. Asked of the SDK
  /// rather than derived from the repository, whose `-coreml` suffix the folder drops: a
  /// derived name would be a folder FluidAudio never writes, and its loaders and CLI would
  /// not find what the other wrote.
  var folderName: String {
    switch self {
    case .asr(let version, _): AsrModels.defaultCacheDirectory(for: version).lastPathComponent
    case .pyannote: Repo.diarizer.folderName
    case .nemotron: Repo.nemotron3Diarization.folderName
    }
  }
}
