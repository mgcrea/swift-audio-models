import AudioModels
import Foundation
import SpeechTranscription

public enum FluidAudioEngineError: Error, Equatable, LocalizedError {
  /// An entry handed to an engine that runs another model: a diarizer to Parakeet, or one
  /// diarizer's entry to the other.
  case wrongModel(String)
  /// The folder does not hold everything the model loads from, markers included. Every
  /// FluidAudio loader but Parakeet's would download what is missing, in the middle of a
  /// transcription, with no progress shown; an engine here refuses instead.
  case notInstalled(String)
  /// `StreamingTranscriber.start` while its last session has neither finished nor been
  /// cancelled: its engine reads one utterance at a time.
  case sessionInProgress
  /// The 16 kHz mono format a live session takes could not be made.
  case unsupportedAudioFormat

  public var errorDescription: String? {
    switch self {
    case .wrongModel(let id): "\(id) isn't a model this engine runs."
    case .notInstalled(let name):
      "\(name) isn't installed, or some of its files are missing. Download it again."
    case .sessionInProgress: "A live transcription is already running."
    case .unsupportedAudioFormat: "Live transcription could not set up its audio format."
    }
  }
}

extension EngineDescriptor {
  /// What an engine reports when the caller gives no descriptor: the entry's own id and name.
  init(entry: ModelEntry) {
    self.init(engineID: entry.id, modelID: entry.id, displayName: entry.displayName)
  }
}

extension FluidAudioFolder {
  /// Throws unless `entry` is complete in `folder`, so a loader never finds anything to
  /// download. Builds no fetcher, so it writes nothing FluidAudio reads while it loads.
  static func requireInstalled(_ entry: ModelEntry, in folder: URL) throws {
    guard isInstalled(entry, in: folder) else {
      throw FluidAudioEngineError.notInstalled(entry.displayName)
    }
  }
}
