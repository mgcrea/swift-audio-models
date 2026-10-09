import AudioModels
import Foundation

public protocol NoteTranscriber: Sendable {
  /// The notes in `audio`, sorted by start. `progress` receives (windows done, windows total).
  func transcribe(_ audio: StereoAudio, progress: @escaping @Sendable (Int, Int) -> Void)
    async throws -> [TranscribedNote]
}

public enum TranscriptionError: Error, Equatable, LocalizedError {
  case unexpectedModel(String)
  case unreadableAudio

  public var errorDescription: String? {
    switch self {
    case .unexpectedModel(let detail):
      "The note transcription model isn't what this app expects: \(detail)."
    case .unreadableAudio:
      "That audio couldn't be prepared for note transcription."
    }
  }
}
