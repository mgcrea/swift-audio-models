import Foundation

/// Why a dictation did not start or did not finish. The words name no app, so any app can show
/// them as they are; the microphone's own failures are `VoiceIO`'s, worded by the app.
public enum DictationError: LocalizedError, Sendable, Equatable {
  /// The engine's audio format could not be made.
  case unsupportedAudioFormat
  /// Neither the language asked for, nor the device's, nor English can be dictated here.
  case noSupportedLanguage
  /// The model's folder lacks some of its files. Its name.
  case modelMissing(String)
  /// The model is there and did not load. The underlying error's description.
  case modelFailedToLoad(String)
  /// The engine failed while it listened or on the final pass. The underlying error's
  /// description.
  case recognitionFailed(String)

  public var errorDescription: String? {
    switch self {
    case .unsupportedAudioFormat: "Audio could not be set up for dictation."
    case .noSupportedLanguage: "Dictation is not available in any language on this device."
    case .modelMissing(let name):
      "\(name) isn't installed, or some of its files are missing. Download it again."
    case .modelFailedToLoad(let reason): "The dictation model did not load: \(reason)"
    case .recognitionFailed(let reason): "Dictation failed: \(reason)"
    }
  }
}
