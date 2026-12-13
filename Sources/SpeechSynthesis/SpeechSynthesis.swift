import AudioModels
import Foundation

/// A voice to speak in: a recording of it and what the recording says. Qwen3-TTS conditions
/// on both at every call, so there is nothing to keep between calls but these two.
public struct VoiceReference: Sendable {
  /// Any file AVFoundation decodes; resampled to 24 kHz mono. Between 1 and 30 seconds.
  public let audio: URL
  /// What the clip says, word for word.
  public let text: String

  public init(audio: URL, text: String) {
    self.audio = audio
    self.text = text
  }
}

/// The languages the checkpoint knows. Raw values are its config's `codec_language_id` keys:
/// a code such as "fr" would match none and silently mean no language, which is why this is
/// an enum and not a string.
public enum SpeechLanguage: String, Sendable, CaseIterable {
  case auto
  case chinese
  case english
  case japanese
  case korean
  case german
  case french
  case russian
  case portuguese
  case spanish
  case italian
}

public enum SpeechSynthesisError: Error, Equatable, LocalizedError {
  /// The folder is not the checkpoint this package runs, or is damaged.
  case unexpectedModel(String)
  /// The GPU computes float32 at reduced precision (the relative error of a test product).
  case imprecise(Double)
  /// Nothing to say: the text is empty or only spaces.
  case emptyText
  /// The reference's transcript is empty: the model needs the words the clip says.
  case emptyTranscript
  /// The reference clip's duration in seconds, outside 1 to 30.
  case referenceLength(Double)
  /// The checkpoint is CustomVoice, which speaks in its own voices and clones none.
  case cannotClone
  /// The checkpoint has no voice of that name (or is Base, which has none of its own).
  case unknownVoice(String)

  public var errorDescription: String? {
    switch self {
    case .unexpectedModel(let detail):
      "The speech model isn't what this app expects: \(detail)."
    case .imprecise(let error):
      "The GPU isn't computing at the precision speech synthesis needs (relative error "
        + "\(error.formatted(.number.notation(.scientific).precision(.significantDigits(2)))))."
    case .emptyText:
      "There's no text to speak."
    case .emptyTranscript:
      "The voice's reference clip needs the words it says."
    case .referenceLength(let seconds):
      "The voice's reference clip is \(seconds.formatted(.number.precision(.fractionLength(1)))) "
        + "seconds long; it needs to be between 1 and 30 seconds."
    case .cannotClone:
      "This speech model speaks in its own voices and can't imitate a recording."
    case .unknownVoice(let voice):
      "This speech model has no voice called “\(voice)”."
    }
  }
}
