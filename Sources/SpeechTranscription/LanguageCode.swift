import Foundation

/// A language tag, normalized to the lowercase base language: "fr-CA" and "FR" are both "fr".
///
/// Engines disagree about granularity (Apple Speech takes "en-US", Whisper takes "en"), so a
/// caller stores the base language and each engine widens it: someone who picked "English"
/// does not want a transcription to fail because their file is en-GB.
public struct LanguageCode: Sendable, Hashable, Codable, Comparable, CustomStringConvertible {
  public let rawValue: String

  public init(_ rawValue: String) {
    let base = rawValue.split(separator: "-", maxSplits: 1).first.map(String.init) ?? rawValue
    self.rawValue = base.lowercased()
  }

  public init(from decoder: any Decoder) throws {
    self.init(try decoder.singleValueContainer().decode(String.self))
  }

  public func encode(to encoder: any Encoder) throws {
    var container = encoder.singleValueContainer()
    try container.encode(rawValue)
  }

  public var description: String { rawValue }

  public static func < (lhs: Self, rhs: Self) -> Bool { lhs.rawValue < rhs.rawValue }

  /// The name in the current locale, e.g. "French" for "fr".
  public var displayName: String {
    Locale.current.localizedString(forLanguageCode: rawValue)?.localizedCapitalized
      ?? rawValue.uppercased()
  }

  public static let english = LanguageCode("en")

  /// The 25 languages Parakeet TDT v3 was trained on.
  public static let parakeetV3: Set<LanguageCode> = [
    "bg", "cs", "da", "de", "el", "en", "es", "et", "fi", "fr", "hr", "hu", "it",
    "lt", "lv", "mt", "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "uk",
  ]

  /// The 14 languages Cohere Transcribe 2.0 and 2.0 Nano were trained on.
  public static let cohereTranscribe2: Set<LanguageCode> = [
    "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh",
  ]

  /// The 100 languages Whisper large-v3 was trained on: v2's 99 plus Cantonese.
  ///
  /// Transcribed from `Constants.languages` in WhisperKit, which maps 112 English names onto
  /// these 100 codes ("burmese" and "myanmar" both mean "my"). The codes are what the decoder
  /// accepts, so the codes are what is stored.
  public static let whisperLargeV3: Set<LanguageCode> = [
    "af", "am", "ar", "as", "az", "ba", "be", "bg", "bn", "bo", "br", "bs", "ca", "cs",
    "cy", "da", "de", "el", "en", "es", "et", "eu", "fa", "fi", "fo", "fr", "gl", "gu",
    "ha", "haw", "he", "hi", "hr", "ht", "hu", "hy", "id", "is", "it", "ja", "jw", "ka",
    "kk", "km", "kn", "ko", "la", "lb", "ln", "lo", "lt", "lv", "mg", "mi", "mk", "ml",
    "mn", "mr", "ms", "mt", "my", "ne", "nl", "nn", "no", "oc", "pa", "pl", "ps", "pt",
    "ro", "ru", "sa", "sd", "si", "sk", "sl", "sn", "so", "sq", "sr", "su", "sv", "sw",
    "ta", "te", "tg", "th", "tk", "tl", "tr", "tt", "uk", "ur", "uz", "vi", "yi", "yo",
    "yue", "zh",
  ]
}

extension LanguageCode: ExpressibleByStringLiteral {
  public init(stringLiteral value: String) { self.init(value) }
}
