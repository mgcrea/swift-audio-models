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
}

extension LanguageCode: ExpressibleByStringLiteral {
  public init(stringLiteral value: String) { self.init(value) }
}
