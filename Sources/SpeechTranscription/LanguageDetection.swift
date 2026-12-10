import Foundation
import NaturalLanguage

/// The language of what an engine heard, for the engines that report none (Parakeet v3 has no
/// language token; Cohere Transcribe 2 is prompted with "unknown language" and writes none):
/// the hint when the caller gave one, since that is what was transcribed, or else the language
/// its transcript is written in, among those it can be. NaturalLanguage, an Apple framework,
/// is the only import here beyond Foundation.
public enum LanguageDetection {
  /// Below this, the recognizer is guessing, and a wrong language is worse than none: a
  /// caller would file the recording under it.
  public static let floor = 0.5
  /// Fewer words than this are too few to tell closely related languages apart.
  public static let minimumWords = 20

  /// The hint when there is one; else `language(of:among:)` over `expected`, or, when
  /// `expected` is empty, over `supported`: the languages the model itself transcribes, so
  /// English-only v2 never reports a language it cannot write.
  public static func resolved(
    hint: LanguageCode?, text: String, expected: Set<LanguageCode>,
    supported: Set<LanguageCode>
  ) -> LanguageCode? {
    if let hint { return hint }
    return language(of: text, among: expected.isEmpty ? supported : expected)
  }

  /// NLLanguageRecognizer constrained to `among`; nil under `minimumWords` words.
  public static func language(of text: String, among: Set<LanguageCode>) -> LanguageCode? {
    guard wordCount(text) >= minimumWords else { return nil }
    let recognizer = NLLanguageRecognizer()
    recognizer.languageConstraints = among.map { NLLanguage(rawValue: $0.rawValue) }
    recognizer.processString(text)
    let hypotheses = recognizer.languageHypotheses(withMaximum: 3)
    return best(of: Dictionary(uniqueKeysWithValues: hypotheses.map { ($0.rawValue, $1) }))
  }

  /// The top hypothesis if it reaches `floor`.
  public static func best(of hypotheses: [String: Double]) -> LanguageCode? {
    guard let top = hypotheses.max(by: { $0.value < $1.value }), top.value >= floor else {
      return nil
    }
    return LanguageCode(top.key)
  }

  /// Words as spaces separate them, except that in Chinese and Japanese, which have none, each
  /// character counts as one: a paragraph of Japanese is one "word" between spaces, and would
  /// never reach `minimumWords`.
  public static func wordCount(_ text: String) -> Int {
    text.split(whereSeparator: \.isWhitespace).reduce(0) { total, token in
      let spaceless = token.filter { SpacelessScript.contains($0) && $0.isLetter }.count
      return total + max(spaceless, 1)
    }
  }
}
