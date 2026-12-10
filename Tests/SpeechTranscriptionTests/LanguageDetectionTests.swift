import Foundation
import SpeechTranscription
import Testing

/// The language Parakeet and Cohere report, which they cannot tell themselves: the engine reads
/// the transcript back. Plain text here, no model.
@Suite("Language detection")
struct LanguageDetectionTests {
  /// 30 words each, plain prose.
  static let french =
    "Le matin, nous prenons le train pour aller travailler en ville. Le voyage dure presque "
    + "une heure, alors je lis le journal et je regarde passer les grands champs verts."
  static let english =
    "Every morning we take the train into the city for work. The journey lasts almost an "
    + "hour, so I read the newspaper and watch the green fields go slowly past."

  @Test func aFrenchParagraphIsFrench() {
    #expect(Self.french.split(separator: " ").count == 30)
    #expect(LanguageDetection.language(of: Self.french, among: LanguageCode.parakeetV3) == "fr")
  }

  @Test func anEnglishParagraphIsEnglish() {
    #expect(Self.english.split(separator: " ").count == 30)
    #expect(LanguageDetection.language(of: Self.english, among: LanguageCode.parakeetV3) == "en")
  }

  /// A short transcript is too little to tell, and a wrong language is worse than none.
  @Test func fewWordsGiveNoLanguage() {
    let short = Self.french.split(separator: " ").prefix(19).joined(separator: " ")
    #expect(LanguageDetection.language(of: short, among: LanguageCode.parakeetV3) == nil)
  }

  @Test func aWeakGuessGivesNoLanguage() {
    #expect(LanguageDetection.best(of: ["fr": 0.45, "en": 0.40]) == nil)
    #expect(LanguageDetection.best(of: ["fr": 0.5]) == "fr")
  }

  /// The caller said which language it is: that is what was transcribed, so that is what is
  /// reported, whatever the text looks like.
  @Test func theHintWins() {
    #expect(
      LanguageDetection.resolved(
        hint: "en", text: Self.french, expected: [], supported: LanguageCode.parakeetV3) == "en")
  }

  @Test func noHintDetects() {
    #expect(
      LanguageDetection.resolved(
        hint: nil, text: Self.french, expected: [], supported: LanguageCode.parakeetV3) == "fr")
  }

  /// Chinese and Japanese have no spaces: each character counts as a word, so a sentence of
  /// either is long enough to be read.
  @Test func spacelessScriptsCountCharacters() {
    #expect(LanguageDetection.wordCount("会议推迟到下周四举行。") == 10)
    #expect(LanguageDetection.wordCount("hello world") == 2)
    #expect(LanguageDetection.wordCount("東京 is big") == 4)
  }
}
