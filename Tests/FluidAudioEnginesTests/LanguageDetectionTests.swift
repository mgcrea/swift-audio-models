import AudioModels
import Foundation
import SpeechTranscription
import Testing

@testable import FluidAudioEngines

/// The language Parakeet reports, which it cannot tell itself: v3 has no language token, so
/// the engine reads the transcript back. Plain text here, no model.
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

  /// With nothing expected, detection keeps to the model's own languages: English-only v2
  /// writes French speech in English words, and never reports French.
  @Test func withNothingExpectedDetectionKeepsToTheModelsLanguages() {
    let v2 = ParakeetEngine.languages(of: .v2)
    #expect(v2 == [.english])
    #expect(
      LanguageDetection.resolved(hint: nil, text: Self.french, expected: [], supported: v2)
        == "en")
    // What the caller expects still wins over the model's list.
    #expect(
      LanguageDetection.resolved(hint: nil, text: Self.french, expected: ["fr"], supported: v2)
        == "fr")
  }

  /// Each entry's languages: English for v2, v3's 25 for the v3 family.
  @Test func eachParakeetDetectsAmongItsOwnLanguages() {
    let expected: [(ModelEntry, Set<LanguageCode>)] = [
      (.parakeetV3, LanguageCode.parakeetV3), (.parakeetV3Int4, LanguageCode.parakeetV3),
      (.parakeetUltra, LanguageCode.parakeetV3), (.parakeetV2, [.english]),
    ]
    for (entry, languages) in expected {
      guard case .asr(let version, _) = FluidAudioModel.of(entry) else {
        Issue.record("\(entry.id) is not a Parakeet")
        continue
      }
      #expect(ParakeetEngine.languages(of: version) == languages, "\(entry.id)")
    }
  }
}
