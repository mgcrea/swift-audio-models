import AudioModels
import Foundation
import SpeechTranscription
import Testing

@testable import FluidAudioEngines

/// The languages each Parakeet entry detects among (`LanguageDetection` itself is tested in
/// SpeechTranscriptionTests).
@Suite("Parakeet languages")
struct ParakeetLanguagesTests {
  /// LanguageDetectionTests' paragraph, 30 words.
  static let french =
    "Le matin, nous prenons le train pour aller travailler en ville. Le voyage dure presque "
    + "une heure, alors je lis le journal et je regarde passer les grands champs verts."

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
