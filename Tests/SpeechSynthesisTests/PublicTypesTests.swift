import Foundation
import Testing

@testable import SpeechSynthesis

/// The types an app sees, before any model.
@Suite("Public types")
struct PublicTypesTests {
  /// The raw values are the checkpoint's language keys, which ConfigTests checks against the
  /// checkpoint itself.
  @Test func languagesAreNamedAsTheCheckpointNamesThem() {
    #expect(SpeechLanguage.french.rawValue == "french")
    #expect(SpeechLanguage.allCases.count == 11)
    #expect(SpeechLanguage(rawValue: "fr") == nil)
  }

  @Test func errorsNameNoAppAndUseNoDash() {
    let errors: [SpeechSynthesisError] = [
      .unexpectedModel("x"), .imprecise(0.01), .emptyText, .emptyTranscript,
      .referenceLength(42),
    ]
    for error in errors {
      let text = error.errorDescription ?? ""
      #expect(!text.isEmpty)
      for app in ["Cadence", "Pochette", "Pupitre"] { #expect(!text.contains(app), "\(error)") }
      #expect(!text.contains("—"), "\(error)")
    }
  }
}
