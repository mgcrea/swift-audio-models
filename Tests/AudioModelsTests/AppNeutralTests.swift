import Foundation
import Testing

@testable import AudioModels

/// Several apps share this package: each names its own folder and keys, and nothing the user
/// reads names one app.
@Suite("App-neutral")
struct AppNeutralTests {
  @Test func eachAppHasItsOwnModelsFolder() {
    let path = ModelLocations.applicationSupport("Pochette").root.path(percentEncoded: false)
    #expect(path.hasSuffix("/Pochette/Models/"))
    #expect(path.hasPrefix(URL.applicationSupportDirectory.path(percentEncoded: false)))
  }

  @Test func activeKeysUseTheAppsPrefix() {
    #expect(ModelStore.activeKey(.separate, prefix: "pupitre.model") == "pupitre.model.separate")
    #expect(ModelStore.activeKey(.notes, prefix: "pochette.model") == "pochette.model.notes")
    #expect(ModelStore.activeKey(.speak, prefix: "cadence.model") == "cadence.model.speak")
  }

  /// Speech synthesis is a step of its own. Its raw value names a defaults key, so it never
  /// changes.
  @Test func speakingIsAStep() {
    #expect(ModelStep.allCases.contains(.speak))
    #expect(ModelStep.speak.rawValue == "speak")
  }

  /// Transcription and diarization are steps too, with raw values that name defaults keys.
  @Test func transcribingAndDiarizingAreSteps() {
    #expect(ModelStep.transcribe.rawValue == "transcribe")
    #expect(ModelStep.diarize.rawValue == "diarize")
  }

  @Test @MainActor func aStoreReportsItsOwnKeys() {
    let store = ModelStore(
      installer: ModelInstaller(locations: ModelLocations(root: TempDir().url)),
      registry: [], defaultIDs: [:], defaultsPrefix: "pochette.model",
      defaults: UserDefaults(suiteName: "AudioModelsTests-\(UUID().uuidString)")!)
    #expect(store.activeKey(.separate) == "pochette.model.separate")
  }

  @Test func errorsNameNoApp() {
    let errors: [ModelInstallError] = [
      .notDownloadable("x"), .network("timed out"), .fileMismatch(path: "a/b", repo: "o/r"),
      .diskFull, .notEnoughSpace(needed: 2_000_000, available: 1_000_000),
      .compileFailed("bad"), .incomplete("x"),
    ]
    for error in errors {
      let text = error.errorDescription ?? ""
      #expect(!text.isEmpty)
      #expect(!text.contains("Pupitre"), "\(error)")
      #expect(!text.contains("—"), "\(error)")
    }
  }
}
