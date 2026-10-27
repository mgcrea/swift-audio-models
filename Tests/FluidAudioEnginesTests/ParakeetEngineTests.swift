import AudioModels
import FluidAudio
import Foundation
import SpeechTranscription
import Testing

@testable import FluidAudioEngines

/// What the engines decide without a model: the alphabet Parakeet is kept to, the decoder
/// rule its v3 family needs, and the entries each engine refuses. Moved from Cadence's
/// `CatalogSDKMappingTests`, from catalog entries to the package's.
@Suite("Parakeet engine")
struct ParakeetEngineTests {
  let temp = TempDir()

  static let parakeets: [ModelEntry] = [.parakeetV3, .parakeetV3Int4, .parakeetUltra, .parakeetV2]

  /// "Only French and English" is all Latin, so Parakeet is kept off Cyrillic and Greek. That
  /// is the whole of what FluidAudio can enforce.
  @Test func expectedLanguages_sharingAnAlphabet_filterToIt() throws {
    let filter = FluidTypeBridge.scriptFilter(for: [LanguageCode("fr"), LanguageCode("en")])
    #expect(filter?.script == .latin)
    let slavic = FluidTypeBridge.scriptFilter(for: [LanguageCode("ru"), LanguageCode("uk")])
    #expect(slavic?.script == .cyrillic)
  }

  /// Filtering to one alphabet would erase the other language, so a mixed set, an empty one
  /// or a language FluidAudio cannot place leaves Parakeet free.
  @Test func expectedLanguages_thatCannotShareAFilter_leaveDecodingAlone() throws {
    #expect(FluidTypeBridge.scriptFilter(for: []) == nil)
    #expect(FluidTypeBridge.scriptFilter(for: [LanguageCode("fr"), LanguageCode("ru")]) == nil)
    #expect(FluidTypeBridge.scriptFilter(for: [LanguageCode("fr"), LanguageCode("ja")]) == nil)
  }

  /// What a settings screen asks before it promises to keep Parakeet to a set of languages:
  /// yes only where the script filter above would hold, so a mixed set never looks kept.
  @Test func canKeepOnlyLanguagesOfOneScript() {
    #expect(ParakeetEngine.canKeep(to: [LanguageCode("fr"), LanguageCode("en")]))
    #expect(ParakeetEngine.canKeep(to: [LanguageCode("ru"), LanguageCode("uk")]))
    #expect(!ParakeetEngine.canKeep(to: [LanguageCode("fr"), LanguageCode("ru")]))
    #expect(!ParakeetEngine.canKeep(to: [LanguageCode("fr"), LanguageCode("ja")]))
    #expect(!ParakeetEngine.canKeep(to: []))
  }

  /// Every language Parakeet declares has to be placeable, or expecting it would quietly
  /// switch the filter off.
  @Test func everyParakeetLanguage_hasAnAlphabet() throws {
    for language in LanguageCode.parakeetV3 {
      #expect(
        FluidTypeBridge.scriptFilter(for: [language]) != nil,
        "\(language.rawValue) has no FluidAudio script")
    }
  }

  /// Mel chunk context drifts the v3 decoder into English on long non-English audio, and
  /// every model trained from v3 inherits that decoder. Keyed to `.v3` alone, the rule would
  /// hand the context to Ultra with nothing to show for it but a worse transcript, so this
  /// walks the four entries.
  @Test func everyV3FamilyEntry_runsWithoutMelChunkContext() throws {
    var withContext: [String] = []
    for entry in Self.parakeets {
      guard case .asr(let version, _) = FluidAudioModel.of(entry) else {
        Issue.record("\(entry.id) is not a Parakeet")
        continue
      }
      let config = ParakeetEngine.config(for: version)
      #expect(config.melChunkContextOverride == !version.isV3Family, "\(entry.id)")
      if config.melChunkContextOverride == true { withContext.append(entry.id) }
    }
    #expect(withContext == [ModelEntry.parakeetV2.id])
  }

  @Test func aDiarizerIsNotAParakeet() {
    #expect(throws: FluidAudioEngineError.wrongModel("pyannote-community-1")) {
      try ParakeetEngine(entry: .pyannoteDiarizer, folder: temp.url)
    }
  }

  /// Each diarizer runs its own model and no other, and neither runs a Parakeet.
  @Test func eachDiarizerRunsOnlyItsOwnModel() {
    #expect(throws: FluidAudioEngineError.wrongModel(ModelEntry.nemotron3Diarizer.id)) {
      try FluidDiarizerEngine(entry: .nemotron3Diarizer, folder: temp.url)
    }
    #expect(throws: FluidAudioEngineError.wrongModel(ModelEntry.pyannoteDiarizer.id)) {
      try NemotronDiarizerEngine(entry: .pyannoteDiarizer, folder: temp.url)
    }
    #expect(throws: FluidAudioEngineError.wrongModel(ModelEntry.parakeetV3.id)) {
      try FluidDiarizerEngine(entry: .parakeetV3, folder: temp.url)
    }
  }

  /// The descriptor names the entry, so an output says which model made it.
  @Test func theDescriptorIsTheEntrys() throws {
    let engine = try ParakeetEngine(entry: .parakeetUltra, folder: temp.url)
    #expect(
      engine.descriptor
        == EngineDescriptor(
          engineID: "parakeet-ultra", modelID: "parakeet-ultra", displayName: "Parakeet Ultra"))
  }

  /// An engine loads and never downloads: a folder without the model fails, and stays as it
  /// was.
  @Test func parakeetWithoutItsFilesThrows() async throws {
    let engine = try ParakeetEngine(entry: .parakeetV3, folder: temp.url)
    await #expect(throws: FluidAudioEngineError.notInstalled("Parakeet TDT v3")) {
      try await engine.prepare()
    }
    #expect(try FileManager.default.contentsOfDirectory(atPath: temp.url.path).isEmpty)
  }

  /// The same for both diarizers, whose loaders would otherwise download what is missing.
  @Test func diarizersWithoutTheirFilesThrow() async throws {
    let pyannote = try FluidDiarizerEngine(entry: .pyannoteDiarizer, folder: temp.url)
    await #expect(throws: FluidAudioEngineError.notInstalled("pyannote Community-1")) {
      try await pyannote.prepare()
    }
    let nemotron = try NemotronDiarizerEngine(entry: .nemotron3Diarizer, folder: temp.url)
    await #expect(throws: FluidAudioEngineError.notInstalled("Nemotron 3 Diarization")) {
      try await nemotron.prepare()
    }
    #expect(try FileManager.default.contentsOfDirectory(atPath: temp.url.path).isEmpty)
  }

  @Test func errorsNameNoAppAndNoEmDash() {
    let errors: [FluidAudioEngineError] = [
      .wrongModel("parakeet-tdt-0.6b-v3"), .notInstalled("Parakeet TDT v3"),
    ]
    for error in errors {
      let text = error.errorDescription ?? ""
      #expect(!text.isEmpty)
      for name in ["Pochette", "Pupitre", "Cadence", "—"] {
        #expect(!text.contains(name), "\(error) mentions \(name)")
      }
    }
  }
}
