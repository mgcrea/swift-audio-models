import AudioModels
import Foundation
import SpeechTranscription
import Testing
import WhisperKit

@testable import WhisperKitEngines

/// What the entry, the fetcher and the engine decide without the network or a model: the
/// commits and weights the entry pins, where WhisperKit is told to look, and the decoder
/// options and languages it is handed. The decoding tests are Cadence's
/// `WhisperCatalogMappingTests`, moved from its catalog entry to the package's.
@Suite("WhisperKit")
struct WhisperKitTests {
  let temp = TempDir()
  private let hex = Set("0123456789abcdef")
  private let variant = "openai_whisper-large-v3-v20240930_626MB"

  private func write(_ text: String = "x", to path: String) throws {
    let url = temp.url.appending(path: path)
    try FileManager.default.createDirectory(
      at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
    try Data(text.utf8).write(to: url)
  }

  /// The model's repository names the installed folder, so it comes first; the tokenizer's
  /// is pinned too, or WhisperKit's own fallback would read it from `main`.
  @Test func theEntryPinsBothRepos() throws {
    let entry = ModelEntry.whisperLargeV3Turbo
    let source = try #require(entry.sdk)
    #expect(entry.id == "whisper-large-v3-turbo")
    #expect(entry.step == .transcribe)
    #expect(source.sdk == WhisperKitFetcher.sdk)
    #expect(WhisperKitFetcher.sdk == "whisperkit")
    #expect(source.folderExtension == "whisperkit")
    #expect(source.pins.map(\.repo) == ["argmaxinc/whisperkit-coreml", "openai/whisper-large-v3"])
    #expect(
      source.pins.map(\.revision) == [
        "0f63a7800b00dd0226abd051b906c246e1907482", "06f233fe06e710322aca913c1bc4249a0d71fce1",
      ])
    for pin in source.pins {
      #expect(pin.revision.count == 40, "\(pin.repo): revision must be a full commit")
      #expect(pin.revision.allSatisfy(hex.contains), "\(pin.repo): revision is not hex")
    }
  }

  /// The download's size, and the two weights the installer hashes, where the Hub writes
  /// them: `models/<owner>/<repo>/<variant>/...` inside the installed folder.
  @Test func theEntryHasItsBytesAndWeights() throws {
    let source = try #require(ModelEntry.whisperLargeV3Turbo.sdk)
    #expect(source.bytes == 629_482_970)
    #expect(ModelEntry.whisperLargeV3Turbo.totalBytes == 629_482_970)
    let weightBytes = source.weights.reduce(0) { $0 + $1.bytes }
    #expect(source.weights.count == 2)
    #expect(weightBytes == 421_968_768 + 203_199_860)
    #expect(weightBytes < source.bytes, "the weights are part of the download")

    let hub = HubApiWrapper(downloadBase: temp.url)
      .localRepoLocation(HubApiWrapper.Repo(id: "argmaxinc/whisperkit-coreml", type: .models))
      .appending(path: variant)
    for file in source.weights {
      #expect(file.sha256.count == 64 && file.sha256.allSatisfy(hex.contains), "\(file.path)")
      #expect(
        temp.url.appending(path: file.path).path.hasPrefix(hub.path + "/"),
        "\(file.path) is not where the Hub writes the variant")
    }
    #expect(
      source.weights.map(\.path) == [
        "models/argmaxinc/whisperkit-coreml/\(variant)/AudioEncoder.mlmodelc/weights/weight.bin",
        "models/argmaxinc/whisperkit-coreml/\(variant)/TextDecoder.mlmodelc/weights/weight.bin",
      ])
  }

  @Test func namesItsAuthorLicenceAndCredit() {
    let entry = ModelEntry.whisperLargeV3Turbo
    #expect(entry.displayName == "Whisper large-v3-turbo")
    #expect(entry.author == "OpenAI")
    #expect(entry.license.name == "MIT")
    #expect(
      entry.license.url.absoluteString == "https://github.com/openai/whisper/blob/main/LICENSE")
    #expect(entry.attribution == "Whisper large-v3-turbo by OpenAI, Core ML conversion by Argmax")
  }

  /// The engine reads the installed folder and nothing else: the variant from where the
  /// fetcher put it, the tokenizer from the Hub layout under the same folder, and no download
  /// whatever is missing.
  @Test func theEngineLoadsTheInstalledFolderAndNeverDownloads() throws {
    let config = WhisperKitEngine.config(in: temp.url)
    #expect(config.download == false)
    #expect(config.load == true)
    #expect(config.model == variant)
    #expect(config.downloadBase == temp.url)
    #expect(config.tokenizerFolder == temp.url)
    let modelFolder = try #require(config.modelFolder)
    #expect(modelFolder.hasSuffix("models/argmaxinc/whisperkit-coreml/\(variant)"))
    #expect(modelFolder.hasPrefix(temp.url.path))
  }

  /// The package's 100-language set is transcribed from the SDK by hand, so it can drift
  /// either way, and both ways are silent: a code the decoder does not know becomes a `<|xx|>`
  /// token that does not exist, and one the set omits is a language no picker offers.
  @Test func whisperLanguagesAreTheSDKs() {
    #expect(Set(Constants.languages.values) == Set(LanguageCode.whisperLargeV3.map(\.rawValue)))
    #expect(WhisperKitEngine.supportedLanguageCodes == Set(Constants.languages.values))
  }

  /// `DecodingOptions.wordTimestamps` defaults to false, and the failure is silent: segments
  /// come back with no words, and a caller aligning speakers has nothing to join on.
  @Test func decodeOptions_alwaysRequestWordTimings() throws {
    #expect(try WhisperKitEngine.decodeOptions(for: nil).wordTimestamps)
    #expect(try WhisperKitEngine.decodeOptions(for: .english).wordTimestamps)
  }

  /// `DecodingOptions` derives `detectLanguage` from `!usePrefillPrompt`, which defaults to
  /// true, so a nil language means no detection and the decoder falls back to English.
  @Test func decodeOptions_withoutAHint_requestDetectionRatherThanDefaultingToEnglish() throws {
    let options = try WhisperKitEngine.decodeOptions(for: nil)
    #expect(options.language == nil)
    #expect(options.detectLanguage, "a hintless job would be forced to English")
  }

  @Test func decodeOptions_withAHint_pinTheLanguageAndSkipDetection() throws {
    let options = try WhisperKitEngine.decodeOptions(for: LanguageCode("fr"))
    #expect(options.language == "fr")
    #expect(!options.detectLanguage)
  }

  /// "fr-CA" would otherwise become a token that does not exist. `LanguageCode` narrows it on
  /// the way in; this pins that.
  @Test func regionalTags_narrowToTheBaseLanguage() throws {
    #expect(try WhisperKitEngine.language(LanguageCode("fr-CA")) == "fr")
  }

  @Test func anUnknownLanguageThrowsRatherThanDefaulting() {
    #expect(throws: WhisperKitEngineError.unknownLanguage("zzz")) {
      try WhisperKitEngine.language(LanguageCode("zzz"))
    }
  }

  /// The three compiled models are not enough: without every file WhisperKit's local
  /// tokenizer load reads, it downloads the tokenizer from the Hub, from `main`, inside the
  /// first transcription. A folder missing `tokenizer_config.json` is one of those.
  @Test func isCompleteNeedsTheTokenizer() throws {
    let source = try #require(ModelEntry.whisperLargeV3Turbo.sdk)
    let fetcher = WhisperKitFetcher()
    let tokenizer = "models/openai/whisper-large-v3"
    for name in ["AudioEncoder", "TextDecoder", "MelSpectrogram"] {
      try write(to: "models/argmaxinc/whisperkit-coreml/\(variant)/\(name).mlmodelc/coremldata.bin")
    }
    #expect(!fetcher.isComplete(source, at: temp.url), "no tokenizer")
    #expect(!WhisperKitFetcher.isComplete(source, at: temp.url))

    try write("{}", to: "\(tokenizer)/tokenizer.json")
    try write("{}", to: "\(tokenizer)/config.json")
    #expect(!fetcher.isComplete(source, at: temp.url), "no tokenizer_config.json")
    #expect(!WhisperKitFetcher.isComplete(source, at: temp.url))

    try write("{}", to: "\(tokenizer)/tokenizer_config.json")
    #expect(fetcher.isComplete(source, at: temp.url))
    #expect(WhisperKitFetcher.isComplete(source, at: temp.url))

    try FileManager.default.removeItem(at: temp.url.appending(path: "\(tokenizer)/config.json"))
    #expect(!fetcher.isComplete(source, at: temp.url), "no config.json")
    try write("{}", to: "\(tokenizer)/config.json")

    try FileManager.default.removeItem(
      at: temp.url.appending(
        path: "models/argmaxinc/whisperkit-coreml/\(variant)/MelSpectrogram.mlmodelc"))
    #expect(!fetcher.isComplete(source, at: temp.url), "no mel spectrogram")
  }

  /// A source that is not the entry's is no model the fetcher knows how to download.
  @Test func anUnknownSourceIsNeverComplete() async throws {
    let source = SDKSource(
      sdk: WhisperKitFetcher.sdk,
      pins: [.init(repo: "argmaxinc/unknown", revision: String(repeating: "a", count: 40))],
      weights: [], bytes: 1, folderExtension: "whisperkit")
    #expect(!WhisperKitFetcher().isComplete(source, at: temp.url))
    await #expect(throws: ModelInstallError.notDownloadable("argmaxinc/unknown")) {
      try await WhisperKitFetcher().fetch(source, into: temp.url) { _, _ in }
    }
  }

  /// Another SDK's transcription model, built here rather than taken from FluidAudioEngines,
  /// which this product does not link; and an entry with nothing to download.
  @Test func aParakeetIsNotAWhisper() {
    let parakeet = ModelEntry(
      id: "parakeet-tdt-0.6b-v3", step: .transcribe, displayName: "Parakeet TDT v3",
      summary: "Not a Whisper.",
      source: .sdk(
        SDKSource(
          sdk: "fluidaudio",
          pins: [
            .init(
              repo: "FluidInference/parakeet-tdt-0.6b-v3-coreml",
              revision: "7dd20fe6b1797d35f5e3307e8b1732d9a178edfe")
          ],
          weights: [], bytes: 1, folderExtension: "fluid")),
      license: .ccBy4)
    #expect(throws: WhisperKitEngineError.wrongModel("parakeet-tdt-0.6b-v3")) {
      try WhisperKitEngine(entry: parakeet, folder: temp.url)
    }
    let planned = ModelEntry(
      id: "planned", step: .transcribe, displayName: "Planned", summary: "Nothing yet.",
      source: .planned, license: .mit)
    #expect(throws: WhisperKitEngineError.wrongModel("planned")) {
      try WhisperKitEngine(entry: planned, folder: temp.url)
    }
  }

  /// The descriptor names the entry, so an output says which model made it.
  @Test func theDescriptorIsTheEntrys() throws {
    let engine = try WhisperKitEngine(entry: .whisperLargeV3Turbo, folder: temp.url)
    #expect(
      engine.descriptor
        == EngineDescriptor(
          engineID: "whisper-large-v3-turbo", modelID: "whisper-large-v3-turbo",
          displayName: "Whisper large-v3-turbo"))
  }

  /// An engine loads and never downloads: a folder without the model fails before WhisperKit
  /// is built, and stays as it was.
  @Test func whisperWithoutItsFilesThrows() async throws {
    let engine = try WhisperKitEngine(entry: .whisperLargeV3Turbo, folder: temp.url)
    await #expect(throws: WhisperKitEngineError.notInstalled("Whisper large-v3-turbo")) {
      try await engine.prepare()
    }
    #expect(try FileManager.default.contentsOfDirectory(atPath: temp.url.path).isEmpty)
  }

  @Test func noUserStringHasAnEmDashOrAnApp() {
    let entry = ModelEntry.whisperLargeV3Turbo
    let errors: [WhisperKitEngineError] = [
      .notLoaded, .wrongModel("parakeet-tdt-0.6b-v3"), .notInstalled("Whisper large-v3-turbo"),
      .unknownLanguage("zzz"),
    ]
    let texts =
      [entry.displayName, entry.summary, entry.attribution ?? ""]
      + errors.map { $0.errorDescription ?? "" }
    for text in texts {
      #expect(!text.isEmpty)
      for name in ["Pochette", "Pupitre", "Cadence", "—"] {
        #expect(!text.contains(name), "\(text) mentions \(name)")
      }
    }
  }
}

/// A scratch folder per test, removed when the test's value goes away. `@unchecked Sendable`:
/// it only ever holds an immutable `URL`.
final class TempDir: @unchecked Sendable {
  let url: URL
  init() {
    url = FileManager.default.temporaryDirectory
      .appending(path: "WhisperKitEnginesTests-\(UUID().uuidString)", directoryHint: .isDirectory)
    try! FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
  }
  deinit { try? FileManager.default.removeItem(at: url) }
}
