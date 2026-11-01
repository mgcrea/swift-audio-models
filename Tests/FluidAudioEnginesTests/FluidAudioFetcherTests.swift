import AudioModels
import FluidAudio
import Foundation
import Testing

@testable import FluidAudioEngines

/// What the fetcher decides without the network: the commits FluidAudio downloads from, and
/// whether a folder holds everything its loaders need. Every folder here is a temporary one
/// with placeholder files.
@Suite("FluidAudio fetcher")
struct FluidAudioFetcherTests {
  let temp = TempDir()
  let fetcher = FluidAudioFetcher()

  private func write(_ text: String = "x", to path: String) throws {
    let url = temp.url.appending(path: path)
    try FileManager.default.createDirectory(
      at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
    try Data(text.utf8).write(to: url)
  }

  private func remove(_ path: String) throws {
    try FileManager.default.removeItem(at: temp.url.appending(path: path))
  }

  /// FluidAudio downloads most repositories from `main`. The overrides make every one of
  /// ours come from the commit its entry pins, which is the commit its weights were hashed at.
  @Test func makingAFetcherPinsEveryRepo() throws {
    let overrides = ModelRegistry.revisionOverrides
    for entry in FluidAudioModel.entries {
      for pin in try #require(entry.sdk).pins {
        #expect(overrides[pin.repo] == pin.revision, "\(pin.repo)")
      }
    }
    #expect(FluidAudioModel.entries.count == 7)
  }

  /// An engine loads pyannote without making a fetcher, so with no override set when no
  /// install ran in the process. FluidAudio's loader then checks the folder's marker against
  /// its own default revision for the repository, which must be the commit the entry pins, or
  /// it would delete the installed folder and download it again.
  @Test func pyannotesPinIsFluidAudiosOwnRevision() throws {
    let pin = try #require(ModelEntry.pyannoteDiarizer.sdk?.pins.first)
    #expect(pin.repo == Repo.diarizer.remotePath)
    #expect(pin.revision == Repo.diarizer.revision)
  }

  /// The diarizer's loader reads the four compiled models and the PLDA parameters, and,
  /// as its repository is pinned, deletes and downloads again a folder whose revision marker
  /// names another commit. Either would happen inside the first transcription.
  @Test func pyannoteIsCompleteOnlyWithEveryFileAndItsMarker() throws {
    let source = try #require(ModelEntry.pyannoteDiarizer.sdk)
    let folder = "speaker-diarization"
    for name in [
      "Segmentation.mlmodelc", "FBank.mlmodelc", "Embedding.mlmodelc", "PldaRho.mlmodelc",
    ] {
      try write(to: "\(folder)/\(name)/coremldata.bin")
    }
    try write(source.pins[0].revision + "\n", to: "\(folder)/.fluidaudio-revision")
    #expect(!fetcher.isComplete(source, at: temp.url), "no PLDA parameters")

    try write("{}", to: "\(folder)/plda-parameters.json")
    #expect(fetcher.isComplete(source, at: temp.url))

    try write(String(repeating: "0", count: 40) + "\n", to: "\(folder)/.fluidaudio-revision")
    #expect(!fetcher.isComplete(source, at: temp.url), "a marker naming another commit")

    try remove("\(folder)/.fluidaudio-revision")
    #expect(!fetcher.isComplete(source, at: temp.url), "no marker")

    // An interrupted download leaves a compiled model's folder without its `coremldata.bin`.
    try write(source.pins[0].revision + "\n", to: "\(folder)/.fluidaudio-revision")
    #expect(fetcher.isComplete(source, at: temp.url))
    try remove("\(folder)/Embedding.mlmodelc/coremldata.bin")
    try write(to: "\(folder)/Embedding.mlmodelc/weights/weight.bin.partial")
    #expect(!fetcher.isComplete(source, at: temp.url), "a compiled model without coremldata.bin")
  }

  /// Nemotron's loader deletes the whole folder unless the weights marker names the
  /// checkpoint this release of FluidAudio expects, so files without it are not complete.
  @Test func nemotronIsCompleteOnlyWithItsPresetAndTheWeightsMarker() throws {
    let source = try #require(ModelEntry.nemotron3Diarizer.sdk)
    guard case .nemotron(let config) = try #require(FluidAudioModel.of(.nemotron3Diarizer))
    else {
      Issue.record("Nemotron is not a Nemotron model")
      return
    }
    let folder = "nemotron-3-diarization"
    let bundle = "\(folder)/\(config.hubSubdirectory)/\(config.modelFileName)"
    try write(to: "\(folder)/\(ModelNames.Nemotron3.silenceEmbeddingFile)")
    try write(to: "\(bundle)/coremldata.bin")
    #expect(!fetcher.isComplete(source, at: temp.url), "no weights marker")

    let marker = "\(folder)/\(ModelNames.Nemotron3.weightsVersionFile)"
    try write("preview\n", to: marker)
    #expect(!fetcher.isComplete(source, at: temp.url), "a marker naming another checkpoint")

    try write(ModelNames.Nemotron3.weightsVersion + "\n", to: marker)
    #expect(fetcher.isComplete(source, at: temp.url))

    // Another preset's bundle does not count: each is a different model.
    try remove(bundle)
    try write(to: "\(folder)/monolithic/Nemotron3Diarizer_offline.mlmodelc/coremldata.bin")
    #expect(!fetcher.isComplete(source, at: temp.url))
  }

  /// The VAD's one compiled model, and the marker of the commit it came from: FluidAudio's own
  /// loader would delete and download again a folder whose marker names another one.
  @Test func vadIsCompleteOnlyWithItsModelAndMarker() throws {
    let source = try #require(ModelEntry.sileroVad.sdk)
    let model = "silero-vad/\(ModelNames.VAD.sileroVadFile)"
    try write(to: "\(model)/coremldata.bin")
    #expect(!fetcher.isComplete(source, at: temp.url), "no marker")

    try write(source.pins[0].revision + "\n", to: "silero-vad/.fluidaudio-revision")
    #expect(fetcher.isComplete(source, at: temp.url))

    try write(String(repeating: "0", count: 40) + "\n", to: "silero-vad/.fluidaudio-revision")
    #expect(!fetcher.isComplete(source, at: temp.url), "a marker naming another commit")

    try write(source.pins[0].revision + "\n", to: "silero-vad/.fluidaudio-revision")
    try remove("\(model)/coremldata.bin")
    #expect(!fetcher.isComplete(source, at: temp.url), "a compiled model without coremldata.bin")
  }

  /// Built from a folder without the model, the VAD refuses rather than download it.
  @Test func theVadRefusesAFolderWithoutTheModel() async throws {
    await #expect(throws: FluidAudioEngineError.notInstalled("Silero VAD")) {
      _ = try await SileroVad.manager(from: temp.url, threshold: 0.5)
    }
  }

  /// A source that is none of the entries is no model the fetcher knows how to load.
  @Test func anUnknownSourceIsNeverComplete() async throws {
    let source = SDKSource(
      sdk: FluidAudioFetcher.sdk,
      pins: [.init(repo: "FluidInference/unknown", revision: String(repeating: "a", count: 40))],
      weights: [], bytes: 1, folderExtension: "fluid")
    #expect(!fetcher.isComplete(source, at: temp.url))
    await #expect(throws: ModelInstallError.notDownloadable("FluidInference/unknown")) {
      try await fetcher.fetch(source, into: temp.url) { _, _ in }
    }
  }

  /// FluidAudio reports a fraction per call, and one install makes several calls that each
  /// start again from zero. The installer shows what the fetcher reports, so it is bytes of
  /// the whole download, out of the entry's total, and never goes back.
  @Test func progressIsBytesOfTheWholeDownloadAndNeverGoesBack() {
    let reports = Reports()
    let meter = ProgressMeter(total: 1000) { reports.append($0, $1) }
    for fraction in [0, 0.25, 0.5, 0.1, 0.75, 2, -1] { meter.report(fraction) }
    meter.finish()
    #expect(reports.all.map(\.0) == [0, 250, 500, 500, 750, 1000, 1000, 1000])
    #expect(reports.all.allSatisfy { $0.1 == 1000 })
  }

  /// A repository load spends FluidAudio's first half downloading and its second compiling.
  /// Read raw, the bar would stop at half the bytes and fill the rest while nothing downloads.
  @Test func onlyTheDownloadPhaseCountsAndFillsTheWholeBar() {
    func at(_ fraction: Double, _ phase: DownloadPhase) -> Double? {
      FluidAudioFetcher.downloadFraction(
        DownloadProgress(fractionCompleted: fraction, phase: phase), weight: 0.5)
    }
    #expect(at(0, .listing) == nil)
    #expect(at(0.25, .downloading(completedFiles: 1, totalFiles: 4)) == 0.5)
    #expect(at(0.5, .downloading(completedFiles: 4, totalFiles: 4)) == 1)
    #expect(at(0.75, .compiling(modelName: "Encoder.mlmodelc")) == nil)
    #expect(at(1, .compiling(modelName: "")) == nil)
    // The cached fast path of a later call in the same install: the download phase is done.
    #expect(at(0.5, .downloading(completedFiles: 0, totalFiles: 0)) == 1)
    // Nemotron's subdirectory download has no compile phase: its fraction is the download's.
    let nemotron = DownloadProgress(
      fractionCompleted: 0.4, phase: .downloading(completedFiles: 1, totalFiles: 3))
    #expect(FluidAudioFetcher.downloadFraction(nemotron, weight: 1) == 0.4)
  }

  /// Each loader's weight is the one it hands FluidAudio's `ProgressReporter`: a repository
  /// load (`ModelHub.loadModels`) for Parakeet and pyannote, a subdirectory download for
  /// Nemotron.
  @Test func eachModelsDownloadPhaseWeightIsItsLoaders() throws {
    for entry in FluidAudioModel.entries {
      let model = try #require(FluidAudioModel.of(entry))
      let expected = entry.id == ModelEntry.nemotron3Diarizer.id ? 1.0 : 0.5
      #expect(model.downloadPhaseWeight == expected, "\(entry.id)")
    }
  }

  /// One Parakeet install as FluidAudio reports it: the first of its four `loadModels` calls
  /// downloads every model and compiles one, the other three find the files and compile.
  @Test func aParakeetInstallsReportsReachTheWholeDownloadOnce() {
    let reports = Reports()
    let meter = ProgressMeter(total: 1000) { reports.append($0, $1) }
    let sequence: [(Double, DownloadPhase)] = [
      (0, .listing), (0.1, .downloading(completedFiles: 1, totalFiles: 8)),
      (0.5, .downloading(completedFiles: 8, totalFiles: 8)), (0.5, .compiling(modelName: "a")),
      (1, .compiling(modelName: "")), (0.5, .downloading(completedFiles: 0, totalFiles: 0)),
      (0.5, .compiling(modelName: "b")), (1, .compiling(modelName: "")),
    ]
    for (fraction, phase) in sequence {
      let report = DownloadProgress(fractionCompleted: fraction, phase: phase)
      if let share = FluidAudioFetcher.downloadFraction(report, weight: 0.5) {
        meter.report(share)
      }
    }
    #expect(reports.all.map(\.0) == [200, 1000, 1000])
  }
}

/// A scratch folder per test, removed when the test's value goes away. `@unchecked Sendable`:
/// it only ever holds an immutable `URL`.
final class TempDir: @unchecked Sendable {
  let url: URL
  init() {
    url = FileManager.default.temporaryDirectory
      .appending(path: "FluidAudioEnginesTests-\(UUID().uuidString)", directoryHint: .isDirectory)
    try! FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
  }
  deinit { try? FileManager.default.removeItem(at: url) }
}

/// Collects progress reports from any thread.
final class Reports: @unchecked Sendable {
  private let lock = NSLock()
  private var items: [(Int64, Int64)] = []
  func append(_ received: Int64, _ total: Int64) {
    lock.withLock { items.append((received, total)) }
  }
  var all: [(Int64, Int64)] { lock.withLock { items } }
}
