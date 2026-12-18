import AudioModels
import FluidAudio
import Foundation

/// Has FluidAudio download one of its models, at the entry's pinned commit, into the folder the
/// installer stages. The folder is a models root to FluidAudio: each model lands in it under
/// FluidAudio's own folder name, with the markers its loaders read, so the engines load it from
/// there without a download.
///
/// **Pinning the commit is all this controls.** FluidAudio's own downloader (0.18.4, read
/// 2026-12-18) still takes its host from `REGISTRY_URL` / `MODEL_REGISTRY_URL`, sends `HF_TOKEN`,
/// `HUGGING_FACE_HUB_TOKEN` or `HUGGINGFACEHUB_API_TOKEN` as a bearer header when the process
/// environment has one (`HFClient.authorizedRequest`), follows a `Link` header's next page to
/// whatever URL it names (`HFClient.nextPageURL`), and takes proxies from `https_proxy` /
/// `http_proxy`. An app launched from a shell inherits all of these. Armada clears them by
/// changing process-wide state (`unsetenv`, `ModelHub.offlineMode`), which races other loads.
/// `ParakeetFileFetcher` downloads Parakeet v3 without it, through `HardenedFetcher`, and
/// hands every other entry to this one when given it as its fallback.
public struct FluidAudioFetcher: SDKFetcher {
  /// The key an app registers this fetcher under, and every FluidAudio entry's `SDKSource.sdk`.
  public static let sdk = "fluidaudio"

  /// FluidAudio's overrides are one unguarded dictionary for the whole process; fetchers made
  /// on several threads at once take turns writing it.
  private static let pinning = NSLock()

  /// Pins every FluidAudio repository to its entry's commit, for the whole process: FluidAudio
  /// downloads from `main` otherwise, where the files can change under a shipped app. Overrides
  /// the app set for other repositories are kept.
  ///
  /// Writes only a pin that is not there yet. FluidAudio reads the overrides without a lock on
  /// every hub load, so a write while another model loads is a data race; once the first
  /// fetcher has pinned them, making another writes nothing.
  public init() {
    Self.pinning.withLock {
      for pin in FluidAudioModel.entries.flatMap({ $0.sdk?.pins ?? [] })
      where ModelRegistry.revisionOverrides[pin.repo] != pin.revision {
        ModelRegistry.revisionOverrides[pin.repo] = pin.revision
      }
    }
  }

  /// Cadence's install, into `folder` rather than a models root of the app's. Each loader is
  /// the SDK's only entry point that downloads exactly this model and writes the markers
  /// `isComplete` reads; the diarizers' also load the models, which are discarded here.
  public func fetch(
    _ source: SDKSource, into folder: URL,
    progress: @escaping @Sendable (_ received: Int64, _ total: Int64) -> Void
  ) async throws {
    guard let model = FluidAudioModel.of(source) else {
      throw ModelInstallError.notDownloadable(source.pins[0].repo)
    }
    let meter = ProgressMeter(total: source.bytes, report: progress)
    let weight = model.downloadPhaseWeight
    let handler: ProgressHandler = { report in
      if let fraction = Self.downloadFraction(report, weight: weight) { meter.report(fraction) }
    }
    switch model {
    case .asr(let version, let precision):
      // The ASR loader takes the model's own folder, which must carry FluidAudio's name: it
      // looks for the files beside it, in the folder of that name.
      try await AsrModels.download(
        to: folder.appending(path: model.folderName, directoryHint: .isDirectory),
        version: version, encoderPrecision: precision, progressHandler: handler)
    case .pyannote:
      // Takes the models root and appends the repository's folder itself.
      _ = try await OfflineDiarizerModels.load(from: folder, progressHandler: handler)
    case .nemotron(let config):
      _ = try await Nemotron3Models.loadFromHuggingFace(
        config: config, cacheDirectory: folder, progressHandler: handler)
    case .vad:
      // Takes the models root, like pyannote's, and downloads without loading. `VadManager`'s
      // own loader would put the folder under a `Models` subfolder of the one it is given.
      try await ModelHub.download(.vad, to: folder, progressHandler: handler)
    }
    try Task.checkCancellation()
    meter.finish()
  }

  /// How much of the download a FluidAudio report says is done, or nil for a report about
  /// anything else. FluidAudio's fraction is of its whole operation, compiling included, and
  /// its download phase takes `weight` of it: half for a repository load, where compiling the
  /// models takes the other half, all of it for Nemotron's subdirectory download. Read raw, a
  /// repository's download would end at half the bar, then fill the rest compiling models
  /// whose bytes are already on disk. Compiling reports nothing here; `finish()` closes the
  /// bar once the loader returns.
  static func downloadFraction(_ report: DownloadProgress, weight: Double) -> Double? {
    guard case .downloading = report.phase, weight > 0 else { return nil }
    return min(report.fractionCompleted / weight, 1)
  }

  /// Cadence's `isInstalled`, at `folder`: what each loader needs to run without downloading
  /// again, markers included, since a loader that finds a marker wrong deletes the folder and
  /// downloads it again inside the first transcription, with no progress shown.
  public func isComplete(_ source: SDKSource, at folder: URL) -> Bool {
    Self.isComplete(source, at: folder)
  }

  /// The same, without a fetcher: making one writes FluidAudio's overrides, which an engine
  /// checking its folder must not do while another engine loads.
  static func isComplete(_ source: SDKSource, at folder: URL) -> Bool {
    guard let model = FluidAudioModel.of(source) else { return false }
    let directory = folder.appending(path: model.folderName, directoryHint: .isDirectory)
    switch model {
    case .asr(let version, let precision):
      return AsrModels.modelsExist(at: directory, version: version, encoderPrecision: precision)
    case .pyannote:
      // FluidAudio's list, which has `plda-parameters.json` beside the four compiled models:
      // the loader reads it last, after compiling them all.
      return Self.repositoryIsComplete(
        at: directory, revision: source.pins[0].revision,
        required: ModelNames.OfflineDiarizer.requiredModels)
    case .vad:
      // The one compiled model `VadManager` loads.
      return Self.repositoryIsComplete(
        at: directory, revision: source.pins[0].revision,
        required: ModelNames.VAD.requiredModels)
    case .nemotron(let config):
      return Self.nemotronIsCurrent(at: directory, config: config)
    }
  }

  /// Whether a repository FluidAudio downloads whole is in `directory`, from `revision`, with
  /// every file of `required`. A compiled model counts once its `coremldata.bin` is there, as
  /// in FluidAudio's own check for an interrupted download: a bare folder passes for one whose
  /// weights stopped halfway.
  static func repositoryIsComplete(at directory: URL, revision: String, required: Set<String>)
    -> Bool
  {
    matchesRevision(at: directory, revision: revision)
      && required.allSatisfy { name in
        let path = directory.appending(path: name)
        let file = name.hasSuffix(".mlmodelc") ? path.appending(path: "coremldata.bin") : path
        return FileManager.default.fileExists(atPath: file.path)
      }
  }

  /// Whether the folder was filled from `revision`. This mirrors FluidAudio's internal
  /// `ModelCache.matchesRevision`, marker name included: its loader deletes and downloads
  /// again a folder of a pinned repository whose marker is missing or names another commit.
  static func matchesRevision(at directory: URL, revision: String) -> Bool {
    let marker = directory.appending(path: ".fluidaudio-revision")
    guard let data = try? Data(contentsOf: marker) else { return revision == "main" }
    let stored = String(decoding: data, as: UTF8.self)
      .trimmingCharacters(in: .whitespacesAndNewlines)
    return stored == revision
  }

  /// The preset's bundle, the assets it reads, and the weights marker. The marker is the one
  /// that matters: FluidAudio writes it last, once a download is complete, and its loader
  /// deletes the whole folder when the marker is missing or names another checkpoint.
  static func nemotronIsCurrent(at directory: URL, config: Nemotron3Config) -> Bool {
    let files = FileManager.default
    let marker = directory.appending(path: ModelNames.Nemotron3.weightsVersionFile)
    let stored = (try? String(contentsOf: marker, encoding: .utf8))?
      .trimmingCharacters(in: .whitespacesAndNewlines)
    guard stored == ModelNames.Nemotron3.weightsVersion else { return false }
    let bundle = directory.appending(path: "\(config.hubSubdirectory)/\(config.modelFileName)")
    var assets = [ModelNames.Nemotron3.silenceEmbeddingFile]
    if config.splitGraph { assets.append(ModelNames.Nemotron3.preEncodeProjectionFile) }
    return files.fileExists(atPath: bundle.appending(path: "coremldata.bin").path)
      && assets.allSatisfy { files.fileExists(atPath: directory.appending(path: $0).path) }
  }
}
