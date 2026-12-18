import AudioModels
import Foundation

/// Downloads Parakeet TDT v3 (both precisions) file by file, without FluidAudio's downloader,
/// and writes it in FluidAudio's layout, so `ParakeetEngine` and `FluidAudioFolder.isInstalled`
/// take it as they take what `FluidAudioFetcher` installs.
///
/// FluidAudio 0.18.4's downloader cannot be held to a pinned host: it takes its host from
/// `REGISTRY_URL` / `MODEL_REGISTRY_URL`, sends `HF_TOKEN` (and two other token variables) as
/// a bearer token, follows a `Link` header's next page wherever it points, and takes proxies
/// from the environment. This fetcher asks for each file of `ParakeetFiles`' list at
/// `https://huggingface.co/<repo>/resolve/<pinned commit>/<path>` through `HardenedFetcher` by
/// default (Hugging Face's hosts only, nothing of the user's sent), checks each by size and
/// SHA-256 as it lands, and makes no process-wide change: no revision overrides, no offline
/// switch, nothing read from the environment.
///
/// It is registered under `FluidAudioFetcher.sdk`, the key every FluidAudio entry names, so
/// an install already in the store stays where it is and stays ready:
///
///     ModelInstaller(locations: locations, sdkFetchers: [FluidAudioFetcher.sdk: ParakeetFileFetcher()])
///
/// Every other FluidAudio entry goes to `fallback`, when one is given (a `FluidAudioFetcher`
/// for an app that also installs the diarizers), and is not downloadable otherwise.
public struct ParakeetFileFetcher: SDKFetcher {
  /// One download: the folder FluidAudio names the model, and every file in it.
  struct Layout: Sendable {
    let folderName: String
    let files: [ModelFile]
  }

  private let fetcher: any FileFetcher
  private let fallback: (any SDKFetcher)?
  private let layouts: [SDKSource: Layout]

  public init(
    fetcher: any FileFetcher = HardenedFetcher.huggingFace, fallback: (any SDKFetcher)? = nil
  ) {
    self.init(fetcher: fetcher, fallback: fallback, layouts: Self.parakeetLayouts)
  }

  /// Test seam: layouts of placeholder files, whose hashes a test can make.
  init(fetcher: any FileFetcher, fallback: (any SDKFetcher)?, layouts: [SDKSource: Layout]) {
    self.fetcher = fetcher
    self.fallback = fallback
    self.layouts = layouts
  }

  /// Both v3 builds, keyed by their whole source, as `FluidAudioModel.of` matches them: they
  /// share a pin and differ in their encoder.
  static let parakeetLayouts: [SDKSource: Layout] = {
    var layouts: [SDKSource: Layout] = [:]
    for (entry, encoder) in [
      (ModelEntry.parakeetV3, ParakeetFiles.encoderFiles),
      (.parakeetV3Int4, ParakeetFiles.encoderInt4Files),
    ] {
      guard let source = entry.sdk, let model = FluidAudioModel.of(entry) else { continue }
      layouts[source] = Layout(
        folderName: model.folderName, files: ParakeetFiles.sharedFiles + encoder)
    }
    return layouts
  }()

  /// Every file the download writes for `entry`, at its path in the repository (the installed
  /// folder holds them under FluidAudio's folder name); nil for an entry this fetcher leaves
  /// to its fallback.
  public static func files(for entry: ModelEntry) -> [ModelFile]? {
    entry.sdk.flatMap { parakeetLayouts[$0]?.files }
  }

  /// The marker FluidAudio writes in a repository's folder before downloading a pinned commit
  /// (`ModelCache.prepareForDownload`): the commit and a newline. Written last here, once
  /// every file checks out, so FluidAudio itself, given this folder, takes it as current
  /// rather than deleting it to download again.
  static let revisionMarker = ".fluidaudio-revision"

  public func fetch(
    _ source: SDKSource, into folder: URL,
    progress: @escaping @Sendable (_ received: Int64, _ total: Int64) -> Void
  ) async throws {
    guard let layout = layouts[source] else {
      guard let fallback else { throw ModelInstallError.notDownloadable(source.pins[0].repo) }
      return try await fallback.fetch(source, into: folder, progress: progress)
    }
    let pin = source.pins[0]
    let directory = folder.appending(path: layout.folderName, directoryHint: .isDirectory)
    let files = FileManager.default
    let meter = ProgressMeter(total: source.bytes, report: progress)
    var done: Int64 = 0
    for file in layout.files {
      try Task.checkCancellation()
      guard let url = Self.url(of: file, at: pin) else {
        throw ModelInstallError.fileMismatch(path: file.path, repo: pin.repo)
      }
      let base = done
      let temporary: URL
      do {
        temporary = try await fetcher.fetch(url) { received in
          meter.report(Double(base + min(received, file.bytes)) / Double(source.bytes))
        }
      } catch let error as HTTPStatusError where error.status == 404 {
        throw ModelInstallError.fileMismatch(path: file.path, repo: pin.repo)
      }
      // Checked before it is moved in, so a file that is not the pinned one never sits in the
      // model's folder, where a completeness check would take it.
      let destination = directory.appending(path: file.path)
      do {
        try file.verify(temporary, repo: pin.repo)
        try files.createDirectory(
          at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
        try files.moveItem(at: temporary, to: destination)
      } catch {
        try? files.removeItem(at: temporary)
        throw error
      }
      done += file.bytes
      meter.report(Double(done) / Double(source.bytes))
    }
    try Data((pin.revision + "\n").utf8).write(
      to: directory.appending(path: Self.revisionMarker), options: .atomic)
    meter.finish()
  }

  /// `https://huggingface.co/<repo>/resolve/<revision>/<path>`, each path component escaped;
  /// nil for a path that would climb out of the model's folder.
  static func url(of file: ModelFile, at pin: SDKSource.Pin) -> URL? {
    let components = file.path.split(separator: "/", omittingEmptySubsequences: false)
    guard !components.contains(where: { $0.isEmpty || $0 == "." || $0 == ".." }),
      let path = file.path.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed)
    else { return nil }
    return URL(string: "https://huggingface.co/\(pin.repo)/resolve/\(pin.revision)/\(path)")
  }

  /// FluidAudio's own check, as `FluidAudioFetcher` makes it, for the builds this fetcher
  /// downloads; the fallback's for the rest.
  public func isComplete(_ source: SDKSource, at folder: URL) -> Bool {
    if layouts[source] != nil { return FluidAudioFetcher.isComplete(source, at: folder) }
    return fallback?.isComplete(source, at: folder) ?? false
  }
}
