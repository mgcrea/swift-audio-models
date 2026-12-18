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
///
/// **Parakeet Ultra and v2 still go to the fallback**, and so through FluidAudio's downloader
/// and everything above that it takes from the environment. Only v3's files are listed
/// (`ParakeetFiles`): Ultra and v2 are other repositories, each with its own required bundles
/// and its own commit, and nobody has run `Scripts/list_hf_files.py` on them and checked the
/// list against what FluidAudio downloads for them, as the tests do for v3. Until then a list
/// guessed from v3's would install a folder FluidAudio's loader may refuse, or miss a file it
/// needs. Listing them is the script's command with their repository, commit and bundles.
///
/// A file already in the folder with its pinned size and SHA-256 is kept and not downloaded,
/// so installing into a folder that holds part of the model (FluidAudio's own, or an
/// interrupted install) fetches only what is missing or wrong; a wrong one is replaced. A
/// revision marker naming another commit is removed before anything is written, so a folder
/// half-way between two commits never claims either.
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
    let marker = directory.appending(path: Self.revisionMarker)
    if files.fileExists(atPath: marker.path(percentEncoded: false)),
      !FluidAudioFetcher.matchesRevision(at: directory, revision: pin.revision)
    {
      try files.removeItem(at: marker)
    }
    var done: Int64 = 0
    for file in layout.files {
      try Task.checkCancellation()
      guard let url = Self.url(of: file, at: pin) else {
        throw ModelInstallError.fileMismatch(path: file.path, repo: pin.repo)
      }
      let destination = directory.appending(path: file.path)
      if (try? file.verify(destination, repo: pin.repo)) != nil {
        done += file.bytes
        meter.report(Double(done) / Double(source.bytes))
        continue
      }
      let base = done
      let temporary: URL
      do {
        temporary = try await fetcher.fetch(url, expectedBytes: file.bytes) { received in
          meter.report(Double(base + min(received, file.bytes)) / Double(source.bytes))
        }
      } catch let error as HTTPStatusError where error.status == 404 {
        throw ModelInstallError.fileMismatch(path: file.path, repo: pin.repo)
      } catch is DownloadTooLarge {
        // More than the pinned size is not the pinned file; the fetcher stopped it there.
        throw ModelInstallError.fileMismatch(path: file.path, repo: pin.repo)
      }
      // Checked before it is moved in, so a file that is not the pinned one never sits in the
      // model's folder, where a completeness check would take it. One already there, which
      // did not match, is replaced.
      do {
        try file.verify(temporary, repo: pin.repo)
        try files.createDirectory(
          at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
        if files.fileExists(atPath: destination.path(percentEncoded: false)) {
          try files.removeItem(at: destination)
        }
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
