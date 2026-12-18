import AudioModels
import FluidAudio
import Foundation

/// A folder in FluidAudio's own layout that other tools read: no staging, no claims, no sweep.
/// The installer's managed root is the package's to tidy; this folder is the user's, so nothing
/// here moves, claims or deletes anything but the one model asked for.
public enum FluidAudioFolder {
  /// Downloads the entry straight into `folder`, where FluidAudio's loaders and CLI find it.
  ///
  /// Parakeet v3, both precisions, through `ParakeetFileFetcher` and `HardenedFetcher`: every
  /// file checked by size and SHA-256, those already there with the pinned bytes kept, any
  /// other replaced. Every other entry (Parakeet Ultra and v2, the diarizers, the VAD) through
  /// FluidAudio's own downloader, complete or `.incomplete` with no weights check, since the
  /// folder may hold files FluidAudio wrote on another release, which the pinned hashes would
  /// call wrong.
  public static func install(
    _ entry: ModelEntry, into folder: URL,
    progress: @escaping @Sendable (InstallProgress) -> Void
  ) async throws {
    try await install(entry, into: folder, fetcher: fetcher(), progress: progress)
  }

  /// The fetcher `install` uses: Parakeet v3 file by file through `files`, the rest handed to
  /// `fallback`, FluidAudio's downloader unless a test gives another.
  static func fetcher(
    files: any FileFetcher = HardenedFetcher.huggingFace, fallback: (any SDKFetcher)? = nil
  ) -> ParakeetFileFetcher {
    ParakeetFileFetcher(fetcher: files, fallback: fallback ?? FluidAudioFetcher())
  }

  /// The same, with the fetcher given: a test's stand-in for the network. The error names the
  /// model as the managed installer's does, so a user reads one name for it everywhere.
  static func install(
    _ entry: ModelEntry, into folder: URL, fetcher: any SDKFetcher,
    progress: @escaping @Sendable (InstallProgress) -> Void
  ) async throws {
    guard let source = entry.sdk, FluidAudioModel.of(entry) != nil else {
      throw ModelInstallError.notDownloadable(entry.id)
    }
    try await fetcher.fetch(source, into: folder) { received, total in
      progress(.downloading(received: received, total: total))
    }
    guard fetcher.isComplete(source, at: folder) else {
      throw ModelInstallError.incomplete(entry.displayName)
    }
  }

  public static func isInstalled(_ entry: ModelEntry, in folder: URL) -> Bool {
    guard let source = entry.sdk, FluidAudioModel.of(entry) != nil else { return false }
    return FluidAudioFetcher.isComplete(source, at: folder)
  }

  /// `root`, when FluidAudio's folder there holds `entry` exactly as pinned: complete, and every
  /// file its loader reads of the size and SHA-256 the entry pins. Nil otherwise, and for an
  /// entry that is not FluidAudio's. Hand the root to the engine
  /// (`ParakeetEngine(entry:folder:)`), which loads it without downloading.
  ///
  /// For a folder no installer checked, such as `~/Library/Application Support/FluidAudio/Models`,
  /// where other FluidAudio tools put their models. It only reads: nothing in `root` is
  /// written, moved or deleted, whatever it holds. FluidAudio's own revision marker is not
  /// required, since a copy downloaded before FluidAudio wrote one is as good when its files
  /// match.
  ///
  /// For Parakeet v3, the files checked are every file of its `.mlmodelc` folders and its
  /// vocabulary (`ParakeetFileFetcher.files(for:)`), not the root's `config.json`, which its
  /// loader never reads and which a copy from an earlier commit holds as `{}`. For the other
  /// entries, their pinned weights. The first check of a 480 MB model takes seconds; `cache`
  /// remembers each hash by the file's path, size, modification date, inode and status-change
  /// date, so a check with the files unchanged reads their attributes alone. Run it off the
  /// main thread.
  public static func verifiedRoot(
    for entry: ModelEntry, in root: URL, cache: inout FileHashCache
  ) -> URL? {
    verifiedRoot(for: entry, in: root) { try cache.sha256(of: $0) }
  }

  /// The same, with the hashing given: a test counts it, or breaks it.
  static func verifiedRoot(
    for entry: ModelEntry, in root: URL, sha256: (URL) throws -> String
  ) -> URL? {
    guard let checked = checkedFiles(for: entry, in: root), isInstalled(entry, in: root),
      matches(checked, sha256: sha256)
    else { return nil }
    return root
  }

  /// Whether every file is there with its pinned size and SHA-256. Every size is read before
  /// anything is hashed, so a copy with a file missing or cut short costs no hashing, and the
  /// first hash that differs ends the check.
  static func matches(_ checked: [(URL, ModelFile)], sha256: (URL) throws -> String) -> Bool {
    let sized = checked.allSatisfy { url, file in
      (try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize).map(Int64.init) == file.bytes
    }
    return sized && checked.allSatisfy { url, file in (try? sha256(url)) == file.sha256 }
  }

  /// What `verifiedRoot` checks, each file at its place under `root`.
  static func checkedFiles(for entry: ModelEntry, in root: URL) -> [(URL, ModelFile)]? {
    guard let source = entry.sdk, let model = FluidAudioModel.of(entry) else { return nil }
    guard let listed = ParakeetFileFetcher.files(for: entry) else {
      return source.weights.map { (root.appending(path: $0.path), $0) }
    }
    let directory = root.appending(path: model.folderName, directoryHint: .isDirectory)
    return listed.filter { $0.path.contains("/") || $0.path == ModelNames.ASR.vocabularyFile }
      .map { (directory.appending(path: $0.path), $0) }
  }

  /// Bytes the model's folder holds, or nil when there is none. Both v3 precisions share one
  /// folder, so each reports all of it.
  public static func installedBytes(_ entry: ModelEntry, in folder: URL) -> Int64? {
    modelFolder(for: entry, in: folder).flatMap(directorySize)
  }

  /// Deletes the model's folder and nothing else in `folder`. Removing either v3 precision
  /// takes the other with it, since FluidAudio keeps them together.
  public static func remove(_ entry: ModelEntry, from folder: URL) {
    guard let directory = modelFolder(for: entry, in: folder) else { return }
    try? FileManager.default.removeItem(at: directory)
  }

  /// `folder/<FluidAudio's name for the model>`; nil for an entry that is not FluidAudio's.
  public static func modelFolder(for entry: ModelEntry, in folder: URL) -> URL? {
    FluidAudioModel.of(entry).map {
      folder.appending(path: $0.folderName, directoryHint: .isDirectory)
    }
  }

  /// Recursive size of regular files. A compiled model is a bundle directory, so the top-level
  /// item's own size would be a few hundred bytes.
  private static func directorySize(_ url: URL) -> Int64? {
    let files = FileManager.default
    guard files.fileExists(atPath: url.path),
      let walk = files.enumerator(
        at: url, includingPropertiesForKeys: [.fileSizeKey, .isRegularFileKey])
    else { return nil }
    var total: Int64 = 0
    for case let item as URL in walk {
      let values = try? item.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey])
      if values?.isRegularFile == true { total += Int64(values?.fileSize ?? 0) }
    }
    return total
  }
}
