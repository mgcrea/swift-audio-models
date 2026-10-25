import AudioModels
import Foundation

/// A folder in FluidAudio's own layout that other tools read: no staging, no claims, no sweep.
/// The installer's managed root is the package's to tidy; this folder is the user's, so nothing
/// here moves, claims or deletes anything but the one model asked for.
public enum FluidAudioFolder {
  /// Downloads the entry straight into `folder`, where FluidAudio's loaders and CLI find it.
  /// Complete or `.incomplete`, with no weights check: the folder may hold files FluidAudio
  /// wrote on another release, which the pinned hashes would call wrong.
  public static func install(
    _ entry: ModelEntry, into folder: URL,
    progress: @escaping @Sendable (InstallProgress) -> Void
  ) async throws {
    try await install(entry, into: folder, fetcher: FluidAudioFetcher(), progress: progress)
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
    return FluidAudioFetcher().isComplete(source, at: folder)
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
