import Foundation

/// Moves an app's models from its private folder into the shared one, once.
enum ModelMigration {
  /// Moves each installed revision under `legacy` to the same place under `root`, deleting
  /// those `root` already has, then deletes `legacy`. Both are in the user's Library, so a
  /// move is a rename. A move that fails leaves `legacy` for the next launch to try again:
  /// nothing is deleted that was neither moved nor already in `root`. Staging folders are
  /// abandoned downloads and go with `legacy`; a model the app no longer lists is moved, and
  /// the claims sweep deletes it.
  static func move(from legacy: URL, to root: URL) {
    let files = FileManager.default
    guard files.fileExists(atPath: legacy.path(percentEncoded: false)) else { return }
    var complete = true
    for folder in ModelLocations.directories(in: legacy) {
      let children =
        (try? files.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? []
      for child in children where !ModelLocations.isStaging(child) {
        let destination =
          root.appending(path: folder.lastPathComponent, directoryHint: .isDirectory)
          .appending(path: child.lastPathComponent, directoryHint: .isDirectory)
        if files.fileExists(atPath: destination.path(percentEncoded: false)) {
          try? files.removeItem(at: child)
          continue
        }
        do {
          try files.createDirectory(
            at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
          try files.moveItem(at: child, to: destination)
        } catch {
          complete = false
        }
      }
    }
    if complete { try? files.removeItem(at: legacy) }
  }
}
