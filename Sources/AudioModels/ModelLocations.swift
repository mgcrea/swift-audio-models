import Foundation

/// Where models live on disk. One folder per model id; inside it a `staging-<UUID>` folder
/// per download while it runs, and `<revision>.mlmodelc` (Core ML) or `<revision>.mlx` (MLX
/// weights) once it is ready, so a newer pinned revision never mixes with the files of an
/// older one.
public struct ModelLocations: Sendable {
  public let root: URL

  public init(root: URL) {
    self.root = root
  }

  /// `~/Library/Application Support/<app>/Models`, inside the app's sandbox container. `app`
  /// is a folder name the app keeps forever: changing it orphans every installed model.
  public static func applicationSupport(_ app: String) -> ModelLocations {
    ModelLocations(
      root: URL.applicationSupportDirectory.appending(
        path: "\(app)/Models", directoryHint: .isDirectory))
  }

  /// Creates the root if needed and keeps it out of backups: every model in it can be
  /// downloaded again, so it has no business in Time Machine or iCloud. The exclusion is
  /// best-effort; failing to set it is no reason to refuse a download.
  func createRoot() throws {
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    var values = URLResourceValues()
    values.isExcludedFromBackup = true
    var url = root
    try? url.setResourceValues(values)
  }

  public func folder(for id: String) -> URL {
    root.appending(path: id, directoryHint: .isDirectory)
  }

  /// The staging folder of one download. Per run rather than per model: a cancelled run
  /// cleans up after itself once it unwinds, which can be after the next run of the same
  /// model has started, and with one shared folder that cleanup deleted the new run's files.
  public func staging(for id: String, run: UUID) -> URL {
    folder(for: id).appending(
      path: "\(Self.stagingPrefix)-\(run.uuidString)", directoryHint: .isDirectory)
  }

  /// Every staging folder of a model, whichever run made it, including the single `staging`
  /// folder earlier versions used. What the launch sweep removes: nothing is downloading
  /// then, so any of them is a download the app quit in the middle of.
  public func stagingFolders(for id: String) -> [URL] {
    let children = try? FileManager.default.contentsOfDirectory(
      at: folder(for: id), includingPropertiesForKeys: nil)
    return (children ?? []).filter(Self.isStaging)
  }

  static let stagingPrefix = "staging"

  static func isStaging(_ url: URL) -> Bool {
    let name = url.lastPathComponent
    return name == stagingPrefix || name.hasPrefix("\(stagingPrefix)-")
  }

  public func installed(for id: String, revision: String, format: ModelFormat = .coreML) -> URL {
    folder(for: id).appending(
      path: "\(revision).\(format.installedExtension)", directoryHint: .isDirectory)
  }

  /// Where `source`, installed as model `id`, lives once ready.
  public func installed(for id: String, source: HuggingFaceSource) -> URL {
    installed(for: id, revision: source.revision, format: source.format)
  }

  /// Bytes on disk under the root, for the Models pane's footer.
  public func diskUsage() -> Int64 {
    guard
      let walker = FileManager.default.enumerator(
        at: root, includingPropertiesForKeys: [.fileSizeKey, .isRegularFileKey])
    else { return 0 }
    var total: Int64 = 0
    for case let url as URL in walker {
      let values = try? url.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey])
      if values?.isRegularFile == true { total += Int64(values?.fileSize ?? 0) }
    }
    return total
  }
}
