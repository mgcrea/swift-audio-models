import Foundation

/// Where models live on disk. One folder per model id; inside it a `staging-<UUID>` folder
/// per download while it runs, and `<revision>.mlmodelc` (Core ML), `<revision>.mlx` (MLX
/// weights) or `<revision>.<folderExtension>` (an SDK's layout) once it is ready, so a newer
/// pinned revision never mixes with the files of an older one.
public struct ModelLocations: Sendable {
  /// What a folder shared by several apps needs to know about the app using it.
  public struct Sharing: Sendable, Equatable {
    /// Names this app's claim file and its staging folders: the bundle id.
    public let appID: String
    /// What another app's Remove confirmation calls this one.
    public let appName: String
    /// The app's private folder from before the models were shared, emptied into the shared
    /// root at launch. Nil when there was none.
    public let legacyRoot: URL?

    public init(appID: String, appName: String, legacyRoot: URL? = nil) {
      self.appID = appID
      self.appName = appName
      self.legacyRoot = legacyRoot
    }
  }

  public let root: URL
  /// Nil for a folder only this app uses, which behaves as it always has.
  public let sharing: Sharing?

  public init(root: URL, sharing: Sharing? = nil) {
    self.root = root
    self.sharing = sharing
  }

  /// `~/Library/Application Support/<app>/Models`, inside the app's sandbox container. `app`
  /// is a folder name the app keeps forever: changing it orphans every installed model.
  public static func applicationSupport(_ app: String) -> ModelLocations {
    ModelLocations(
      root: URL.applicationSupportDirectory.appending(
        path: "\(app)/Models", directoryHint: .isDirectory))
  }

  /// `<group container>/Models`, shared by every app in the group, taking over the models of
  /// `applicationSupport(legacyApp)` at launch. Without the group (an entitlement or profile
  /// missing: a provisioning mistake) it is `applicationSupport(legacyApp)`, so the app still
  /// works, and a Debug run stops on it.
  public static func appGroup(
    _ groupID: String, appName: String, migratingFrom legacyApp: String,
    bundle: Bundle = .main
  ) -> ModelLocations {
    let legacy = applicationSupport(legacyApp)
    let root = FileManager.default.containerURL(forSecurityApplicationGroupIdentifier: groupID)?
      .appending(path: "Models", directoryHint: .isDirectory)
    // On the Mac the URL comes back whether or not the app is entitled to it: creating the
    // folder is what tells.
    guard let root,
      (try? FileManager.default.createDirectory(at: root, withIntermediateDirectories: true))
        != nil
    else {
      assertionFailure("No container for \(groupID): is it in the entitlements and profile?")
      return legacy
    }
    return ModelLocations(
      root: root,
      sharing: Sharing(
        appID: bundle.bundleIdentifier ?? appName, appName: appName, legacyRoot: legacy.root))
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
  /// In a shared folder the name carries the app, so each app's launch sweep finds its own.
  public func staging(for id: String, run: UUID) -> URL {
    let name =
      sharing.map { "\(Self.stagingPrefix)-\($0.appID)-\(run.uuidString)" }
      ?? "\(Self.stagingPrefix)-\(run.uuidString)"
    return folder(for: id).appending(path: name, directoryHint: .isDirectory)
  }

  /// Every staging folder of a model, whichever run made it, including the single `staging`
  /// folder earlier versions used. What the launch sweep removes: nothing is downloading
  /// then, so any of them is a download the app quit in the middle of.
  public func stagingFolders(for id: String) -> [URL] {
    let children = try? FileManager.default.contentsOfDirectory(
      at: folder(for: id), includingPropertiesForKeys: nil)
    return (children ?? []).filter(Self.isStaging)
  }

  /// The staging folders this app's launch sweep may remove: every one in a private folder;
  /// in a shared one only those named after this app, as another's may be downloading now.
  public func ownStagingFolders(for id: String) -> [URL] {
    guard let sharing else { return stagingFolders(for: id) }
    let prefix = "\(Self.stagingPrefix)-\(sharing.appID)-"
    return stagingFolders(for: id).filter { $0.lastPathComponent.hasPrefix(prefix) }
  }

  /// The folders directly inside `url`, none when it does not exist.
  static func directories(in url: URL) -> [URL] {
    let children =
      (try? FileManager.default.contentsOfDirectory(
        at: url, includingPropertiesForKeys: [.isDirectoryKey])) ?? []
    return children.filter {
      (try? $0.resourceValues(forKeys: [.isDirectoryKey]))?.isDirectory == true
    }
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

  /// Where `entry` lives once ready, whichever way it is downloaded; nil for one that is not.
  public func installed(for entry: ModelEntry) -> URL? {
    switch entry.source {
    case .huggingFace(let source):
      installed(for: entry.id, source: source)
    case .sdk(let source):
      folder(for: entry.id).appending(path: source.folderName, directoryHint: .isDirectory)
    case .bundled, .packaged, .planned:
      nil
    }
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
