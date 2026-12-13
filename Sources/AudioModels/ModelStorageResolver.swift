import Foundation
import Observation

// Shared storage resolution for the audio-model apps (Cadence, Filiation, Pochette, Pupitre).
//
// Built on AudioModels' public API only (as of 0.8.2), so an app can copy this one file into
// its own target ahead of a release: outside this package `SWIFT_PACKAGE` is unset and the file
// imports AudioModels itself. A Swift package of the app's that copies it must add
// `import AudioModels` by hand. Delete the copy once the app links a release that ships it.
#if !SWIFT_PACKAGE
  import AudioModels
#endif

// MARK: - Where the managed models live

/// The managed models folder an app ended up with, and whether other apps share it.
public nonisolated struct ResolvedModelStorage: Sendable {
  public enum Kind: Sendable, Equatable {
    /// `<group container>/Models`, shared with every app in the group.
    case shared(groupID: String)
    /// The group was asked for but is not available (entitlement or profile missing), so the
    /// app's private folder is used: it works, but nothing is shared.
    case privateFallback(groupID: String)
    /// No group was asked for.
    case privateOnly
  }

  public let locations: ModelLocations
  public let kind: Kind

  public var isShared: Bool {
    if case .shared = kind { return true }
    return false
  }

  public init(locations: ModelLocations, kind: Kind) {
    self.locations = locations
    self.kind = kind
  }
}

/// Resolves an app's managed models folder: the app group's when it is available, else the
/// app's private `Application Support/<privateFolder>/Models`.
///
/// What `ModelLocations.appGroup` does, but it says which one it took instead of stopping a
/// Debug run on the fallback, so an app can show "not shared" and a test can exercise both.
public nonisolated enum ModelStorageResolver {
  /// - Parameters:
  ///   - groupID: The app group, `group.io.mgcrea.audio-models` for the four apps. Nil for a
  ///     private folder only.
  ///   - appName: What another app's Remove confirmation calls this one.
  ///   - privateFolder: The folder under Application Support used when the group is not, kept
  ///     forever: renaming it orphans every model in it.
  ///   - migratesPrivateFolder: Whether the store empties the private folder into the group
  ///     at launch. False when that folder is not in AudioModels' layout (Cadence's
  ///     FluidAudio folder must never be given here: the move would sweep it).
  ///   - bundle: Names the app's claim and staging folders by its bundle id.
  ///   - applicationSupport: Where the private folder lives; for tests.
  ///   - container: The group container lookup; for tests.
  public static func resolve(
    groupID: String?, appName: String, privateFolder: String,
    migratesPrivateFolder: Bool = true, bundle: Bundle = .main,
    applicationSupport: URL = .applicationSupportDirectory,
    container: (String) -> URL? = {
      FileManager.default.containerURL(forSecurityApplicationGroupIdentifier: $0)
    }
  ) -> ResolvedModelStorage {
    let privateRoot = applicationSupport.appending(
      path: "\(privateFolder)/Models", directoryHint: .isDirectory)
    guard let groupID else {
      return ResolvedModelStorage(locations: ModelLocations(root: privateRoot), kind: .privateOnly)
    }
    // On the Mac the URL comes back whether or not the app is entitled to it: creating the
    // folder is what tells.
    guard
      let root = container(groupID)?.appending(path: "Models", directoryHint: .isDirectory),
      (try? FileManager.default.createDirectory(at: root, withIntermediateDirectories: true))
        != nil
    else {
      return ResolvedModelStorage(
        locations: ModelLocations(root: privateRoot), kind: .privateFallback(groupID: groupID))
    }
    let sharing = ModelLocations.Sharing(
      appID: bundle.bundleIdentifier ?? appName, appName: appName,
      legacyRoot: migratesPrivateFolder ? privateRoot : nil)
    return ResolvedModelStorage(
      locations: ModelLocations(root: root, sharing: sharing), kind: .shared(groupID: groupID))
  }
}

// MARK: - Hugging Face's cache, per model

/// The models of a list that Hugging Face's cache holds whole, verified by `HuggingFaceCache`
/// (every pinned file, at its size and hash). Read only: nothing here writes the cache.
public nonisolated enum HuggingFaceCacheScan {
  /// The hub folder for a folder the person picked: `url` itself, or its `hub` child when they
  /// picked `~/.cache/huggingface`.
  public static func hubRoot(for url: URL) -> URL {
    let hub = url.appending(path: "hub", directoryHint: .isDirectory)
    return FileManager.default.fileExists(atPath: hub.path(percentEncoded: false)) ? hub : url
  }

  /// The folder an engine loads for each entry the cache under `url` holds, by entry id.
  /// Entries that are not MLX models from Hugging Face are never found. May hash small files:
  /// call it off the main actor.
  public static func folders(for entries: [ModelEntry], under url: URL) -> [String: URL] {
    let cache = HuggingFaceCache(root: hubRoot(for: url))
    var found: [String: URL] = [:]
    for entry in entries where found[entry.id] == nil {
      if let folder = cache.folder(for: entry) { found[entry.id] = folder }
    }
    return found
  }
}

// MARK: - Disk usage

/// What the app's models hold in the managed folder, and what Remove would free.
public nonisolated struct ModelDiskReport: Sendable, Equatable {
  /// Bytes Remove would free, per entry id: every installed revision, staging excluded. Only
  /// entries with something on disk.
  public let removableBytes: [String: Int64]
  /// Bytes in staging folders: downloads running now (in a shared folder, possibly another
  /// app's) or abandoned ones the next launch sweeps. Not removable from a Models pane.
  public let stagingBytes: Int64

  public var totalRemovableBytes: Int64 { removableBytes.values.reduce(0, +) }

  public init(removableBytes: [String: Int64], stagingBytes: Int64) {
    self.removableBytes = removableBytes
    self.stagingBytes = stagingBytes
  }
}

/// Measures the managed folder per entry. Unlike `ModelLocations.diskUsage()`, which counts
/// the whole root (other apps' models in a shared folder, staging, claims), this counts only
/// the listed entries, splits staging out, and never counts Hugging Face's cache: those files
/// are not the app's to remove.
public nonisolated enum ModelDiskUsage {
  public static func report(for entries: [ModelEntry], in locations: ModelLocations)
    -> ModelDiskReport
  {
    var removable: [String: Int64] = [:]
    var staging: Int64 = 0
    var seen = Set<String>()
    for entry in entries where entry.isDownloaded && seen.insert(entry.id).inserted {
      let split = measure(entry.id, in: locations)
      if split.removable > 0 { removable[entry.id] = split.removable }
      staging += split.staging
    }
    return ModelDiskReport(removableBytes: removable, stagingBytes: staging)
  }

  /// What removing `entry` frees: its folder but for staging folders.
  public static func removableBytes(of entry: ModelEntry, in locations: ModelLocations) -> Int64 {
    guard entry.isDownloaded else { return 0 }
    return measure(entry.id, in: locations).removable
  }

  private static func measure(_ id: String, in locations: ModelLocations) -> (
    removable: Int64, staging: Int64
  ) {
    let stagingNames = Set(locations.stagingFolders(for: id).map(\.lastPathComponent))
    let children =
      (try? FileManager.default.contentsOfDirectory(
        at: locations.folder(for: id), includingPropertiesForKeys: nil)) ?? []
    var removable: Int64 = 0
    var staging: Int64 = 0
    for child in children {
      let bytes = size(of: child)
      if stagingNames.contains(child.lastPathComponent) {
        staging += bytes
      } else {
        removable += bytes
      }
    }
    return (removable, staging)
  }

  /// Regular files under `url` (or `url` itself), symlinks not followed.
  static func size(of url: URL) -> Int64 {
    let keys: Set<URLResourceKey> = [.fileSizeKey, .isRegularFileKey]
    if let values = try? url.resourceValues(forKeys: keys), values.isRegularFile == true {
      return Int64(values.fileSize ?? 0)
    }
    guard
      let walker = FileManager.default.enumerator(
        at: url, includingPropertiesForKeys: Array(keys))
    else { return 0 }
    var total: Int64 = 0
    for case let item as URL in walker {
      let values = try? item.resourceValues(forKeys: keys)
      if values?.isRegularFile == true { total += Int64(values?.fileSize ?? 0) }
    }
    return total
  }
}

// MARK: - Which model a step loads, across both

/// A model an engine can load now, and where it comes from.
public nonisolated struct ResolvedModel: Sendable, Equatable {
  public enum Source: Sendable, Equatable {
    /// In the managed folder at the pinned revision, or bundled with the app.
    case managed
    /// Read in place from Hugging Face's cache, verified against the pinned files.
    case huggingFaceCache
    /// In the managed folder at an older revision than the registry pins.
    case managedOutdated
  }

  public let entry: ModelEntry
  public let url: URL
  public let source: Source

  public init(entry: ModelEntry, url: URL, source: Source) {
    self.entry = entry
    self.url = url
    self.source = source
  }
}

/// The models an app can load, from its `ModelStore` (managed, shared or private) and from
/// Hugging Face's cache when the person granted it, and the one each step loads.
///
/// For one entry the managed copy at the pinned revision wins, then the cache's (which holds
/// the pinned files exactly), then an older managed revision. The choice per step is the
/// store's own defaults key (`<prefix>.<step>`), so a choice made before this existed is kept;
/// it may name a model only the cache holds, which `ModelStore.activeID` alone cannot see.
/// The order is the store's: the stored choice if usable, else the step's default, else the
/// first usable entry in registry order.
///
/// The cache folder is kept as a read-only bookmark under `cacheBookmarkKey` (security-scoped
/// on the Mac, whose scope stays open while the resolver lives) and restored at init.
@Observable
@MainActor
public final class ModelResolver {
  public let store: ModelStore
  /// The granted cache folder, while it is open.
  public private(set) var cacheRoot: URL?
  /// Each entry the cache holds whole, with the folder an engine loads, by id.
  public private(set) var cacheFolders: [String: URL] = [:]
  public private(set) var isScanningCache = false
  /// Bumped on every choice, so views reading `activeID` redraw: defaults are not observed.
  private var selectionRevision = 0

  @ObservationIgnored private let registry: [ModelEntry]
  @ObservationIgnored private let defaultIDs: [ModelStep: String]
  @ObservationIgnored private let defaultsPrefix: String
  @ObservationIgnored private let defaults: UserDefaults
  @ObservationIgnored private let cacheBookmarkKey: String?
  @ObservationIgnored private var scanGeneration = 0
  @ObservationIgnored private var scanTask: Task<Void, Never>?
  @ObservationIgnored private var isAccessingCacheScope = false

  /// `registry`, `defaultIDs`, `defaultsPrefix` and `defaults` are the ones `store` was made
  /// with. `cacheBookmarkKey` is where the cache grant is kept; nil keeps none.
  public init(
    store: ModelStore, registry: [ModelEntry], defaultIDs: [ModelStep: String],
    defaultsPrefix: String, defaults: UserDefaults = .standard, cacheBookmarkKey: String? = nil
  ) {
    self.store = store
    self.registry = registry
    self.defaultIDs = defaultIDs
    self.defaultsPrefix = defaultsPrefix
    self.defaults = defaults
    self.cacheBookmarkKey = cacheBookmarkKey
    if let url = restoreBookmark() {
      open(url)
      startScan()
    }
  }

  // MARK: Per entry

  /// Where `entry` loads from now, the best source first; nil when nowhere.
  public func resolution(of entry: ModelEntry) -> ResolvedModel? {
    resolutions(of: entry).first
  }

  /// Every source `entry` can load from now, best first.
  public func resolutions(of entry: ModelEntry) -> [ResolvedModel] {
    var found: [ResolvedModel] = []
    let managed = managedResolution(of: entry)
    if let managed, managed.source == .managed { found.append(managed) }
    if let folder = cacheFolders[entry.id] {
      found.append(ResolvedModel(entry: entry, url: folder, source: .huggingFaceCache))
    }
    if let managed, managed.source == .managedOutdated { found.append(managed) }
    return found
  }

  public func isUsable(_ entry: ModelEntry) -> Bool {
    store.isUsable(entry) || cacheFolders[entry.id] != nil
  }

  /// The store's copy, which `ModelStore` does not hand out per entry: from its state, or
  /// while an update runs (the old revision is still usable) from the disk.
  private func managedResolution(of entry: ModelEntry) -> ResolvedModel? {
    guard store.isUsable(entry) else { return nil }
    switch store.state(of: entry) {
    case .ready(let url)?: return ResolvedModel(entry: entry, url: url, source: .managed)
    case .outdated(let url)?:
      return ResolvedModel(entry: entry, url: url, source: .managedOutdated)
    default: break
    }
    let locations = store.locations
    if let pinned = locations.installed(for: entry),
      FileManager.default.fileExists(atPath: pinned.path(percentEncoded: false))
    {
      return ResolvedModel(entry: entry, url: pinned, source: .managed)
    }
    guard let ext = entry.installedExtension else { return nil }
    let folder = locations.folder(for: entry.id)
    let names =
      (try? FileManager.default.contentsOfDirectory(atPath: folder.path(percentEncoded: false)))
      ?? []
    guard let older = names.sorted().first(where: { $0.hasSuffix(".\(ext)") }) else { return nil }
    return ResolvedModel(
      entry: entry, url: folder.appending(path: older, directoryHint: .isDirectory),
      source: .managedOutdated)
  }

  // MARK: Per step

  public func activeID(for step: ModelStep) -> String? {
    _ = selectionRevision
    let usable = registry.filter { $0.step == step && isUsable($0) }.map(\.id)
    if let choice = defaults.string(forKey: ModelStore.activeKey(step, prefix: defaultsPrefix)),
      usable.contains(choice)
    {
      return choice
    }
    if let fallback = defaultIDs[step], usable.contains(fallback) { return fallback }
    return usable.first
  }

  /// The model `step` loads, and from where; nil when it has none.
  public func active(for step: ModelStep) -> ResolvedModel? {
    guard let id = activeID(for: step), let entry = registry.first(where: { $0.id == id })
    else { return nil }
    return resolution(of: entry)
  }

  /// The folder `step` loads: what `ModelStore.installedURL(for:)` was, across both.
  public func activeURL(for step: ModelStep) -> URL? {
    active(for: step)?.url
  }

  /// Makes `id` the step's choice. False, changing nothing, when the registry does not list
  /// it for `step` or it is usable from neither source.
  @discardableResult
  public func setActive(_ id: String, for step: ModelStep) -> Bool {
    guard let entry = registry.first(where: { $0.id == id && $0.step == step }),
      isUsable(entry)
    else { return false }
    if store.isUsable(entry) {
      store.setActive(id, for: step)
    } else {
      // The store refuses a model it does not hold; the key is the same one it reads.
      defaults.set(id, forKey: ModelStore.activeKey(step, prefix: defaultsPrefix))
    }
    selectionRevision += 1
    return true
  }

  // MARK: Hugging Face's cache

  /// Grants (or, with nil, forgets) the cache folder, keeps it under `cacheBookmarkKey` and
  /// scans it. A model already loaded from the old folder stays loaded until its engine goes.
  public func setCacheRoot(_ url: URL?) async {
    close()
    // Never return a URL from a previous grant while the new folder is being scanned.
    cacheFolders = [:]
    if let cacheBookmarkKey { defaults.removeObject(forKey: cacheBookmarkKey) }
    guard let url else {
      await rescanCache()
      return
    }
    if let cacheBookmarkKey, let data = Self.bookmark(for: url) {
      defaults.set(data, forKey: cacheBookmarkKey)
    }
    open(url)
    await rescanCache()
  }

  /// Looks at the cache again: a download finished there since shows up, a deleted one goes.
  /// Returns once the newest scan, this one or one started while it ran, has landed.
  public func rescanCache() async {
    var current = startScan()
    await current.value
    while let latest = scanTask, latest != current {
      current = latest
      await current.value
    }
  }

  @discardableResult
  private func startScan() -> Task<Void, Never> {
    scanGeneration += 1
    let generation = scanGeneration
    let root = cacheRoot
    let entries = registry
    isScanningCache = root != nil
    let task = Task { [weak self] in
      let found =
        if let root {
          await Task.detached { HuggingFaceCacheScan.folders(for: entries, under: root) }.value
        } else {
          [String: URL]()
        }
      guard let self, generation == self.scanGeneration else { return }
      self.cacheFolders = found
      self.isScanningCache = false
    }
    scanTask = task
    return task
  }

  /// Reads both again: what another app did to the shared folder, and the cache.
  public func refresh() async {
    store.refresh()
    await rescanCache()
  }

  /// What the listed models hold in the managed folder, measured off the main actor.
  public func diskReport() async -> ModelDiskReport {
    let entries = registry
    let locations = store.locations
    return await Task.detached { ModelDiskUsage.report(for: entries, in: locations) }.value
  }

  // MARK: Private

  private func open(_ url: URL) {
    // A plain path (unsandboxed, tests) has no scope to open; that is fine.
    isAccessingCacheScope = url.startAccessingSecurityScopedResource()
    cacheRoot = url
  }

  private func close() {
    if isAccessingCacheScope { cacheRoot?.stopAccessingSecurityScopedResource() }
    isAccessingCacheScope = false
    cacheRoot = nil
  }

  private func restoreBookmark() -> URL? {
    guard let cacheBookmarkKey, let data = defaults.data(forKey: cacheBookmarkKey) else {
      return nil
    }
    var stale = false
    #if os(macOS)
      let scoped = try? URL(
        resolvingBookmarkData: data, options: [.withSecurityScope], relativeTo: nil,
        bookmarkDataIsStale: &stale)
    #else
      let scoped: URL? = nil
    #endif
    guard
      let url = scoped
        ?? (try? URL(resolvingBookmarkData: data, relativeTo: nil, bookmarkDataIsStale: &stale))
    else {
      defaults.removeObject(forKey: cacheBookmarkKey)
      return nil
    }
    if stale, let fresh = Self.bookmark(for: url) { defaults.set(fresh, forKey: cacheBookmarkKey) }
    return url
  }

  /// A read-only security-scoped bookmark on the Mac, else (or when that fails, as for a path
  /// the app never got through a panel) a plain one.
  private static func bookmark(for url: URL) -> Data? {
    #if os(macOS)
      if let data = try? url.bookmarkData(
        options: [.withSecurityScope, .securityScopeAllowOnlyReadAccess],
        includingResourceValuesForKeys: nil, relativeTo: nil)
      {
        return data
      }
    #endif
    return try? url.bookmarkData(options: [], includingResourceValuesForKeys: nil, relativeTo: nil)
  }
}
