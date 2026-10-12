import Foundation
import Observation

/// What is installed, what is downloading, and which model each step uses. An app makes one
/// and shares it, because its Models pane and the flows that run models must agree on what is
/// on disk.
@Observable
@MainActor
public final class ModelStore {
  public enum InstallState: Equatable, Sendable {
    case notInstalled
    case downloading(received: Int64, total: Int64)
    case compiling
    case ready(URL)
    /// Installed and usable, but the registry now pins a newer revision.
    case outdated(URL)
    case failed(String)
  }

  public private(set) var states: [String: InstallState] = [:]
  /// The compiled model each downloaded entry can load right now. Kept apart from `states`,
  /// which tracks what an install is doing: while an outdated model updates, or after its
  /// update fails, the old folder is still on disk and still the one the step uses.
  private var installed: [String: URL] = [:]
  /// Why the last install of an entry failed, until the next one starts. For an installed
  /// model whose update failed, this is the only place the reason lives: its state goes back
  /// to `.outdated` so it stays usable and removable.
  private var errors: [String: String] = [:]
  /// The user's choice per step, mirrored from defaults so SwiftUI observes it.
  private var chosen: [ModelStep: String] = [:]
  /// The run the user can see and cancel, per id. Cleared the moment it is cancelled or
  /// uninstalled, not when it ends: a cancelled run keeps going until its next cancellation
  /// check, and while it was still listed here, Download after Cancel handed back the dying
  /// run and so did nothing.
  @ObservationIgnored private var tasks: [String: Task<Void, Never>] = [:]
  /// A cancelled run that has not finished unwinding, with its generation, so the next
  /// install of the same id waits for it rather than racing it. Removed by the run itself
  /// when it ends.
  @ObservationIgnored private var unwinding: [String: (generation: Int, task: Task<Void, Never>)] =
    [:]
  /// Bumped every time an id starts a new install or is uninstalled, so a cancelled
  /// install's progress and result are recognisably stale once superseded: `tasks[id]`
  /// alone only says "something is running for this id", not "this is the run that is
  /// reporting in", and a fresh install can start before the old one has unwound.
  @ObservationIgnored private var generations: [String: Int] = [:]
  @ObservationIgnored private let installer: ModelInstaller
  @ObservationIgnored private let registry: [ModelEntry]
  @ObservationIgnored private let defaultIDs: [ModelStep: String]
  @ObservationIgnored private let defaultsPrefix: String
  @ObservationIgnored private let defaults: UserDefaults
  @ObservationIgnored private let bundle: Bundle

  /// `registry` is the app's list: the models its Settings show. A folder for any other id is
  /// deleted at launch (in a shared folder, only when no app's claim lists it), so an app must
  /// keep every model it still offers in that list.
  /// `defaultsPrefix` names the app's defaults keys, for instance `pupitre.model`.
  public init(
    installer: ModelInstaller, registry: [ModelEntry], defaultIDs: [ModelStep: String],
    defaultsPrefix: String, defaults: UserDefaults = .standard, bundle: Bundle = .main
  ) {
    self.defaultsPrefix = defaultsPrefix
    self.installer = installer
    self.registry = registry
    self.defaultIDs = defaultIDs
    self.defaults = defaults
    self.bundle = bundle
    for step in ModelStep.allCases {
      chosen[step] = defaults.string(forKey: Self.activeKey(step, prefix: defaultsPrefix))
    }
    let locations = installer.locations
    if let sharing = locations.sharing {
      try? locations.createRoot()
      if let legacy = sharing.legacyRoot { ModelMigration.move(from: legacy, to: locations.root) }
    } else {
      Self.removeUnlistedModels(in: locations, keeping: registry)
    }
    for entry in registry where entry.huggingFace != nil {
      // In a shared folder only this app's: another's may be downloading now.
      for staging in locations.ownStagingFolders(for: entry.id) {
        try? FileManager.default.removeItem(at: staging)
      }
      let state = diskState(of: entry)
      states[entry.id] = state
      switch state {
      case .ready(let url), .outdated(let url): installed[entry.id] = url
      default: break
      }
    }
    // The claim names what this app now uses, so the sweep after it cannot take any of it.
    if writeClaim() { sweepShared() }
  }

  /// Deletes the folder of every model the registry no longer lists: a model dropped in an
  /// update would otherwise keep its hundreds of megabytes on disk with nothing to remove it
  /// from. A stored choice of such a model falls back like any unusable one.
  private static func removeUnlistedModels(
    in locations: ModelLocations, keeping registry: [ModelEntry]
  ) {
    let listed = Set(registry.filter { $0.huggingFace != nil }.map(\.id))
    let files = FileManager.default
    let children =
      (try? files.contentsOfDirectory(
        at: locations.root, includingPropertiesForKeys: [.isDirectoryKey])) ?? []
    for child in children where !listed.contains(child.lastPathComponent) {
      guard (try? child.resourceValues(forKeys: [.isDirectoryKey]))?.isDirectory == true else {
        continue
      }
      try? files.removeItem(at: child)
    }
  }

  /// Where the user's choice for `step` is kept: `<prefix>.<step>`. The prefix is the app's,
  /// kept forever, so a choice made in an earlier version is still found.
  public nonisolated static func activeKey(_ step: ModelStep, prefix: String) -> String {
    "\(prefix).\(step.rawValue)"
  }

  public func activeKey(_ step: ModelStep) -> String {
    Self.activeKey(step, prefix: defaultsPrefix)
  }

  public var locations: ModelLocations { installer.locations }

  // MARK: - State

  /// Nil for a planned entry: there is nothing to install.
  public func state(of entry: ModelEntry) -> InstallState? {
    switch entry.source {
    case .planned:
      return nil
    case .bundled(let resource):
      return bundle.url(forResource: resource, withExtension: "mlmodelc").map { .ready($0) }
        ?? .failed("\(entry.displayName) is missing from the app.")
    case .packaged(let url):
      return FileManager.default.fileExists(atPath: url.path(percentEncoded: false))
        ? .ready(url) : .failed("\(entry.displayName) is missing from the app.")
    case .huggingFace:
      return states[entry.id] ?? .notInstalled
    }
  }

  /// Why the last install of `entry` failed, or nil once a new one starts or it is removed.
  public func lastError(of entry: ModelEntry) -> String? {
    errors[entry.id]
  }

  /// Whether the step can load `entry` now, independent of any update in progress.
  public func isUsable(_ entry: ModelEntry) -> Bool {
    url(of: entry) != nil
  }

  private func url(of entry: ModelEntry) -> URL? {
    switch entry.source {
    case .planned:
      return nil
    case .bundled, .packaged:
      if case .ready(let url)? = state(of: entry) { return url }
      return nil
    case .huggingFace:
      return installed[entry.id]
    }
  }

  /// What an entry shows when nothing is running: ready, outdated or not installed, from
  /// what is usable rather than from the disk.
  private func restingState(of entry: ModelEntry) -> InstallState {
    guard let url = installed[entry.id], let source = entry.huggingFace else {
      return .notInstalled
    }
    return url == locations.installed(for: entry.id, source: source)
      ? .ready(url) : .outdated(url)
  }

  private func diskState(of entry: ModelEntry) -> InstallState {
    guard let source = entry.huggingFace else { return .notInstalled }
    let current = locations.installed(for: entry.id, source: source)
    if FileManager.default.fileExists(atPath: current.path(percentEncoded: false)) {
      return .ready(current)
    }
    let folder = locations.folder(for: entry.id)
    let children =
      (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil))
      ?? []
    // Rebuilt from `folder` (not the enumerated URL) so it matches byte-for-byte what
    // `locations.installed(for:source:)` would produce: `contentsOfDirectory` can hand back a
    // URL with `/var` resolved to `/private/var`, which otherwise compares unequal.
    let installedExtension = source.format.installedExtension
    if let older = children.first(where: { $0.pathExtension == installedExtension }) {
      return .outdated(folder.appending(path: older.lastPathComponent, directoryHint: .isDirectory))
    }
    return .notInstalled
  }

  // MARK: - Installing

  /// Starts (or returns the running) download of `entry`. The returned task finishes when the
  /// model is ready, failed or cancelled; it never throws.
  @discardableResult
  public func install(_ entry: ModelEntry) -> Task<Void, Never> {
    if let running = tasks[entry.id] { return running }
    guard let source = entry.huggingFace else { return Task {} }
    if case .ready? = state(of: entry) { return Task {} }
    let id = entry.id
    let step = entry.step
    let installer = self.installer
    let hadActive = activeID(for: step) != nil
    let generation = (generations[id] ?? 0) + 1
    generations[id] = generation
    errors[id] = nil
    states[id] = .downloading(received: 0, total: entry.totalBytes)
    // A cancelled run of this model may still be unwinding. Waiting for it, rather than
    // starting alongside it, means two runs never write the same model's folder at once, and
    // it is seldom long: the time the old run takes to reach its next cancellation check.
    let previous = unwinding[id]?.task
    let target = locations.installed(for: id, source: source)
    let task = Task { [weak self] in
      await previous?.value
      let result: Result<URL, any Error>
      do {
        try Task.checkCancellation()
        // The cancel can lose the race: the run it was meant to stop may have finished
        // installing this very revision while it unwound, and that is not worth downloading
        // again.
        if FileManager.default.fileExists(atPath: target.path(percentEncoded: false)) {
          result = .success(target)
        } else {
          let url = try await installer.install(entry) { [weak self] update in
            Task { @MainActor in self?.apply(update, to: id, generation: generation) }
          }
          result = .success(url)
        }
      } catch {
        result = .failure(error)
      }
      self?.finish(entry, result: result, activate: !hadActive, generation: generation)
      self?.unwound(id, generation: generation)
    }
    tasks[id] = task
    return task
  }

  /// Stops the download and shows the model as it was at once, rather than when the run gets
  /// round to stopping. The run is no longer the one `install` hands back, so Download right
  /// after Cancel starts afresh (once the cancelled run has unwound) instead of returning a
  /// run that is about to end.
  public func cancel(_ entry: ModelEntry) {
    guard abandon(entry.id) else { return }
    states[entry.id] = restingState(of: entry)
  }

  /// Cancels the visible run of `id` and parks it in `unwinding` for the next install to wait
  /// on. False when nothing was running.
  @discardableResult
  private func abandon(_ id: String) -> Bool {
    guard let running = tasks.removeValue(forKey: id) else { return false }
    running.cancel()
    unwinding[id] = (generations[id] ?? 0, running)
    return true
  }

  private func unwound(_ id: String, generation: Int) {
    if unwinding[id]?.generation == generation { unwinding[id] = nil }
  }

  /// Removes the model for every app. In a shared folder another app's download may be
  /// running inside it, so only what is not a staging folder goes, and the folder itself only
  /// when nothing is left.
  private func removeFolder(of entry: ModelEntry) {
    let files = FileManager.default
    let folder = locations.folder(for: entry.id)
    guard locations.sharing != nil else {
      try? files.removeItem(at: folder)
      return
    }
    let children =
      (try? files.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? []
    for child in children where !ModelLocations.isStaging(child) {
      try? files.removeItem(at: child)
    }
    let left = (try? files.contentsOfDirectory(atPath: folder.path(percentEncoded: false))) ?? []
    if left.isEmpty { try? files.removeItem(at: folder) }
  }

  public func uninstall(_ entry: ModelEntry) {
    guard entry.huggingFace != nil else { return }
    abandon(entry.id)
    // Invalidate any run still unwinding after cancellation, so its late progress or
    // result (which can arrive after a *new* install has already started) is ignored
    // instead of clobbering the reinstall.
    generations[entry.id, default: 0] += 1
    removeFolder(of: entry)
    installed[entry.id] = nil
    errors[entry.id] = nil
    states[entry.id] = .notInstalled
    writeClaim()
  }

  private func apply(_ update: InstallProgress, to id: String, generation: Int) {
    // Superseded, or cancelled and so no longer shown as downloading: a stale update.
    guard generations[id] == generation, tasks[id] != nil else { return }
    switch update {
    case .downloading(let received, let total):
      states[id] = .downloading(received: received, total: total)
    case .compiling:
      states[id] = .compiling
    }
  }

  private func finish(
    _ entry: ModelEntry, result: Result<URL, any Error>, activate: Bool, generation: Int
  ) {
    guard generations[entry.id] == generation else { return }  // superseded: a stale result
    tasks[entry.id] = nil
    switch result {
    case .success(let url):
      installed[entry.id] = url
      states[entry.id] = .ready(url)
      if activate { setActive(entry.id, for: entry.step) }
      // In a shared folder the installer left the older revisions: drop those no app runs,
      // but only once this app's claim is on disk, or its own revision could go too.
      if writeClaim(), locations.sharing != nil, let claims = ModelClaims.all(in: locations.root) {
        ModelClaims.prune(entry.id, in: locations.root, claims: Array(claims.values))
      }
    case .failure(let error) where error is CancellationError:
      states[entry.id] = restingState(of: entry)
    case .failure(let error):
      let message = error.localizedDescription
      errors[entry.id] = message
      // A failed update leaves the old model in place: it stays usable and removable, and
      // the message rides alongside instead of replacing it.
      states[entry.id] = installed[entry.id] == nil ? .failed(message) : restingState(of: entry)
    }
  }

  // MARK: - Sharing a folder with other apps

  /// Reads again from disk what another app sharing the folder may have changed: a model it
  /// installed shows ready, one it removed shows Download rather than failing to load. Apps
  /// call it when they become active and before a run. An entry with an install running is
  /// left alone, and so is a failure whose message still stands.
  public func refresh() {
    for entry in registry where entry.huggingFace != nil && tasks[entry.id] == nil {
      let state = diskState(of: entry)
      switch state {
      case .ready(let url), .outdated(let url): installed[entry.id] = url
      default: installed[entry.id] = nil
      }
      if case .failed? = states[entry.id], state == .notInstalled { continue }
      if states[entry.id] != state { states[entry.id] = state }
    }
    writeClaim()
  }

  /// The other apps sharing the folder that list `entry`, by name. Empty in a private folder.
  public func otherApps(using entry: ModelEntry) -> [String] {
    guard let sharing = locations.sharing, let claims = ModelClaims.all(in: locations.root)
    else { return [] }
    return claims.filter { $0.key != sharing.appID && $0.value.models[entry.id] != nil }
      .map(\.value.name).sorted()
  }

  /// What a Remove confirmation says when other apps use `entry`, or nil when none does and
  /// Remove can act at once.
  public func removalWarning(for entry: ModelEntry) -> String? {
    let names = otherApps(using: entry)
    guard !names.isEmpty else { return nil }
    let verb = names.count == 1 ? "uses" : "use"
    return "\(ListFormatter.localizedString(byJoining: names)) \(verb) this model too "
      + "and will have to download it again."
  }

  /// This app's claim: for every model it lists, the revision it pins and, while it runs an
  /// older one, that one too. Nothing in a private folder. False when the claim could not be
  /// written: the sweep and the prune then wait for a launch that can.
  @discardableResult
  private func writeClaim() -> Bool {
    guard let sharing = locations.sharing else { return true }
    var models: [String: [String]] = [:]
    for entry in registry {
      guard let source = entry.huggingFace else { continue }
      var names = [locations.installed(for: entry.id, source: source).lastPathComponent]
      if let url = installed[entry.id], !names.contains(url.lastPathComponent) {
        names.append(url.lastPathComponent)
      }
      models[entry.id] = names
    }
    do {
      try ModelClaims.write(
        ModelClaim(name: sharing.appName, models: models), appID: sharing.appID,
        in: locations.root)
      return true
    } catch {
      return false
    }
  }

  /// The launch sweep of a shared folder: whatever no app's claim names. Nothing when a claim
  /// cannot be read.
  private func sweepShared() {
    guard locations.sharing != nil, let claims = ModelClaims.all(in: locations.root) else {
      return
    }
    ModelClaims.sweep(locations.root, claims: Array(claims.values))
  }

  // MARK: - The active model per step

  /// The stored choice if it is usable; else the step's default if usable; else the first
  /// usable entry; else nil.
  public func activeID(for step: ModelStep) -> String? {
    let usable = registry.filter { $0.step == step && isUsable($0) }.map(\.id)
    if let choice = chosen[step], usable.contains(choice) { return choice }
    if let fallback = defaultIDs[step], usable.contains(fallback) { return fallback }
    return usable.first
  }

  public func setActive(_ id: String, for step: ModelStep) {
    guard let entry = registry.first(where: { $0.id == id && $0.step == step }),
      isUsable(entry)
    else { return }
    chosen[step] = id
    defaults.set(id, forKey: activeKey(step))
  }

  /// The installed model the step should load (a compiled Core ML model or a folder of MLX
  /// weights, as its entry's format says), or nil when the step has no usable model.
  public func installedURL(for step: ModelStep) -> URL? {
    guard let id = activeID(for: step), let entry = registry.first(where: { $0.id == id })
    else { return nil }
    return url(of: entry)
  }

  public func entry(id: String) -> ModelEntry? {
    registry.first { $0.id == id }
  }
}
