# Shared model storage

`Sources/AudioModels/ModelStorageResolver.swift` gives Cadence, Filiation, Pochette and Pupitre
one way to answer three questions:

- where the app's managed models live (the shared app group, or a private fallback),
- which model each step loads, from the managed folder or from Hugging Face's cache,
- what the Models pane can say Remove would free.

The API is additive and uses only AudioModels' public API as of 0.8.2. An app can copy the file
into its own target before a release ships it: outside a Swift package (`SWIFT_PACKAGE` unset,
as in an Xcode app target) the file imports `AudioModels` itself. A Swift package of the app's
that copies it has to add `import AudioModels` by hand. Its types are marked `nonisolated` or
`@MainActor` explicitly, so it builds in a target with MainActor default isolation too. Once
the app links a release that ships the file, delete the copy.

## API

### `ModelStorageResolver.resolve(...) -> ResolvedModelStorage`

```swift
let storage = ModelStorageResolver.resolve(
  groupID: "group.io.mgcrea.audio-models", appName: "Pupitre", privateFolder: "Pupitre")
storage.locations   // ModelLocations to hand to ModelInstaller
storage.kind        // .shared(groupID:) | .privateFallback(groupID:) | .privateOnly
storage.isShared
```

It does what `ModelLocations.appGroup` does: it uses `<group container>/Models` when the
container can be created, and otherwise `Application Support/<privateFolder>/Models`. The
difference is that it reports which one it took and doesn't stop a Debug run with
`assertionFailure`, so the app can show "not shared" when the entitlement or profile is
missing.

- `migratesPrivateFolder` (default `true`) sets `Sharing.legacyRoot`, which makes the store
  empty the private folder into the group at launch. Pass `false` when that folder isn't in
  AudioModels' layout. Never give it Cadence's FluidAudio folder: the move would sweep it.
- `applicationSupport:` and `container:` exist so tests can inject their own folders.

### `HuggingFaceCacheScan`

- `folders(for: [ModelEntry], under: URL) -> [String: URL]` returns each entry that the cache
  holds whole, mapped to the folder an engine loads. The verification is
  `HuggingFaceCache.folder(for:)`: every pinned file at its size, with a SHA-256 hash or an LFS
  blob name. Only MLX entries from Hugging Face are ever found. Call it off the main actor.
- `hubRoot(for:)` accepts the folder the person picked, whether that is `…/huggingface` or
  `…/huggingface/hub`.

### `ModelDiskUsage` and `ModelDiskReport`

```swift
let report = ModelDiskUsage.report(for: registry, in: storage.locations)
report.removableBytes       // [entry id: bytes], each installed revision, staging excluded
report.totalRemovableBytes  // the Models pane footer
report.stagingBytes         // downloads running now or abandoned, never shown as removable
ModelDiskUsage.removableBytes(of: entry, in: locations)
```

It counts only the folders of the listed entries. `ModelLocations.diskUsage()` counts the
whole root, so in the shared group that number includes the other apps' models and the
claims. Hugging Face's cache is never counted: the app can't remove anything from it.

### `ResolvedModel`

The fields are `entry`, `url` and `source`, where `source` is one of:

- `.managed`: the pinned revision in the managed folder, or a model bundled with the app.
- `.huggingFaceCache`: read in place from the cache and never written.
- `.managedOutdated`: an older revision in the managed folder.

### `ModelResolver` (`@Observable @MainActor`)

```swift
let resolver = ModelResolver(
  store: store, registry: registry, defaultIDs: defaultIDs,
  defaultsPrefix: "pupitre.model", cacheBookmarkKey: "pupitre.huggingFaceCache")

resolver.activeID(for: .speak)        // replaces store.activeID(for:)
resolver.active(for: .speak)          // ResolvedModel?
resolver.activeURL(for: .speak)       // replaces store.installedURL(for:)
resolver.setActive(id, for: .speak)   // -> Bool; replaces store.setActive
resolver.resolution(of: entry)        // best source, or nil
resolver.resolutions(of: entry)       // every source, best first
resolver.isUsable(entry)
await resolver.setCacheRoot(url)      // grant (nil forgets) and scan
await resolver.rescanCache()
await resolver.refresh()              // store.refresh() + rescan
await resolver.diskReport()
resolver.cacheRoot, resolver.cacheFolders, resolver.isScanningCache
```

The order for one entry is: the managed copy at the pinned revision, then the cache copy
(which holds the pinned files exactly), then an older managed revision.

The order for a step is the store's: the stored choice if it's usable, then the step's
default, then the first usable entry in registry order. The choice is kept under the store's
own key (`<prefix>.<step>`), so a choice the person made before this resolver existed still
counts. Choosing a model the store holds goes through `store.setActive`. Choosing a model only
the cache holds writes the key directly, because the store refuses a model it doesn't have.

The cache grant is stored as a bookmark under `cacheBookmarkKey`. On the Mac it is read-only
and security-scoped, with a plain bookmark as the fallback. The resolver restores it and scans
at init. The security scope stays open for as long as the resolver exists, which is meant to be
the app's lifetime. The open panel stays in the app.

## Migration per app

Filiation, Pochette and Pupitre use the resolver through a mirrored copy of this file, until a
release ships it. Cadence hasn't been changed.

### Pochette and Pupitre (done, uncommitted)

- `ModelRegistry.storage` is `ModelStorageResolver.resolve(groupID:appName:privateFolder:)`, and
  `ModelStore.shared` uses its `locations`. Settings › Models adds a line to its footer when the
  app fell back to its private folder.
- "Disk space used" is now `ModelDiskUsage.report(for: ModelRegistry.all, in:)`
  `.totalRemovableBytes`: only the app's own models, without the other apps' or staging.
- Both lock old releases: Pochette 0.6.3 (`upToNextMinor` from 0.6.1), Pupitre 0.4.0 (from
  0.4.0). Their copy is a partial mirror, `Models/ModelStorageResolver.swift`, with only the
  storage and disk-usage halves, which build against 0.4 onwards. It measures every listed
  entry, since `isDownloaded` is newer than 0.4.
- They don't use `ModelResolver` or a cache grant. Their only download, Demucs, is pinned to
  `mgcrea/pupitre-models`, which no one's Hugging Face cache holds, and Parakeet is an SDK
  model. Model selection stays with `ModelStore`.
- When they move to a release that ships the resolver (a cross-minor bump for both), delete
  the mirror.

### Filiation (`Filiation/Narration/*`)

- `ModelStore.narration` still uses `.applicationSupport("Filiation")`, which is private,
  although `Filiation.entitlements` already has the group. Switch to
  `resolve(groupID: "group.io.mgcrea.audio-models", appName: "Filiation", privateFolder: "Filiation")`.
  That moves its Qwen3-TTS models into the group at the first launch and lets the other apps
  see them. In a shared folder `NarrationModels.all` must list every model Filiation still
  offers: anything it drops is swept once no app claims it.
- Replace `HuggingFaceCacheGrant` with a
  `ModelResolver(cacheBookmarkKey: "filiation.narration.huggingFaceCache")`. The key and the
  bookmark kind are the same, so an existing grant survives. Keep `choose()`'s `NSOpenPanel`
  and call `setCacheRoot(panel.url)` from it. `copies(of:under:)` becomes
  `HuggingFaceCacheScan.folders(for:under:)`.
- `NarrationService.modelFolder` (`store.installedURL(for: .speak) ?? cache.folder`) becomes
  `resolver.activeURL(for: .speak)`, so the person's choice now applies to cache copies too.
- In `NarrationPane`, replace `locations.diskUsage()` with the report. Rows for a model whose
  `resolution(of:)?.source == .huggingFaceCache` and that has nothing managed should show no
  Remove button.

### Cadence (`CadenceModelLocations.swift`, `CadenceShared/Storage/EngineStore.swift`, `ModelStorageLocation.swift`)

- Replace `CadenceModelLocations.shared()` with
  `resolve(groupID: groupID, appName: "Cadence", privateFolder: "Cadence", migratesPrivateFolder: false)`.
  Today it passes `migratingFrom: "Cadence"`, which names a folder Cadence never wrote, so the
  behaviour doesn't change. `false` states the intent. `LegacyModelAdoption` stays as it is.
- `EngineStore` sits on top of `ModelStore` with a FluidAudio user folder (`ModelStorage.location`)
  that this resolver doesn't model. So adopt the parts and keep its own selection:
  `HuggingFaceCacheScan` in place of `probe(_:inHubCache:)`, and `ModelDiskUsage` for
  `bytesOnDisk`, which already counts only Cadence's entries.
- The `ModelStorage.hubCache` bookmark handling could move to `ModelResolver` later. That only
  makes sense once `EngineStore` stops being its own model selection.

## Limitations

- When the store installs a model while it has nothing usable for that step, it activates that
  model and writes the shared key. If the person had chosen a model only the cache holds, that
  choice is replaced. Fixing it needs a hook in `ModelStore`, which can't be done from this
  file.
- `ModelStore.activeID(for:)` and `installedURL(for:)` still can't see the cache. Every call
  site that should follow a cache choice has to switch to the resolver.
- While an update downloads, the store doesn't expose the usable old revision for each entry,
  so `ModelResolver` finds it on disk. That is one directory listing on the main actor, and
  only in that state.
- Cache verification is `HuggingFaceCache`'s: files over 64 MB are trusted by their LFS blob
  name and not hashed.
- Byte counts use logical file sizes (`fileSizeKey`), like `ModelLocations.diskUsage()`, not
  allocated sizes.
- `.privateFallback` doesn't assert. The app has to surface it, or check `isShared` in a Debug
  build.
