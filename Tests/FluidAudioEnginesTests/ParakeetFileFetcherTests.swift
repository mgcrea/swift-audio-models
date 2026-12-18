import CryptoKit
import FluidAudio
import Foundation
import Testing

@testable import AudioModels
@testable import FluidAudioEngines

/// Parakeet v3 downloaded file by file through `HardenedFetcher`, with `HubStub` standing in
/// for Hugging Face as it answered on 2026-12-18: a file Git keeps itself through a relative
/// 307 on huggingface.co, an LFS file through a 302 to its CDN. The layout's paths are the
/// real ones, the contents placeholders whose hashes the test makes. Serialized: every test
/// asks the same pinned URLs of the one stub.
@Suite("Parakeet file fetcher", .serialized)
struct ParakeetFileFetcherTests {
  let temp = TempDir()
  let entry = ModelEntry.parakeetV3
  var source: SDKSource { entry.sdk! }
  let pin = ModelEntry.parakeetV3Pin

  /// Each real path of v3's list, holding its own path as text. A `model.mil` names its
  /// weights and ends with a brace, as a whole program does: FluidAudio's completeness check
  /// reads both.
  static let contents: [String: Data] = Dictionary(
    uniqueKeysWithValues: ParakeetFileFetcher.files(for: .parakeetV3)!.map {
      let text =
        $0.path.hasSuffix("model.mil")
        ? "program(1.0) { // \($0.path)\n  BLOBFILE(path = string(\"@model_path/weights/weight.bin\"))\n}\n"
        : "placeholder \($0.path)\n"
      return ($0.path, Data(text.utf8))
    })

  static func layout() -> ParakeetFileFetcher.Layout {
    ParakeetFileFetcher.Layout(
      folderName: "parakeet-tdt-0.6b-v3",
      files: ParakeetFileFetcher.files(for: .parakeetV3)!.map {
        let data = contents[$0.path]!
        return ModelFile(path: $0.path, bytes: Int64(data.count), sha256: Self.sha256(data))
      })
  }

  static func sha256(_ data: Data) -> String {
    SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
  }

  private func fetcher(fallback: (any SDKFetcher)? = nil) -> ParakeetFileFetcher {
    ParakeetFileFetcher(
      fetcher: HardenedFetcher(allowlist: .huggingFace, protocolClasses: [HubStub.self]),
      fallback: fallback, layouts: [source: Self.layout()])
  }

  private func resolveURL(_ path: String) -> URL {
    URL(string: "https://huggingface.co/\(pin.repo)/resolve/\(pin.revision)/\(path)")!
  }

  /// Serves every file as Hugging Face does, `override` in place of a file's own contents.
  private func serveHub(override: [String: Data] = [:]) {
    HubStub.reset()
    for (path, data) in Self.contents {
      let body = override[path] ?? data
      if path.hasSuffix("weight.bin") {
        let cdn = "https://us.aws.cdn.hf.co/xet-bridge-us/\(UUID().uuidString)?X-Amz-Signature=s"
        HubStub.serve(resolveURL(path), .redirect(302, cdn))
        HubStub.serve(URL(string: cdn)!, .data(body))
      } else {
        HubStub.serve(
          resolveURL(path), .redirect(307, "/api/resolve-cache/models/\(pin.repo)/\(path)"))
        HubStub.serve(
          URL(string: "https://huggingface.co/api/resolve-cache/models/\(pin.repo)/\(path)")!,
          .data(body))
      }
    }
  }

  // MARK: The list

  /// The list is what the entries already cost: FluidAudio's download, file for file.
  @Test(arguments: [ModelEntry.parakeetV3, .parakeetV3Int4])
  func theListSumsToTheEntrysBytes(entry: ModelEntry) throws {
    let files = try #require(ParakeetFileFetcher.files(for: entry))
    #expect(files.count == 23)
    #expect(files.reduce(0) { $0 + $1.bytes } == entry.sdk?.bytes)
    #expect(Set(files.map(\.path)).count == files.count)
  }

  @Test(arguments: [ModelEntry.parakeetV3, .parakeetV3Int4])
  func everyPinnedWeightIsInTheListWithItsHash(entry: ModelEntry) throws {
    let files = try #require(ParakeetFileFetcher.files(for: entry))
    for weight in entry.sdk!.weights {
      let path = String(weight.path.dropFirst("parakeet-tdt-0.6b-v3/".count))
      #expect(files.contains(ModelFile(path: path, bytes: weight.bytes, sha256: weight.sha256)))
    }
  }

  /// What `ModelHub.download` takes for v3 at a precision: each required compiled model whole
  /// and the root's `.json` and `.txt` files, the vocabulary among them.
  @Test(arguments: [
    (ModelEntry.parakeetV3, ParakeetEncoderPrecision.int8), (.parakeetV3Int4, .int4),
  ])
  func theListIsWhatFluidAudioDownloads(entry: ModelEntry, precision: ParakeetEncoderPrecision)
    throws
  {
    let files = try #require(ParakeetFileFetcher.files(for: entry))
    let required = ModelNames.ASR.requiredModelsV3(precision: precision)
    for file in files {
      let isRootMetadata =
        !file.path.contains("/") && (file.path.hasSuffix(".json") || file.path.hasSuffix(".txt"))
      let bundle = file.path.split(separator: "/").first.map(String.init) ?? ""
      #expect(isRootMetadata || required.contains(bundle), "\(file.path)")
      #expect(file.sha256.count == 64)
    }
    for bundle in required {
      #expect(files.contains { $0.path == "\(bundle)/coremldata.bin" }, "\(bundle)")
    }
    #expect(files.contains { $0.path == ModelNames.ASR.vocabularyFile })
  }

  @Test func otherEntriesHaveNoList() {
    for entry in [ModelEntry.parakeetUltra, .parakeetV2, .pyannoteDiarizer, .sileroVad] {
      #expect(ParakeetFileFetcher.files(for: entry) == nil)
    }
  }

  // MARK: The download

  @Test func installsFromHuggingFaceOnlyInFluidAudiosLayout() async throws {
    setenv("HF_TOKEN", "hf_secret_from_the_environment", 1)
    setenv("REGISTRY_URL", "https://evil.example", 1)
    defer {
      unsetenv("HF_TOKEN")
      unsetenv("REGISTRY_URL")
    }
    serveHub()
    let reports = Reports()
    try await fetcher().fetch(source, into: temp.url) { reports.append($0, $1) }

    let requests = HubStub.requests
    #expect(requests.count == 2 * Self.contents.count)
    for request in requests {
      #expect(["huggingface.co", "us.aws.cdn.hf.co"].contains(request.url.host()))
      #expect(request.url.scheme == "https")
      let names = Set(request.headers.keys.map { $0.lowercased() })
      #expect(names.isDisjoint(with: ["authorization", "proxy-authorization", "cookie"]))
    }
    let asked = Set(requests.map(\.url).filter { $0.path().contains("/resolve/") })
    #expect(asked == Set(Self.contents.keys.map(resolveURL)))

    let directory = temp.url.appending(path: "parakeet-tdt-0.6b-v3")
    for (path, data) in Self.contents {
      #expect(try Data(contentsOf: directory.appending(path: path)) == data)
    }
    let marker = try String(
      contentsOf: directory.appending(path: ".fluidaudio-revision"), encoding: .utf8)
    #expect(marker == pin.revision + "\n")
    #expect(FluidAudioFolder.isInstalled(entry, in: temp.url))
    #expect(fetcher().isComplete(source, at: temp.url))
    #expect(reports.all.last.map { [$0.0, $0.1] } == [source.bytes, source.bytes])
  }

  @Test func aWrongHashFailsTheDownload() async throws {
    let path = "Encoder.mlmodelc/weights/weight.bin"
    var changed = Self.contents[path]!
    changed[changed.count - 1] ^= 0xFF
    serveHub(override: [path: changed])
    await #expect(throws: ModelInstallError.fileMismatch(path: path, repo: pin.repo)) {
      try await fetcher().fetch(source, into: temp.url) { _, _ in }
    }
    #expect(!FluidAudioFolder.isInstalled(entry, in: temp.url))
    let weight = temp.url.appending(path: "parakeet-tdt-0.6b-v3/\(path)")
    #expect(!FileManager.default.fileExists(atPath: weight.path(percentEncoded: false)))
  }

  /// Through the installer, as an app installs it: the same failure, and nothing installed.
  @Test func aWrongHashFailsTheInstallAndLeavesNothing() async throws {
    let path = "Decoder.mlmodelc/model.mil"
    serveHub(override: [path: Data("tampered".utf8)])
    let locations = ModelLocations(root: temp.url)
    let installer = ModelInstaller(
      locations: locations, sdkFetchers: [FluidAudioFetcher.sdk: fetcher()],
      freeSpace: { _ in nil })
    await #expect(throws: ModelInstallError.fileMismatch(path: path, repo: pin.repo)) {
      try await installer.install(entry) { _ in }
    }
    let target = try #require(locations.installed(for: entry))
    #expect(!FileManager.default.fileExists(atPath: target.path(percentEncoded: false)))
    #expect(locations.stagingFolders(for: entry.id).isEmpty)
  }

  @Test func aRedirectOffHuggingFaceFailsTheDownload() async throws {
    serveHub()
    let path = "parakeet_vocab.json"
    let elsewhere = URL(string: "https://evil.example/\(path)")!
    HubStub.serve(resolveURL(path), .redirect(302, elsewhere.absoluteString))
    await #expect(throws: HardenedFetchError.redirectRefused(elsewhere)) {
      try await fetcher().fetch(source, into: temp.url) { _, _ in }
    }
    #expect(!HubStub.requests.contains { $0.url.host() == "evil.example" })
  }

  @Test func otherModelsGoToTheFallbackOrNowhere() async throws {
    HubStub.reset()
    let diarizer = try #require(ModelEntry.pyannoteDiarizer.sdk)
    await #expect(throws: ModelInstallError.notDownloadable(diarizer.pins[0].repo)) {
      try await fetcher().fetch(diarizer, into: temp.url) { _, _ in }
    }
    #expect(!fetcher().isComplete(diarizer, at: temp.url))
    let fallback = RecordingFetcher()
    try await fetcher(fallback: fallback).fetch(diarizer, into: temp.url) { _, _ in }
    #expect(fallback.fetched == [diarizer])
    #expect(fetcher(fallback: fallback).isComplete(diarizer, at: temp.url))
    #expect(HubStub.requests.isEmpty)
  }

  /// Each file is asked for with its pinned size as the most the body may hold.
  @Test func eachFileIsCappedAtItsPinnedSize() async throws {
    let files = MemoryFetcher(serving: Self.contents, under: pin)
    try await ParakeetFileFetcher(
      fetcher: files, fallback: nil, layouts: [source: Self.layout()]
    ).fetch(source, into: temp.url) { _, _ in }
    let expected = Dictionary(
      uniqueKeysWithValues: Self.layout().files.map { (resolveURL($0.path), $0.bytes) })
    #expect(files.asked.count == expected.count)
    for (url, cap) in files.asked { #expect(cap == expected[url], "\(url)") }
  }

  /// A body longer than the pinned file is stopped by the fetcher and reported as the
  /// mismatch it is.
  @Test func aFileLargerThanPinnedFailsTheDownload() async throws {
    let path = "parakeet_vocab.json"
    serveHub(override: [path: Self.contents[path]! + Data(repeating: 0x20, count: 1 << 16)])
    await #expect(throws: ModelInstallError.fileMismatch(path: path, repo: pin.repo)) {
      try await fetcher().fetch(source, into: temp.url) { _, _ in }
    }
  }

  /// Into a folder already holding part of the model, as FluidAudio's own may: a file with the
  /// pinned bytes is kept and not asked for, a wrong one is replaced, and a marker naming
  /// another commit gives way to this one's.
  @Test func filesAlreadyThereAreKeptOrReplaced() async throws {
    serveHub()
    let directory = temp.url.appending(path: "parakeet-tdt-0.6b-v3")
    let kept = "Decoder.mlmodelc/model.mil"
    let wrong = "Preprocessor.mlmodelc/model.mil"
    for (path, data) in [(kept, Self.contents[kept]!), (wrong, Data("stale".utf8))] {
      let url = directory.appending(path: path)
      try FileManager.default.createDirectory(
        at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
      try data.write(to: url)
    }
    try Data("0000000000000000000000000000000000000000\n".utf8)
      .write(to: directory.appending(path: ".fluidaudio-revision"))

    try await fetcher().fetch(source, into: temp.url) { _, _ in }

    let asked = Set(HubStub.requests.map(\.url))
    #expect(!asked.contains(resolveURL(kept)))
    #expect(asked.contains(resolveURL(wrong)))
    for (path, data) in Self.contents {
      #expect(try Data(contentsOf: directory.appending(path: path)) == data, "\(path)")
    }
    let marker = try String(
      contentsOf: directory.appending(path: ".fluidaudio-revision"), encoding: .utf8)
    #expect(marker == pin.revision + "\n")
  }

  /// An install `FluidAudioFetcher` made keeps its place: same id, revision and folder, so the
  /// store reads it as ready whichever fetcher the app now registers.
  @Test @MainActor func anInstallAlreadyInTheStoreStaysReady() throws {
    let locations = ModelLocations(
      root: temp.url, sharing: .init(appID: "io.mgcrea.drakar", appName: "Drakar"))
    let target = try #require(locations.installed(for: entry))
    #expect(
      target.path().hasSuffix(
        "/parakeet-tdt-0.6b-v3/7dd20fe6b1797d35f5e3307e8b1732d9a178edfe.fluid/"))
    try FileManager.default.createDirectory(at: target, withIntermediateDirectories: true)
    let store = ModelStore(
      installer: ModelInstaller(
        locations: locations, sdkFetchers: [FluidAudioFetcher.sdk: ParakeetFileFetcher()],
        freeSpace: { _ in nil }),
      registry: [entry], defaultIDs: [.transcribe: entry.id], defaultsPrefix: "test.model",
      defaults: UserDefaults(suiteName: "FluidAudioEnginesTests-\(UUID().uuidString)")!)
    store.refresh()
    #expect(store.state(of: entry) == .ready(target))
  }
}

/// `FluidAudioFolder.install` into a folder of the user's: Parakeet v3, both precisions, goes
/// file by file through the package's own fetcher, never FluidAudio's downloader; the rest goes
/// to FluidAudio's.
@Suite("FluidAudio folder install routing")
struct FluidAudioFolderInstallTests {
  let temp = TempDir()

  /// The public install's own fetcher, with the network and FluidAudio's downloader stood in.
  private func install(_ entry: ModelEntry) async throws -> (MemoryFetcher, RecordingFetcher) {
    let files = MemoryFetcher(serving: [:], under: ModelEntry.parakeetV3Pin)
    let fallback = RecordingFetcher()
    let fetcher = FluidAudioFolder.fetcher(files: files, fallback: fallback)
    await #expect(throws: (any Error).self) {
      try await FluidAudioFolder.install(entry, into: temp.url, fetcher: fetcher) { _ in }
    }
    return (files, fallback)
  }

  @Test(arguments: [ModelEntry.parakeetV3, .parakeetV3Int4])
  func parakeetV3GoesThroughTheHardenedFetcher(entry: ModelEntry) async throws {
    let (files, fallback) = try await install(entry)
    let pin = try #require(entry.sdk?.pins.first)
    let first = try #require(files.asked.first?.0)
    #expect(first.host() == "huggingface.co")
    #expect(first.path().hasPrefix("/\(pin.repo)/resolve/\(pin.revision)/"))
    #expect(fallback.fetched.isEmpty)
  }

  @Test(arguments: [ModelEntry.parakeetUltra, .parakeetV2, .pyannoteDiarizer])
  func otherModelsGoToFluidAudiosDownloader(entry: ModelEntry) async throws {
    let files = MemoryFetcher(serving: [:], under: ModelEntry.parakeetV3Pin)
    let fallback = RecordingFetcher()
    try await FluidAudioFolder.install(
      entry, into: temp.url,
      fetcher: FluidAudioFolder.fetcher(files: files, fallback: fallback)
    ) { _ in }
    #expect(fallback.fetched == [entry.sdk!])
    #expect(files.asked.isEmpty)
  }
}

/// `FluidAudioFolder.verifiedRoot` on a folder no installer checked. Files are sparse, at the
/// real sizes, so a 445 MB encoder costs no disk; the hash is the test's.
@Suite("FluidAudio folder verification")
struct FluidAudioFolderVerificationTests {
  let temp = TempDir()

  private final class Count: @unchecked Sendable {
    var value = 0
  }

  /// Every file v3's list names, at its size; `config.json` as `{}`, as a copy from an
  /// earlier commit holds it.
  private func writeCopy() throws {
    let directory = temp.url.appending(path: "parakeet-tdt-0.6b-v3")
    for file in ParakeetFileFetcher.files(for: .parakeetV3)! {
      let url = directory.appending(path: file.path)
      try FileManager.default.createDirectory(
        at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
      if file.path == "config.json" {
        try Data("{}".utf8).write(to: url)
        continue
      }
      FileManager.default.createFile(atPath: url.path(percentEncoded: false), contents: nil)
      let handle = try FileHandle(forWritingTo: url)
      try handle.truncate(atOffset: UInt64(file.bytes))
      // FluidAudio takes a `model.mil` not ending with a brace for one cut short.
      if file.path.hasSuffix("model.mil") {
        try handle.seek(toOffset: UInt64(file.bytes - 1))
        try handle.write(contentsOf: Data("}".utf8))
      }
      try handle.close()
    }
  }

  /// What the real files would hash to: the pinned SHA-256 of each, by path.
  private var pinned: [URL: String] {
    Dictionary(
      uniqueKeysWithValues: FluidAudioFolder.checkedFiles(for: .parakeetV3, in: temp.url)!.map {
        ($0.0.standardizedFileURL, $0.1.sha256)
      })
  }

  /// Every path under the folder, with its size and modification date.
  private func snapshot() -> [String: String] {
    var all: [String: String] = [:]
    let walk = FileManager.default.enumerator(atPath: temp.url.path(percentEncoded: false))
    while let path = walk?.nextObject() as? String {
      let attributes = walk?.fileAttributes ?? [:]
      let size = (attributes[.size] as? NSNumber)?.int64Value ?? -1
      let date = (attributes[.modificationDate] as? Date)?.timeIntervalSinceReferenceDate ?? -1
      all[path] = "\(size) \(date)"
    }
    return all
  }

  @Test func aMatchingCopyIsAcceptedConfigAside() throws {
    try writeCopy()
    let pinned = self.pinned
    let root = FluidAudioFolder.verifiedRoot(for: .parakeetV3, in: temp.url) {
      pinned[$0.standardizedFileURL] ?? "unknown"
    }
    #expect(root == temp.url)
    // Every file of the four compiled models and the vocabulary, not config.json.
    #expect(pinned.count == 21)
  }

  @Test func oneFileHashingDifferentlyIsRejected() throws {
    try writeCopy()
    let pinned = self.pinned
    let joint = temp.url.appending(path: "parakeet-tdt-0.6b-v3/JointDecisionv3.mlmodelc/model.mil")
      .standardizedFileURL
    let root = FluidAudioFolder.verifiedRoot(for: .parakeetV3, in: temp.url) {
      $0.standardizedFileURL == joint
        ? String(repeating: "0", count: 64) : pinned[$0.standardizedFileURL]!
    }
    #expect(root == nil)
  }

  /// A file of the wrong size fails before anything is hashed, the files before it included.
  @Test func aWrongSizeIsRejectedWithoutHashing() throws {
    try writeCopy()
    let weight = temp.url.appending(
      path: "parakeet-tdt-0.6b-v3/Decoder.mlmodelc/weights/weight.bin")
    try FileHandle(forWritingTo: weight).truncate(atOffset: 10)
    let count = Count()
    let root = FluidAudioFolder.verifiedRoot(for: .parakeetV3, in: temp.url) { _ in
      count.value += 1
      return ""
    }
    #expect(root == nil)
    #expect(count.value == 0)
  }

  @Test func anIncompleteOrMissingCopyIsRejected() throws {
    var cache = FileHashCache()
    #expect(FluidAudioFolder.verifiedRoot(for: .parakeetV3, in: temp.url, cache: &cache) == nil)
    try writeCopy()
    try FileManager.default.removeItem(
      at: temp.url.appending(path: "parakeet-tdt-0.6b-v3/parakeet_vocab.json"))
    #expect(FluidAudioFolder.verifiedRoot(for: .parakeetV3, in: temp.url, cache: &cache) == nil)
    #expect(
      FluidAudioFolder.verifiedRoot(for: .cohereLikeEntry, in: temp.url, cache: &cache) == nil)
  }

  /// Hashed once, then known by size and date: a second check hashes nothing, and a file
  /// changed since is hashed again.
  @Test func aCachedCheckSkipsTheHashUntilAFileChanges() throws {
    try writeCopy()
    let pinned = self.pinned
    var cache = FileHashCache()
    let count = Count()
    let hashing: (URL) throws -> String = {
      count.value += 1
      return pinned[$0.standardizedFileURL]!
    }
    func check(_ cache: inout FileHashCache) -> URL? {
      FluidAudioFolder.verifiedRoot(for: .parakeetV3, in: temp.url) {
        try cache.sha256(of: $0, hashing: hashing)
      }
    }
    #expect(check(&cache) == temp.url)
    #expect(count.value == 21)
    #expect(check(&cache) == temp.url)
    #expect(count.value == 21)
    let vocab = temp.url.appending(path: "parakeet-tdt-0.6b-v3/parakeet_vocab.json")
    try FileManager.default.setAttributes(
      [.modificationDate: Date().addingTimeInterval(60)], ofItemAtPath: vocab.path)
    #expect(check(&cache) == temp.url)
    #expect(count.value == 22)
  }

  /// With real hashing: a byte changed in a file of the right size is caught.
  @Test func aChangedByteIsRejected() throws {
    let url = temp.url.appending(path: "weight.bin")
    let data = Data((0..<4096).map { UInt8($0 % 251) })
    try data.write(to: url)
    let file = ModelFile(
      path: "weight.bin", bytes: Int64(data.count), sha256: ParakeetFileFetcherTests.sha256(data))
    var cache = FileHashCache()
    #expect(FluidAudioFolder.matches([(url, file)]) { try cache.sha256(of: $0) })
    var changed = data
    changed[100] ^= 1
    try changed.write(to: url)
    try FileManager.default.setAttributes(
      [.modificationDate: Date().addingTimeInterval(60)], ofItemAtPath: url.path)
    #expect(!FluidAudioFolder.matches([(url, file)]) { try cache.sha256(of: $0) })
  }

  /// FluidAudio's folder is someone else's: checking it, whatever it holds, writes nothing.
  @Test func checkingNeverWrites() throws {
    try writeCopy()
    let before = snapshot()
    var cache = FileHashCache()
    _ = FluidAudioFolder.verifiedRoot(for: .parakeetV3, in: temp.url, cache: &cache)
    _ = FluidAudioFolder.verifiedRoot(for: .parakeetV3Int4, in: temp.url, cache: &cache)
    #expect(snapshot() == before)
    #expect(
      !FileManager.default.fileExists(
        atPath: temp.url.appending(path: "parakeet-tdt-0.6b-v3/.fluidaudio-revision").path))
  }
}

extension ModelEntry {
  /// An entry that is not FluidAudio's.
  fileprivate static let cohereLikeEntry = ModelEntry(
    id: "not-fluidaudio", step: .transcribe, displayName: "Other", summary: "",
    source: .planned, license: .mit)
}

/// Records what it was asked to fetch and claims it complete.
private final class RecordingFetcher: SDKFetcher, @unchecked Sendable {
  private let lock = NSLock()
  private var sources: [SDKSource] = []
  var fetched: [SDKSource] { lock.withLock { sources } }

  func fetch(
    _ source: SDKSource, into folder: URL,
    progress: @escaping @Sendable (_ received: Int64, _ total: Int64) -> Void
  ) async throws {
    lock.withLock { sources.append(source) }
  }

  func isComplete(_ source: SDKSource, at folder: URL) -> Bool {
    lock.withLock { sources.contains(source) }
  }
}

/// Serves files by their path in the repository from memory, recording each URL asked and the
/// size it was capped at. A path it does not hold fails as a 404 would.
final class MemoryFetcher: FileFetcher, @unchecked Sendable {
  private let contents: [String: Data]
  private let prefix: String
  private let lock = NSLock()
  private var requests: [(URL, Int64?)] = []
  var asked: [(URL, Int64?)] { lock.withLock { requests } }

  init(serving contents: [String: Data], under pin: SDKSource.Pin) {
    self.contents = contents
    prefix = "/\(pin.repo)/resolve/\(pin.revision)/"
  }

  func fetch(_ url: URL, progress: @escaping @Sendable (Int64) -> Void) async throws -> URL {
    try await fetch(url, expectedBytes: nil, progress: progress)
  }

  func fetch(
    _ url: URL, expectedBytes: Int64?, progress: @escaping @Sendable (Int64) -> Void
  ) async throws -> URL {
    lock.withLock { requests.append((url, expectedBytes)) }
    let path = url.path(percentEncoded: false)
    guard path.hasPrefix(prefix), let data = contents[String(path.dropFirst(prefix.count))] else {
      throw HTTPStatusError(status: 404)
    }
    let file = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
    try data.write(to: file)
    return file
  }
}

/// Hugging Face from memory: a file, or a redirect to an absolute or relative `Location`, by
/// the request's whole URL, with every request recorded. URLSession leaves a custom
/// protocol's redirects to the protocol, so this resolves a relative `Location` against the
/// request's URL, as an HTTP client does; the fetcher's delegate then judges the result.
final class HubStub: URLProtocol, @unchecked Sendable {
  enum Route {
    case data(Data)
    case redirect(Int, String)
  }

  struct Seen {
    let url: URL
    let headers: [String: String]
  }

  private nonisolated(unsafe) static var routes: [String: Route] = [:]
  private nonisolated(unsafe) static var seen: [Seen] = []
  private static let lock = NSLock()

  static func reset() {
    lock.withLock {
      routes = [:]
      seen = []
    }
  }

  static func serve(_ url: URL, _ route: Route) {
    lock.withLock { routes[url.absoluteString] = route }
  }

  static var requests: [Seen] { lock.withLock { seen } }

  override class func canInit(with request: URLRequest) -> Bool { true }
  override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

  override func startLoading() {
    guard let url = request.url else { return }
    let route = Self.lock.withLock {
      Self.seen.append(Seen(url: url, headers: request.allHTTPHeaderFields ?? [:]))
      return Self.routes[url.absoluteString]
    }
    switch route {
    case .data(let data)?:
      let response = HTTPURLResponse(
        url: url, statusCode: 200, httpVersion: "HTTP/1.1",
        headerFields: ["Content-Length": "\(data.count)"])!
      client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
      client?.urlProtocol(self, didLoad: data)
      client?.urlProtocolDidFinishLoading(self)
    case .redirect(let status, let location)?:
      let response = HTTPURLResponse(
        url: url, statusCode: status, httpVersion: "HTTP/1.1",
        headerFields: ["Location": location])!
      let target = URL(string: location, relativeTo: url)!.absoluteURL
      client?.urlProtocol(
        self, wasRedirectedTo: URLRequest(url: target), redirectResponse: response)
      client?.urlProtocolDidFinishLoading(self)
    case nil:
      let response = HTTPURLResponse(
        url: url, statusCode: 404, httpVersion: "HTTP/1.1", headerFields: [:])!
      client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
      client?.urlProtocolDidFinishLoading(self)
    }
  }

  override func stopLoading() {}
}
