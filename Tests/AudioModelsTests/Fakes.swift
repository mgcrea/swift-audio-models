import CryptoKit
import Foundation

@testable import AudioModels

/// A scratch folder per test, removed when the test's value goes away.
///
/// `@unchecked Sendable`: only ever holds an immutable `URL`, but conforming keeps the test
/// struct's `self` a Sendable value so `cancellingLeavesNoStaging` can capture it into a `Task`
/// and still read `locations` afterwards without the compiler flagging a data race.
final class TempDir: @unchecked Sendable {
  let url: URL
  init() {
    url = FileManager.default.temporaryDirectory
      .appending(path: "AudioModels Tests-\(UUID().uuidString)", directoryHint: .isDirectory)
    try! FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
  }
  deinit { try? FileManager.default.removeItem(at: url) }
}

func sha256Hex(_ data: Data) -> String {
  SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
}

/// A tiny three-file "package" and the entry that pins it.
enum Fixture {
  static let manifest = Data("{\"manifest\":1}".utf8)
  static let model = Data(repeating: 7, count: 2048)
  static let weights = Data((0..<4096).map { UInt8($0 % 251) })

  static func entry(
    id: String = "fake", step: ModelStep = .separate,
    revision: String = String(repeating: "a", count: 40)
  ) -> ModelEntry {
    let pkg = "Fake.mlpackage"
    func file(_ path: String, _ data: Data) -> ModelFile {
      ModelFile(path: "\(pkg)/\(path)", bytes: Int64(data.count), sha256: sha256Hex(data))
    }
    return ModelEntry(
      id: id, step: step, displayName: id, summary: "",
      source: .huggingFace(
        HuggingFaceSource(
          repo: "test/\(id)", revision: revision, packagePath: pkg,
          files: [
            file("Manifest.json", manifest), file("Data/model.mlmodel", model),
            file("Data/weights/weight.bin", weights),
          ], format: .coreML)),
      license: .mit)
  }

  /// An MLX model: one weights file in a folder, installed as downloaded.
  static func mlxEntry(
    id: String = "fake-mlx", revision: String = String(repeating: "a", count: 40)
  )
    -> ModelEntry
  {
    ModelEntry(
      id: id, step: .separate, displayName: id, summary: "",
      source: .huggingFace(
        HuggingFaceSource(
          repo: "test/\(id)", revision: revision, packagePath: "Fake",
          files: [
            ModelFile(
              path: "Fake/weights.safetensors", bytes: Int64(weights.count),
              sha256: sha256Hex(weights))
          ],
          format: .mlx)),
      license: .mit)
  }

  /// A model an SDK fetches: one pinned weight under `m/weights`, beside a config the SDK
  /// needs but the registry does not pin.
  static let sdkEntry = ModelEntry(
    id: "fake-sdk", step: .transcribe, displayName: "Fake", summary: "",
    source: .sdk(
      SDKSource(
        sdk: "fake", pins: [.init(repo: "o/r", revision: String(repeating: "a", count: 40))],
        weights: [
          ModelFile(
            path: "m/weights/weight.bin", bytes: Int64(weights.count), sha256: sha256Hex(weights))
        ],
        bytes: Int64(weights.count), folderExtension: "fake")),
    license: .mit)
}

/// Stands in for an SDK's own downloader: writes the fixture's layout into the folder it is
/// given, or waits until cancelled, or writes a wrong weight, or leaves a file out so the
/// download is not complete.
final class FakeSDKFetcher: SDKFetcher, @unchecked Sendable {
  enum Behaviour {
    case writes
    case waits
    case writesAWrongWeight
    /// Leaves out the unpinned config, which only `isComplete` notices.
    case leavesAFileOut
    /// Writes every file, then cancels the task it runs in before returning.
    case cancelsAfterWriting
    /// Writes every file, then cancels its task from `isComplete`: a cancel that arrives while
    /// the weights are checked, after the last check that follows the fetch.
    case cancelsWhileChecking
    /// Waits until cancelled, then throws what a broken connection would, not a cancellation.
    case failsOnceCancelled
  }
  static let config = "m/config.json"

  private let behaviour: Behaviour
  private let lock = NSLock()
  private var calls = 0
  /// How many times `fetch` started.
  var fetches: Int { lock.withLock { calls } }

  init(_ behaviour: Behaviour = .writes) { self.behaviour = behaviour }

  func fetch(
    _ source: SDKSource, into folder: URL,
    progress: @escaping @Sendable (_ received: Int64, _ total: Int64) -> Void
  ) async throws {
    lock.withLock { calls += 1 }
    progress(0, source.bytes)
    if behaviour == .waits {
      while true {
        try Task.checkCancellation()
        try await Task.sleep(for: .milliseconds(5))
      }
    }
    if behaviour == .failsOnceCancelled {
      while !Task.isCancelled { try? await Task.sleep(for: .milliseconds(5)) }
      throw URLError(.networkConnectionLost)
    }
    let weight = behaviour == .writesAWrongWeight ? Data(count: 4096) : Fixture.weights
    try write(weight, to: folder.appending(path: "m/weights/weight.bin"))
    progress(source.bytes / 2, source.bytes)
    if behaviour != .leavesAFileOut {
      try write(Data("{}".utf8), to: folder.appending(path: Self.config))
    }
    progress(source.bytes, source.bytes)
    if behaviour == .cancelsAfterWriting { withUnsafeCurrentTask { $0?.cancel() } }
  }

  func isComplete(_ source: SDKSource, at folder: URL) -> Bool {
    if behaviour == .cancelsWhileChecking { withUnsafeCurrentTask { $0?.cancel() } }
    return FileManager.default.fileExists(
      atPath: folder.appending(path: Self.config).path(percentEncoded: false))
  }

  private func write(_ data: Data, to url: URL) throws {
    try FileManager.default.createDirectory(
      at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
    try data.write(to: url)
  }
}

/// Serves bytes by URL path suffix. Behaviour per suffix: normal data, an error, hanging
/// until cancelled, or hanging until cancelled and then taking its time to stop, as a
/// download in the middle of a write does.
final class FakeFetcher: FileFetcher, @unchecked Sendable {
  enum Response {
    case data(Data)
    case error(any Error)
    case hang
    case slowToCancel(Duration)
  }
  private let lock = NSLock()
  private var responses: [String: Response]
  private var requests: [URL] = []
  private var temporaries: [URL] = []
  private var events: [String] = []

  var requested: [URL] { lock.withLock { requests } }
  /// Every temporary file handed to the installer, which owns it from then on.
  var served: [URL] { lock.withLock { temporaries } }
  /// "fetch <last path component>" per request, and "unwound" when a slow-to-cancel fetch
  /// finally throws, in the order they happened.
  var log: [String] { lock.withLock { events } }

  init(_ responses: [String: Response]) { self.responses = responses }

  /// The fixture files, served correctly: the package's three and the MLX weights.
  static func serving(weights: Data = Fixture.weights) -> FakeFetcher {
    FakeFetcher([
      "Manifest.json": .data(Fixture.manifest), "model.mlmodel": .data(Fixture.model),
      "weight.bin": .data(weights), "weights.safetensors": .data(weights),
    ])
  }

  func set(_ suffix: String, _ response: Response) {
    lock.withLock { responses[suffix] = response }
  }

  func fetch(_ url: URL, progress: @escaping @Sendable (Int64) -> Void) async throws -> URL {
    let response = lock.withLock {
      requests.append(url)
      events.append("fetch \(url.lastPathComponent)")
      return responses.first { url.path(percentEncoded: false).hasSuffix($0.key) }?.value
    }
    switch response {
    case .data(let data)?:
      progress(Int64(data.count / 2))
      let out = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
      try data.write(to: out)
      lock.withLock { temporaries.append(out) }
      progress(Int64(data.count))
      return out
    case .error(let error)?:
      throw error
    case .hang?:
      while true {
        try Task.checkCancellation()
        try await Task.sleep(for: .milliseconds(5))
      }
    case .slowToCancel(let delay)?:
      while !Task.isCancelled { try? await Task.sleep(for: .milliseconds(5)) }
      // Not `Task.sleep`, which returns at once in a cancelled task.
      let deadline = ContinuousClock.now + delay
      while ContinuousClock.now < deadline { await Task.yield() }
      lock.withLock { events.append("unwound") }
      throw CancellationError()
    case nil:
      throw HTTPStatusError(status: 404)
    }
  }
}

/// Stands in for `MLModel.compileModel`: records the package it was given and returns a
/// folder named like a compiled model.
final class FakeCompiler: ModelCompiler, @unchecked Sendable {
  var failure: (any Error)?
  /// Cancels the task it runs in, then compiles anyway: like `MLModel.compileModel`, which
  /// finishes its work whether or not the caller has since been cancelled.
  var cancelsItsTask = false
  private(set) var compiledPackages: [URL] = []

  func compile(_ package: URL) async throws -> URL {
    if let failure { throw failure }
    if cancelsItsTask { withUnsafeCurrentTask { $0?.cancel() } }
    compiledPackages.append(package)
    let out = FileManager.default.temporaryDirectory
      .appending(path: "\(UUID().uuidString).mlmodelc", directoryHint: .isDirectory)
    try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
    try Data("compiled".utf8).write(to: out.appending(path: "marker"))
    return out
  }
}
