import AudioModels
import Foundation

/// A scratch folder per test, removed when the test's value goes away. `@unchecked Sendable`:
/// it only ever holds an immutable `URL`.
final class TempDir: @unchecked Sendable {
  let url: URL
  init() {
    url = FileManager.default.temporaryDirectory
      .appending(path: "StemSeparationTests-\(UUID().uuidString)", directoryHint: .isDirectory)
    try! FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
  }
  deinit { try? FileManager.default.removeItem(at: url) }
}

/// Collects progress updates from any thread.
final class Updates: @unchecked Sendable {
  private let lock = NSLock()
  private var items: [InstallProgress] = []
  func append(_ update: InstallProgress) { lock.withLock { items.append(update) } }
  var all: [InstallProgress] { lock.withLock { items } }
}
