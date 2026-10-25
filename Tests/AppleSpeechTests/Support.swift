import Foundation

/// Values a `@Sendable` closure hears, read back on the test's side.
final class Heard: @unchecked Sendable {
  private let lock = NSLock()
  private var stored: [Double] = []
  func append(_ value: Double) { lock.withLock { stored.append(value) } }
  var values: [Double] { lock.withLock { stored } }
}
