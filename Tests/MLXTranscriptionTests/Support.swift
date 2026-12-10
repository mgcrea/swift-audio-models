import Foundation

/// The fixtures Scripts/make_cohere_fixture.py writes.
enum Fixtures {
  static let root = Bundle.module.url(forResource: "Fixtures", withExtension: nil)!
  /// The checkpoint's small files, byte for byte: a model folder without its weights.
  static let checkpoint = root.appending(path: "checkpoint", directoryHint: .isDirectory)
  /// What Hugging Face `tokenizers` 0.22.1 made of them.
  static let python = root.appending(path: "python", directoryHint: .isDirectory)

  static func json<T: Decodable>(_ type: T.Type, _ url: URL) throws -> T {
    try JSONDecoder().decode(type, from: Data(contentsOf: url))
  }
}

/// Loads the Metal library SwiftPM puts beside the test bundle, as the other MLX suites do.
enum MLXTestSupport {
  static let metalLibrary: Void = {
    _ = Bundle(url: Bundle.module.bundleURL.deletingLastPathComponent())
  }()
}
