import Foundation
import Testing

/// VoiceIO is Apple frameworks only, and leans on no other target: an app links it for the
/// microphone without taking on a transcription engine.
@Suite("VoiceIO imports")
struct ImportsTests {
  @Test func importsSystemFrameworksOnly() throws {
    // This file is Tests/VoiceIOTests/ImportsTests.swift: three levels up is the package root.
    let root = URL(fileURLWithPath: #filePath)
      .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
    let sources = root.appending(path: "Sources/VoiceIO")
    let files = try FileManager.default.contentsOfDirectory(
      at: sources, includingPropertiesForKeys: nil
    ).filter { $0.pathExtension == "swift" }
    #expect(!files.isEmpty)

    var imports: Set<String> = []
    for file in files {
      for line in try String(contentsOf: file, encoding: .utf8).split(separator: "\n") {
        // `@preconcurrency import X` is an import too; so is one indented under `#if`.
        let words = line.split(separator: " ").drop { $0.hasPrefix("@") }
        if words.first == "import", let module = words.dropFirst().first {
          imports.insert(String(module))
        }
      }
    }
    #expect(imports.isSubset(of: ["Foundation", "AVFoundation", "os"]))
  }
}
