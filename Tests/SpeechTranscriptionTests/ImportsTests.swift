import Foundation
import Testing

/// The types target is what an app links to talk about transcription without taking on any
/// engine, so it may import Foundation and nothing else.
@Suite("SpeechTranscription imports")
struct ImportsTests {
  @Test func importsFoundationOnly() throws {
    // This file is Tests/SpeechTranscriptionTests/ImportsTests.swift: three levels up is the
    // package root.
    let root = URL(fileURLWithPath: #filePath)
      .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
    let sources = root.appending(path: "Sources/SpeechTranscription")
    let files = try FileManager.default.contentsOfDirectory(
      at: sources, includingPropertiesForKeys: nil
    ).filter { $0.pathExtension == "swift" }
    #expect(!files.isEmpty)

    var imports: Set<String> = []
    for file in files {
      for line in try String(contentsOf: file, encoding: .utf8).split(separator: "\n") {
        let text = line.trimmingCharacters(in: .whitespaces)
        if text.hasPrefix("import ") { imports.insert(text) }
      }
    }
    #expect(imports == ["import Foundation"])
  }
}
