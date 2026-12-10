import Foundation
import Testing

/// The types target is what an app links to talk about transcription without taking on any
/// engine, so it may import Foundation, AVFoundation for the format and buffers a live session
/// takes, and NaturalLanguage for reading a transcript's language back (`LanguageDetection`),
/// and nothing else.
@Suite("SpeechTranscription imports")
struct ImportsTests {
  @Test func importsSystemFrameworksOnly() throws {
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
        // `@preconcurrency import X` and `@testable import X` are imports too.
        let words = line.split(separator: " ").drop { $0.hasPrefix("@") }
        if words.first == "import", let module = words.dropFirst().first {
          imports.insert(String(module))
        }
      }
    }
    #expect(imports == ["Foundation", "AVFoundation", "NaturalLanguage"])
  }
}
