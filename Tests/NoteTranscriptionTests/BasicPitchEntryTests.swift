import AudioModels
import CryptoKit
import Foundation
import Testing

@testable import NoteTranscription

/// The model ships inside this package: these pin its bytes to basic-pitch 0.4.0's, and the
/// entry an app lists it under.
@Suite("Basic Pitch entry")
struct BasicPitchEntryTests {
  private func sha256(_ url: URL) throws -> String {
    SHA256.hash(data: try Data(contentsOf: url)).map { String(format: "%02x", $0) }.joined()
  }

  @Test func theModelIsBasicPitchZeroFourZeros() throws {
    let files: [(String, Int, String)] = [
      ("Manifest.json", 617, "c1fa5ef8acc34703edcd4e90e9a8640bd4673d9f3a68753c3b9d1ca0365e2928"),
      (
        "Data/com.apple.CoreML/model.mlmodel", 123_027,
        "af7bf7d49bc167e0bf0c30aa2ca6b432c3e10df048d2dd4173ff3a738c020858"
      ),
      (
        "Data/com.apple.CoreML/weights/weight.bin", 145_956,
        "691a6b63c7ddcdde0ee131ff3986dcb1250df47cd738612efde966ba9b4c99cd"
      ),
    ]
    for (path, bytes, hash) in files {
      let url = BasicPitch.modelURL.appending(path: path)
      let size =
        try FileManager.default.attributesOfItem(atPath: url.path(percentEncoded: false))[
          .size] as? Int
      #expect(size == bytes, "\(path)")
      #expect(try sha256(url) == hash, "\(path)")
    }
  }

  @Test func theEntryIsBuiltInAndCredited() {
    let entry = ModelEntry.basicPitch
    #expect(entry.id == "basic-pitch")
    #expect(entry.step == .notes)
    #expect(entry.source == .packaged(BasicPitch.modelURL))
    #expect(entry.license == .apache2)
    #expect(entry.author == "Spotify")
    #expect(entry.attribution?.contains("Spotify") == true)
    #expect(!entry.summary.contains("—"))
  }

  /// Apache 2.0 asks for the licence and the NOTICE to travel with the model.
  @Test func theLicenceAndNoticeShipWithIt() throws {
    for name in ["BasicPitch-LICENSE", "BasicPitch-NOTICE"] {
      let url = try #require(BasicPitch.bundle.url(forResource: name, withExtension: "txt"))
      #expect(try String(contentsOf: url, encoding: .utf8).contains("Spotify"))
    }
  }
}
