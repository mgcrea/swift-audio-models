import AudioModels
import CryptoKit
import Foundation
import Testing

@testable import SpeechSynthesis

/// What Scripts/make_speech_synthesis_fixture.py wrote, before any test reads it.
@Suite("Fixtures")
struct FixtureTests {
  /// The checkpoint's small files are its own, the ones the entry pins.
  @Test func theCheckpointFilesAreThePinnedOnes() throws {
    let pinned = Dictionary(
      uniqueKeysWithValues: try #require(ModelEntry.qwen3TTS06BBase8bit.huggingFace?.files).map {
        ($0.path, $0.sha256)
      })
    for name in [
      "vocab.json", "merges.txt", "tokenizer_config.json", "config.json",
      "generation_config.json", "speech_tokenizer/config.json",
    ] {
      let data = try Data(contentsOf: Fixtures.checkpoint.appending(path: name))
      let hash = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
      #expect(hash == pinned[name], "\(name)")
    }
  }

  @Test func pythonsArraysHaveTheirShapes() throws {
    #expect(try Fixtures.floats(Fixtures.python.appending(path: "mel-input.f32")).count == 24_000)
    #expect(try Fixtures.floats(Fixtures.python.appending(path: "mel.f32")).count == 93 * 128)
    #expect(
      try Fixtures.floats(Fixtures.python.appending(path: "sampling-logits.f32")).count
        == 6 * 3072)
    let tensors = try Fixtures.tensors()
    #expect(tensors["model.safetensors"]?.count == 976)
    #expect(tensors["speech_tokenizer/model.safetensors"]?.count == 496)
  }
}
