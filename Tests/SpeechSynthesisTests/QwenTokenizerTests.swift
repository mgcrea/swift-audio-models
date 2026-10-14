import Foundation
import Testing

@testable import SpeechSynthesis

/// The text tokenizer against transformers' Qwen2Tokenizer on the checkpoint's own files
/// (Fixtures/python/tokenizer.json, from Scripts/make_speech_synthesis_fixture.py).
@Suite("Qwen tokenizer")
struct QwenTokenizerTests {
  struct Corpus: Decodable {
    struct Case: Decodable {
      let text: String
      let ids: [Int]
    }
    let cases: [Case]
  }

  private let tokenizer: QwenTokenizer

  init() throws {
    tokenizer = try QwenTokenizer(folder: Fixtures.checkpoint)
  }

  @Test func everyLineGetsPythonsIDs() throws {
    let corpus = try Fixtures.json(Corpus.self, Fixtures.python.appending(path: "tokenizer.json"))
    #expect(corpus.cases.count == 16)
    for line in corpus.cases {
      #expect(tokenizer.encode(line.text) == line.ids, "\(line.text.debugDescription)")
    }
  }

  /// Fix 2: an accent typed decomposed (e + U+0301, as text pasted from some macOS apps
  /// arrives) reads as the composed one.
  @Test func decomposedAccentsReadAsComposed() {
    #expect(tokenizer.encode("l'e\u{301}te\u{301}") == tokenizer.encode("l'été"))
    #expect(tokenizer.encode("l'été 2026") == [75, 6, 38783, 220, 17, 15, 17, 21])
  }

  /// Fix 2: digits one by one, as Qwen2 splits them; the port grouped them by three.
  @Test func digitsSplitOneByOne() {
    #expect(tokenizer.encode("12345") == [16, 17, 18, 19, 20])
  }

  /// `merges.txt` has merges that start with "#" ("# #", "# include"…); the port skipped them
  /// as comments, which split "#include" in two.
  @Test func mergesStartingWithAHashAreMerges() {
    #expect(tokenizer.encode("#include ## fin") == [1067, 7704, 1875])
  }

  @Test func theChatMarkersAreSingleTokens() {
    #expect(
      tokenizer.encode("<|im_start|>assistant\nBonjour<|im_end|>\n")
        == [151_644, 77_091, 198, 81_581, 151_645, 198])
  }

  /// Fix 3: the tokenizer reads the model folder and writes nothing to it, so an installed
  /// model stays as the installer checked it.
  @Test func loadingWritesNothingToTheFolder() throws {
    let files = FileManager.default
    let folder = TempDir()
    for name in ["vocab.json", "merges.txt", "tokenizer_config.json"] {
      try files.copyItem(
        at: Fixtures.checkpoint.appending(path: name), to: folder.url.appending(path: name))
    }
    try files.setAttributes([.posixPermissions: 0o555], ofItemAtPath: folder.url.path)
    defer { try? files.setAttributes([.posixPermissions: 0o755], ofItemAtPath: folder.url.path) }
    let before = try files.contentsOfDirectory(atPath: folder.url.path).sorted()
    _ = try QwenTokenizer(folder: folder.url).encode("Bonjour.")
    #expect(try files.contentsOfDirectory(atPath: folder.url.path).sorted() == before)
  }

  @Test func aMissingFileIsNamed() {
    #expect(throws: QwenTokenizer.LoadError.missing("vocab.json")) {
      _ = try QwenTokenizer(folder: TempDir().url)
    }
  }
}
