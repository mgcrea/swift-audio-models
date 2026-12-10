import Foundation
import Testing

@testable import MLXTranscription

/// The tokenizer against Hugging Face `tokenizers` on the checkpoint's own tokenizer.json
/// (Fixtures/python/tokenizer.json, from Scripts/make_cohere_fixture.py).
@Suite("Cohere tokenizer")
struct CohereTokenizerTests {
  struct Corpus: Decodable {
    struct Line: Decodable {
      let text: String
      let ids: [Int]
      let decoded: String
    }
    struct Special: Decodable {
      let ids: [Int]
      let skipped: String
      let kept: String
    }
    let lines: [Line]
    let tags: [String: Int]
    let special: Special
  }

  private let tokenizer: CohereTokenizer
  private let corpus: Corpus

  init() throws {
    tokenizer = try CohereTokenizer(
      contentsOf: Fixtures.checkpoint.appending(path: "tokenizer.json"))
    corpus = try Fixtures.json(Corpus.self, Fixtures.python.appending(path: "tokenizer.json"))
  }

  @Test func everyLineGetsPythonsIDs() {
    #expect(corpus.lines.count == 37)
    for line in corpus.lines {
      #expect(tokenizer.encode(line.text) == line.ids, "\(line.text.debugDescription)")
    }
  }

  @Test func everyLineDecodesAsPythonDoes() {
    for line in corpus.lines {
      #expect(
        tokenizer.decode(line.ids, skipSpecialTokens: true) == line.decoded,
        "\(line.text.debugDescription)")
    }
  }

  @Test func thePromptTagsAreSingleTokens() {
    #expect(corpus.tags.count == 20)
    for (tag, id) in corpus.tags {
      #expect(tokenizer.tokenToId("<|\(tag)|>") == id, "\(tag)")
      #expect(tokenizer.idToToken(id) == "<|\(tag)|>")
    }
  }

  @Test func specialTokensAreSkippedOrKept() {
    #expect(tokenizer.decode(corpus.special.ids, skipSpecialTokens: true) == corpus.special.skipped)
    #expect(tokenizer.decode(corpus.special.ids, skipSpecialTokens: false) == corpus.special.kept)
  }

  /// A scalar outside the vocabulary becomes its UTF-8 bytes, and they decode back.
  @Test func byteFallbackRoundTrips() {
    let ids = tokenizer.encode("🤖")
    // "▁" first, then the emoji's four bytes.
    let bytes = ids.dropFirst().compactMap {
      tokenizer.idToToken($0).flatMap(CohereTokenizer.fallbackByte)
    }
    #expect(bytes == Array("🤖".utf8))
    #expect(tokenizer.decode(ids, skipSpecialTokens: true) == "🤖")
  }
}
