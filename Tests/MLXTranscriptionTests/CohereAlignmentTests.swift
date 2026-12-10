import Foundation
import Testing

@testable import MLXTranscription

/// How the aligner cuts a transcript into words, and what stands in when it cannot align one.
/// The checkpoint's tokenizer, no model.
@Suite("Cohere alignment")
struct CohereAlignmentTests {
  let tokenizer: CohereTokenizer
  let aligner: CohereTranscribe2WordAligner

  init() throws {
    let url = Fixtures.checkpoint.appending(path: "tokenizer.json")
    tokenizer = try CohereTokenizer(contentsOf: url)
    aligner = try CohereTranscribe2WordAligner(
      tokenizer: tokenizer, tokenizerJSON: Data(contentsOf: url))
  }

  func words(_ text: String, language: String) -> [String] {
    aligner.wordGroups(tokenizer.encode(text), language: language).map {
      tokenizer.decode($0, skipSpecialTokens: false)
    }
  }

  /// A Latin word or a number inside Chinese or Japanese comes in several pieces and stays one
  /// word; each Chinese or Japanese character is a word of its own.
  @Test func latinAndDigitsStayWholeInChineseAndJapanese() {
    #expect(words("我们用Cadence开会。", language: "zh") == ["我", "们", "用", "Cadence", "开", "会", "。"])
    let japanese = words("今日は2026年です。", language: "ja")
    #expect(japanese.contains("2026"))
    #expect(japanese.joined() == "今日は2026年です。")
  }

  /// A mark the tokenizer writes as a piece of its own is a word of its own, which the aligner
  /// keeps rather than drops.
  @Test func standalonePunctuationIsAWord() {
    #expect(words("Où êtes-vous allés ? Chez moi.", language: "fr").contains("?"))
    #expect(words("Il reste 50 % du budget.", language: "fr").contains("%"))
  }

  /// A chunk that cannot be aligned keeps every word, spread over the chunk in order.
  @Test func anUnalignedChunkKeepsItsWords() {
    let spread = CohereTranscribe2WordAligner.evenlySpaced(
      text: "Hello there, Cadence.", language: "en", start: 35, end: 39)
    #expect(spread.map(\.text) == ["Hello", "there,", "Cadence."])
    #expect(spread.first?.start == 35)
    #expect(abs((spread.last?.end ?? 0) - 39) < 0.002)
    #expect(zip(spread, spread.dropFirst()).allSatisfy { $0.end <= $1.start + 0.001 })

    let chinese = CohereTranscribe2WordAligner.evenlySpaced(
      text: "我们用Cadence开会。", language: "zh", start: 0, end: 7)
    #expect(chinese.map(\.text) == ["我", "们", "用", "Cadence", "开", "会", "。"])
  }
}
