import Foundation

/// Qwen2's byte-level BPE, as `transformers`' Qwen2Tokenizer runs it on this checkpoint's
/// `vocab.json`, `merges.txt` and `tokenizer_config.json`: NFC, the added tokens kept whole,
/// Qwen2's pre-tokenizer split, GPT-2's byte-to-character map, then merges by rank. Encoding
/// only: the model never turns ids back into text.
///
/// Three differences from the tokenizer mlx-audio-swift generated, each of which changed ids:
/// digits split one by one (`\p{N}`, not `\p{N}{1,3}`); text normalised to NFC, so an accent
/// typed or pasted decomposed reads as the composed one; and only a first line starting
/// `#version` skipped in `merges.txt`, where it skipped every merge starting with `#`. It reads
/// the model folder and writes nothing to it.
final class QwenTokenizer {
  enum LoadError: Error, Equatable {
    case missing(String)
    case malformed(String)
  }

  private let vocab: [String: Int]
  /// "left right", as `merges.txt` spells a merge, to its rank: lower merges first.
  private let ranks: [String: Int]
  /// Added tokens (`<|im_start|>`, `<tts_pad>`…), longest first so a longer one wins a tie.
  private let added: [(content: String, id: Int)]
  private let pretokenizer: NSRegularExpression
  private let byteCharacters: [Character]

  /// Qwen2's split, with `\s` spelled out as the Rust `onig` engine `tokenizers` uses reads it
  /// (ICU's `\s` leaves out U+000B and U+0085).
  static let pattern =
    #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"#
    + #"| ?[^\t-\r\x{85}\p{Z}\p{L}\p{N}]+[\r\n]*|[\t-\r\x{85}\p{Z}]*[\r\n]+"#
    + #"|[\t-\r\x{85}\p{Z}]+(?![^\t-\r\x{85}\p{Z}])|[\t-\r\x{85}\p{Z}]+"#

  init(folder: URL) throws {
    func read(_ name: String) throws -> Data {
      do {
        return try Data(contentsOf: folder.appending(path: name))
      } catch {
        throw LoadError.missing(name)
      }
    }
    guard
      let vocab = try JSONSerialization.jsonObject(with: read("vocab.json")) as? [String: Int]
    else { throw LoadError.malformed("vocab.json") }
    self.vocab = vocab

    let merges = String(decoding: try read("merges.txt"), as: UTF8.self)
    var ranks: [String: Int] = [:]
    for (index, line) in merges.split(separator: "\n", omittingEmptySubsequences: false)
      .enumerated()
    {
      if index == 0 && line.hasPrefix("#version") { continue }
      guard !line.isEmpty else { continue }
      if ranks[String(line)] == nil { ranks[String(line)] = ranks.count }
    }
    self.ranks = ranks

    guard
      let config = try JSONSerialization.jsonObject(with: read("tokenizer_config.json"))
        as? [String: Any],
      let decoder = config["added_tokens_decoder"] as? [String: [String: Any]]
    else { throw LoadError.malformed("tokenizer_config.json") }
    added = decoder.compactMap { key, token in
      guard let id = Int(key), let content = token["content"] as? String else { return nil }
      return (content, id)
    }.sorted { $0.content.count > $1.content.count }

    pretokenizer = try NSRegularExpression(pattern: Self.pattern)
    byteCharacters = Self.byteToCharacter()
  }

  /// The ids `transformers` gives `text`, with no BOS or EOS added (the checkpoint adds none).
  func encode(_ text: String) -> [Int] {
    var ids: [Int] = []
    for piece in splitAddedTokens(text.precomposedStringWithCanonicalMapping) {
      switch piece {
      case .added(let id): ids.append(id)
      case .text(let text):
        for word in pretokenize(text) { ids += bpe(word) }
      }
    }
    return ids
  }

  private enum Piece {
    case added(Int)
    case text(String)
  }

  /// Cuts out every added token, leftmost first, the longest at a position.
  private func splitAddedTokens(_ text: String) -> [Piece] {
    var pieces: [Piece] = []
    var rest = text[...]
    while !rest.isEmpty {
      var best: (range: Range<Substring.Index>, id: Int)?
      for token in added {
        guard let range = rest.range(of: token.content) else { continue }
        if best == nil || range.lowerBound < best!.range.lowerBound { best = (range, token.id) }
      }
      guard let best else {
        pieces.append(.text(String(rest)))
        break
      }
      if best.range.lowerBound > rest.startIndex {
        pieces.append(.text(String(rest[..<best.range.lowerBound])))
      }
      pieces.append(.added(best.id))
      rest = rest[best.range.upperBound...]
    }
    return pieces
  }

  /// The pre-tokenizer's pieces: every match, and any text between matches as its own piece,
  /// as `tokenizers`' "Isolated" split keeps it.
  private func pretokenize(_ text: String) -> [String] {
    let ns = text as NSString
    var words: [String] = []
    var last = 0
    for match in pretokenizer.matches(in: text, range: NSRange(location: 0, length: ns.length)) {
      if match.range.location > last {
        words.append(
          ns.substring(with: NSRange(location: last, length: match.range.location - last)))
      }
      words.append(ns.substring(with: match.range))
      last = match.range.location + match.range.length
    }
    if last < ns.length { words.append(ns.substring(from: last)) }
    return words
  }

  /// One pre-token's ids: its UTF-8 bytes as GPT-2's printable characters, merged by rank
  /// until no adjacent pair has one.
  private func bpe(_ word: String) -> [Int] {
    var symbols = word.utf8.map { String(byteCharacters[Int($0)]) }
    while symbols.count > 1 {
      var best: (rank: Int, index: Int)?
      for index in 0..<(symbols.count - 1) {
        guard let rank = ranks[symbols[index] + " " + symbols[index + 1]] else { continue }
        if best == nil || rank < best!.rank { best = (rank, index) }
      }
      guard let best else { break }
      let (left, right) = (symbols[best.index], symbols[best.index + 1])
      var merged: [String] = []
      var index = 0
      while index < symbols.count {
        if index < symbols.count - 1, symbols[index] == left, symbols[index + 1] == right {
          merged.append(left + right)
          index += 2
        } else {
          merged.append(symbols[index])
          index += 1
        }
      }
      symbols = merged
    }
    // Every byte has a character in the vocabulary, so a symbol is never missing.
    return symbols.compactMap { vocab[$0] }
  }

  /// GPT-2's `bytes_to_unicode`: printable bytes stand for themselves, the rest for the
  /// characters from U+0100 on, in byte order.
  private static func byteToCharacter() -> [Character] {
    let printable = Array(33...126) + Array(161...172) + Array(174...255)
    var map = [Character](repeating: " ", count: 256)
    var next = 256
    for byte in 0..<256 {
      if printable.contains(byte) {
        map[byte] = Character(Unicode.Scalar(UInt8(byte)))
      } else {
        map[byte] = Character(Unicode.Scalar(UInt32(next))!)
        next += 1
      }
    }
    return map
  }
}
