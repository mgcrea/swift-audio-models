import Foundation

/// The SentencePiece-style BPE tokenizer of a Cohere Transcribe 2 checkpoint, read from its
/// `tokenizer.json` and doing what Hugging Face `tokenizers` does with that file:
///
/// - normalize: the `Precompiled` character map (SentencePiece's, a double-array trie), then
///   `Prepend` "▁" and `Replace` " " with "▁";
/// - no pre-tokenizer: the whole normalized string is one word for the BPE;
/// - BPE: one symbol per Unicode scalar, a scalar outside the vocabulary as its UTF-8 bytes'
///   `<0xXX>` tokens (byte fallback), then the lowest-ranked merge first, leftmost on a tie;
/// - decode: "▁" back to " ", runs of byte tokens back to UTF-8 (U+FFFD per byte when they
///   are not valid), joined, and one leading space stripped.
///
/// Written here rather than taken from swift-transformers, which the vendored code used, so
/// that the package brings no tokenizer or Hugging Face dependency. Checked against
/// `tokenizers` on a corpus in the model's 14 languages (`CohereTokenizerTests`).
struct CohereTokenizer: Sendable {
  /// The BPE model's own vocabulary, which encoding reads.
  private let modelVocabulary: [String: Int]
  /// That and the added tokens (`<|en|>`, `<|startoftranscript|>`…), which the prompt names.
  private let vocabulary: [String: Int]
  private let pieces: [Int: String]
  private let special: Set<Int>
  /// Merge of two ids: its rank (lower merges first) and the id it makes.
  private let merges: [Pair: (rank: Int, id: Int)]
  private let charsmap: PrecompiledCharsmap?
  private let unknown: Int?

  private struct Pair: Hashable {
    let left: Int
    let right: Int
  }

  init(contentsOf url: URL) throws {
    try self.init(data: Data(contentsOf: url))
  }

  init(data: Data) throws {
    guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any],
      let model = json["model"] as? [String: Any], (model["type"] as? String) == "BPE",
      let vocab = model["vocab"] as? [String: Int], let mergeList = model["merges"] as? [Any]
    else { throw CohereError.modelNotInitialized("tokenizer.json is not a BPE tokenizer") }

    var vocabulary = vocab
    var pieces = Dictionary(vocab.map { ($1, $0) }, uniquingKeysWith: { first, _ in first })
    var special: Set<Int> = []
    for token in json["added_tokens"] as? [[String: Any]] ?? [] {
      guard let id = token["id"] as? Int, let content = token["content"] as? String else {
        continue
      }
      vocabulary[content] = id
      pieces[id] = content
      if (token["special"] as? Bool) == true { special.insert(id) }
    }

    var merges: [Pair: (rank: Int, id: Int)] = [:]
    for (rank, entry) in mergeList.enumerated() {
      // Older files write "a b", newer ones ["a", "b"].
      let parts: [String]
      if let pair = entry as? [String] {
        parts = pair
      } else if let line = entry as? String {
        parts = line.split(separator: " ", maxSplits: 1).map(String.init)
      } else {
        continue
      }
      guard parts.count == 2, let left = vocab[parts[0]], let right = vocab[parts[1]],
        let merged = vocab[parts[0] + parts[1]]
      else { continue }
      let pair = Pair(left: left, right: right)
      if merges[pair] == nil { merges[pair] = (rank, merged) }
    }

    var charsmap: PrecompiledCharsmap?
    if let normalizer = json["normalizer"] as? [String: Any] {
      let steps = (normalizer["normalizers"] as? [[String: Any]]) ?? [normalizer]
      if let precompiled = steps.first(where: { ($0["type"] as? String) == "Precompiled" }),
        let encoded = precompiled["precompiled_charsmap"] as? String,
        let bytes = Data(base64Encoded: encoded)
      {
        charsmap = try PrecompiledCharsmap(bytes)
      }
    }

    self.modelVocabulary = vocab
    self.vocabulary = vocabulary
    self.pieces = pieces
    self.special = special
    self.merges = merges
    self.charsmap = charsmap
    self.unknown = (model["unk_token"] as? String).flatMap { vocab[$0] }
  }

  func tokenToId(_ token: String) -> Int? { vocabulary[token] }

  func idToToken(_ id: Int) -> String? { pieces[id] }

  /// The ids of `text`, with no special tokens added.
  func encode(_ text: String) -> [Int] {
    let mapped = charsmap?.normalize(text) ?? text
    // `Prepend` leaves an empty string empty.
    guard !mapped.isEmpty else { return [] }
    // Scalar by scalar, as `tokenizers` replaces: a String matches whole characters, and the
    // charsmap turns "´" into a space followed by a combining accent, one character.
    let normalized = "▁" + Self.replacingScalar(" ", with: "▁", in: mapped)
    var symbols: [Int] = []
    var unknownRun = false
    for scalar in normalized.unicodeScalars {
      if let id = modelVocabulary[String(scalar)] {
        if unknownRun, let unknown { symbols.append(unknown) }
        unknownRun = false
        symbols.append(id)
        continue
      }
      let bytes = Array(String(scalar).utf8).map {
        modelVocabulary[String(format: "<0x%02X>", $0)]
      }
      if bytes.allSatisfy({ $0 != nil }) {
        if unknownRun, let unknown { symbols.append(unknown) }
        unknownRun = false
        symbols.append(contentsOf: bytes.compactMap { $0 })
      } else {
        // Consecutive unknown scalars fuse into one `<unk>` (`fuse_unk`).
        unknownRun = true
      }
    }
    if unknownRun, let unknown { symbols.append(unknown) }
    return merged(symbols)
  }

  /// Applies merges to `symbols` until none applies: each time the lowest-ranked pair of
  /// neighbours, the leftmost one when two have the same rank, as `tokenizers`' heap does.
  private func merged(_ symbols: [Int]) -> [Int] {
    var symbols = symbols
    while symbols.count > 1 {
      var best: (index: Int, rank: Int, id: Int)?
      for index in 0..<(symbols.count - 1) {
        guard let merge = merges[Pair(left: symbols[index], right: symbols[index + 1])] else {
          continue
        }
        if best == nil || merge.rank < best!.rank { best = (index, merge.rank, merge.id) }
      }
      guard let best else { break }
      symbols[best.index] = best.id
      symbols.remove(at: best.index + 1)
    }
    return symbols
  }

  /// The text of `ids`, special tokens left out when `skipSpecialTokens`.
  func decode(_ ids: [Int], skipSpecialTokens: Bool) -> String {
    var text = ""
    var bytes: [UInt8] = []
    func flush() {
      guard !bytes.isEmpty else { return }
      text +=
        String(validating: bytes, as: UTF8.self)
        ?? String(repeating: "\u{FFFD}", count: bytes.count)
      bytes.removeAll()
    }
    for id in ids {
      if skipSpecialTokens && special.contains(id) { continue }
      guard let piece = pieces[id] else { continue }
      if let byte = Self.fallbackByte(piece) {
        bytes.append(byte)
        continue
      }
      flush()
      text += Self.replacingScalar("▁", with: " ", in: piece)
    }
    flush()
    // `Strip` takes one leading space, which may begin a character with a combining mark.
    guard text.unicodeScalars.first == " " else { return text }
    return String(String.UnicodeScalarView(text.unicodeScalars.dropFirst()))
  }

  private static func replacingScalar(
    _ target: Unicode.Scalar, with replacement: Unicode.Scalar, in text: String
  ) -> String {
    String(String.UnicodeScalarView(text.unicodeScalars.map { $0 == target ? replacement : $0 }))
  }

  /// The byte of a `<0xXX>` token.
  static func fallbackByte(_ piece: String) -> UInt8? {
    guard piece.utf8.count == 6, piece.hasPrefix("<0x"), piece.hasSuffix(">") else { return nil }
    return UInt8(piece.dropFirst(3).dropLast(), radix: 16)
  }
}

/// SentencePiece's precompiled normalization map, as `tokenizers`' `Precompiled` normalizer
/// reads it (the `spm_precompiled` crate): a little-endian UInt32 giving the trie's size in
/// bytes, the double-array trie (darts-clone units) over UTF-8 bytes, then the replacement
/// strings, each ended by a zero byte.
struct PrecompiledCharsmap: Sendable {
  private let units: [UInt32]
  private let replacements: [UInt8]

  init(_ data: Data) throws {
    let bytes = [UInt8](data)
    guard bytes.count >= 4 else { throw CohereError.modelNotInitialized("Empty charsmap") }
    // A typed function rather than one inline expression: CI's compiler gave up type-checking
    // the shifts and ors in a closure.
    func word(at offset: Int) -> UInt32 {
      let b0 = UInt32(bytes[offset])
      let b1 = UInt32(bytes[offset + 1]) << 8
      let b2 = UInt32(bytes[offset + 2]) << 16
      let b3 = UInt32(bytes[offset + 3]) << 24
      return b0 | b1 | b2 | b3
    }
    let trieSize = Int(word(at: 0))
    guard trieSize % 4 == 0, 4 + trieSize <= bytes.count else {
      throw CohereError.modelNotInitialized("Malformed charsmap")
    }
    units = stride(from: 4, to: 4 + trieSize, by: 4).map(word(at:))
    replacements = Array(bytes[(4 + trieSize)...])
  }

  /// `text` with each grapheme, or failing that each scalar, replaced by its mapping. As in
  /// `tokenizers`: a grapheme under 6 UTF-8 bytes is looked up whole first, and a lookup takes
  /// the shortest key the trie holds that starts the input.
  func normalize(_ text: String) -> String {
    var output = ""
    for grapheme in text {
      let utf8 = Array(String(grapheme).utf8)
      if utf8.count < 6, let replacement = transform(utf8) {
        output += replacement
        continue
      }
      for scalar in grapheme.unicodeScalars {
        output += transform(Array(String(scalar).utf8)) ?? String(scalar)
      }
    }
    return output
  }

  private func transform(_ key: [UInt8]) -> String? {
    guard let offset = commonPrefixSearch(key).first, offset < replacements.count else {
      return nil
    }
    let end = replacements[offset...].firstIndex(of: 0) ?? replacements.count
    return String(decoding: replacements[offset..<end], as: UTF8.self)
  }

  /// The values of every key in the trie that is a prefix of `key`, shortest first.
  private func commonPrefixSearch(_ key: [UInt8]) -> [Int] {
    guard !units.isEmpty else { return [] }
    var results: [Int] = []
    var position = Int(Self.offset(units[0]))
    for byte in key {
      if byte == 0 { break }
      position ^= Int(byte)
      guard position < units.count else { return results }
      let unit = units[position]
      if Self.label(unit) != UInt32(byte) { return results }
      position ^= Int(Self.offset(unit))
      if Self.hasLeaf(unit), position < units.count {
        results.append(Int(Self.value(units[position])))
      }
    }
    return results
  }

  private static func hasLeaf(_ unit: UInt32) -> Bool { (unit >> 8) & 1 == 1 }
  private static func value(_ unit: UInt32) -> UInt32 { unit & ((1 << 31) - 1) }
  private static func label(_ unit: UInt32) -> UInt32 { unit & ((1 << 31) | 0xFF) }
  private static func offset(_ unit: UInt32) -> UInt32 {
    (unit >> 10) << ((unit & (1 << 9)) >> 6)
  }
}
