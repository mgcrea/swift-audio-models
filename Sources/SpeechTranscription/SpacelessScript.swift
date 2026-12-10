import Foundation

/// The scripts written without spaces between words that an engine here can write: Chinese
/// characters, Japanese kana, and the punctuation and full-width forms that go with them.
/// Korean is not one of them: Hangul is written with spaces.
///
/// Three things need to know: joining an engine's words back into text (no space between two
/// characters of these scripts), counting how much text a language guess has to go on (each
/// character carries about what a word does elsewhere), and telling Japanese from Chinese
/// (kana is Japanese, Chinese characters alone are Chinese).
public enum SpacelessScript {
  /// Hiragana, katakana and their extensions, and half-width katakana.
  public static func isKana(_ scalar: Unicode.Scalar) -> Bool {
    switch scalar.value {
    case 0x3040...0x30FF, 0x31F0...0x31FF, 0xFF66...0xFF9F: true
    default: false
    }
  }

  /// CJK unified ideographs, their extensions and the compatibility block.
  public static func isHan(_ scalar: Unicode.Scalar) -> Bool {
    switch scalar.value {
    case 0x3400...0x4DBF, 0x4E00...0x9FFF, 0xF900...0xFAFF, 0x20000...0x2FA1F: true
    default: false
    }
  }

  /// Kana, Chinese characters, CJK punctuation (。、「」) and full-width forms (！？).
  public static func contains(_ scalar: Unicode.Scalar) -> Bool {
    switch scalar.value {
    case 0x3000...0x303F, 0xFF01...0xFF65: true
    default: isKana(scalar) || isHan(scalar)
    }
  }

  /// Whether a character belongs to one of these scripts, read by its first scalar.
  public static func contains(_ character: Character) -> Bool {
    character.unicodeScalars.first.map(contains) ?? false
  }

  /// The language a text is written in when it is written in these scripts: Japanese when it
  /// has kana, Chinese when it has Chinese characters and no kana, nil when most of its
  /// letters are in neither (a Latin, Hangul or Arabic text with a stray character).
  public static func language(of text: String) -> LanguageCode? {
    var kana = 0
    var han = 0
    var letters = 0
    for scalar in text.unicodeScalars where scalar.properties.isAlphabetic {
      letters += 1
      if isKana(scalar) {
        kana += 1
      } else if isHan(scalar) {
        han += 1
      }
    }
    guard letters > 0, Double(kana + han) / Double(letters) >= 0.5 else { return nil }
    return kana > 0 ? "ja" : "zh"
  }
}
