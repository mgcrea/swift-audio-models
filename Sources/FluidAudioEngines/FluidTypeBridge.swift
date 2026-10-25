import FluidAudio
import Foundation
import SpeechTranscription

/// The single place FluidAudio's types become the package's. Copied from Cadence's
/// CadenceEngines at 3edbb15.
///
/// **`SpeechTranscription`'s time type is `TimeInterval` seconds, always, and nothing ever
/// converts one back to `Float`.** `TimedSpeakerSegment` reports `Float` seconds; `Float`
/// carries a 24-bit mantissa, so its ULP is ~0.24 ms at one hour and ~2 ms at ten. A
/// `Double → Float → Double` round trip on a turn boundary would move it by more than the
/// width of a short word, and an aligner's exact-overlap tie-break would stop being
/// deterministic. Cast once, inbound, here, and nowhere else.
enum FluidTypeBridge {

  static func turns(_ segments: [TimedSpeakerSegment]) -> [DiarizedTurn] {
    segments.map {
      DiarizedTurn(
        speakerKey: $0.speakerId,
        start: TimeInterval($0.startTimeSeconds),
        end: TimeInterval($0.endTimeSeconds),
        quality: $0.qualityScore
      )
    }
  }

  /// Parakeet does not return word timings directly: `buildWordTimings` is a free function in
  /// FluidAudio, not a method on the result, and `tokenTimings` is optional and genuinely
  /// arrives nil on some inputs. Returning `[]` rather than throwing is deliberate: a caller
  /// degrades to segment-level attribution, and a coarsely attributed transcript beats no
  /// transcript.
  ///
  /// Note the unqualified call: the FluidAudio module contains a `struct FluidAudio`, so
  /// `FluidAudio.buildWordTimings` resolves against the struct and fails to compile.
  /// Module-qualifying anything from this SDK is a trap.
  static func words(fromTokens tokens: [TokenTiming]?) -> [TimedWord] {
    guard let tokens, !tokens.isEmpty else { return [] }
    return buildWordTimings(from: tokens).map {
      TimedWord(text: $0.word, start: $0.startTime, end: $0.endTime)
    }
  }

  /// Raw token timings, kept as the segment fallback. When word building collapses to nothing
  /// (all-blank tokens, a decoder that emitted no alignable spans) these still carry the text
  /// and rough positions.
  static func words(fromRawTokens tokens: [TokenTiming]?) -> [TimedWord] {
    guard let tokens else { return [] }
    return tokens.map {
      TimedWord(text: $0.token, start: $0.startTime, end: $0.endTime, confidence: $0.confidence)
    }
  }

  /// Maps a language code onto FluidAudio's enum.
  ///
  /// Returns nil for anything the SDK does not know, and the caller passes nil through, which
  /// leaves Parakeet unfiltered rather than failing the job over an unrecognized hint.
  static func language(_ code: LanguageCode?) -> Language? {
    guard let code else { return nil }
    return Language(rawValue: code.rawValue)
  }

  /// The hint that keeps Parakeet to the alphabet every expected language shares, or nil
  /// when they share none.
  ///
  /// FluidAudio's `language:` is not a language: v3 has no language token, and the hint only
  /// drops decoder candidates written in another script. So "only French and English" can
  /// stop Cyrillic, never a French word spelled as Spanish. Any Latin language stands for
  /// them all; the one returned is never reported as detected, because `ParakeetEngine`
  /// reports the hint or what `LanguageDetection` reads in the text.
  static func scriptFilter(for expected: Set<LanguageCode>) -> Language? {
    let languages = expected.sorted().map { Language(rawValue: $0.rawValue) }
    guard let first = languages.first ?? nil else { return nil }
    guard languages.allSatisfy({ $0?.script == first.script }) else { return nil }
    return first
  }
}
