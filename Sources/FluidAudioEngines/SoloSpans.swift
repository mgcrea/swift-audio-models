import Foundation
import SpeechTranscription

/// The stretches of a diarization a speaker's voice can be measured from: where they talk
/// alone, long enough to say something about the voice, and short enough to fit one window
/// of pyannote's embedding model.
///
/// Alone because a span two people share embeds as neither of them, and an end-to-end
/// diarizer like Nemotron marks exactly those spans as shared. Pure, so the choice of spans is
/// tested without audio or models.
enum SoloSpans {

  struct Span: Sendable, Hashable {
    var start: TimeInterval
    var end: TimeInterval
    var duration: TimeInterval { end - start }
  }

  /// Under a second, the embedding is mostly the tiling of a syllable or two.
  static let minimum: TimeInterval = 1
  /// pyannote Community-1's window: a longer span is cut into pieces of at most this.
  static let window: TimeInterval = 10
  /// Enough to average out one bad span. The longest are taken, since they hold the most voice.
  static let limit = 20

  /// Longest first; of two as long, the earlier.
  private static func longestFirst(_ lhs: Span, _ rhs: Span) -> Bool {
    lhs.duration != rhs.duration ? lhs.duration > rhs.duration : lhs.start < rhs.start
  }

  /// For each speaker in `turns`, up to `limit` spans of `minimum` to `window` seconds where
  /// nobody else is talking, longest first. A speaker who never talks alone that long is left
  /// out, rather than given a voice measured from somebody else's.
  static func spans(
    in turns: [DiarizedTurn],
    minimum: TimeInterval = minimum,
    window: TimeInterval = window,
    limit: Int = limit
  ) -> [String: [Span]] {
    let bySpeaker = Dictionary(grouping: turns, by: \.speakerKey)
      .mapValues { merged($0.map { Span(start: $0.start, end: $0.end) }) }

    var result: [String: [Span]] = [:]
    for (key, own) in bySpeaker {
      let others = merged(bySpeaker.filter { $0.key != key }.flatMap(\.value))
      // In steps, with the order a named function: as one chain, the compiler on CI's runner
      // gave up type-checking it.
      let alone: [Span] = subtracting(others, from: own).filter { $0.duration >= minimum }
      let windows: [Span] = alone.flatMap { split($0, window: window) }
      let pieces = windows.sorted(by: longestFirst).prefix(limit)
      if !pieces.isEmpty { result[key] = Array(pieces) }
    }
    return result
  }

  /// Sorted, with overlapping and touching spans joined.
  static func merged(_ spans: [Span]) -> [Span] {
    var result: [Span] = []
    for span in spans.filter({ $0.end > $0.start }).sorted(by: { $0.start < $1.start }) {
      if let last = result.last, span.start <= last.end {
        result[result.count - 1].end = max(last.end, span.end)
      } else {
        result.append(span)
      }
    }
    return result
  }

  /// `spans` with every moment covered by `cuts` removed. Both sorted and merged.
  static func subtracting(_ cuts: [Span], from spans: [Span]) -> [Span] {
    var result: [Span] = []
    for span in spans {
      var start = span.start
      for cut in cuts where cut.end > start && cut.start < span.end {
        if cut.start > start { result.append(Span(start: start, end: cut.start)) }
        start = max(start, cut.end)
      }
      if start < span.end { result.append(Span(start: start, end: span.end)) }
    }
    return result
  }

  /// Equal pieces of at most `window`, so a 12 s span gives two of 6 s rather than one of 10
  /// and a 2 s scrap that would fall under `minimum`.
  static func split(_ span: Span, window: TimeInterval) -> [Span] {
    let count = max(1, Int((span.duration / window).rounded(.up)))
    let length = span.duration / Double(count)
    return (0..<count).map {
      Span(start: span.start + Double($0) * length, end: span.start + Double($0 + 1) * length)
    }
  }
}
