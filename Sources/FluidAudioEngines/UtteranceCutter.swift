import Foundation

/// Cuts a stream into utterances from Silero's speech probability for each 256 ms chunk, the
/// way the streaming bench's `parakeet-v3-chunked-smart-250` row measured it (595e755): that
/// row now cuts with this type, so the logic measured is the logic shipped.
///
/// Speech starts on a chunk at 0.5 or more and ends once chunks fall below 0.35: FluidAudio's
/// `VadManager.processStreamingChunk` state machine, written out here so it runs on numbers
/// alone. Its silence clock starts at the end of the first quiet chunk, so 0.25 s ends an
/// utterance on the second quiet chunk, 256 to 512 ms after the last word. A chunk between
/// 0.35 and 0.5 neither starts the clock nor stops it.
///
/// An utterance that reaches 12 s is cut in the middle of its quietest chunk among those ending
/// in the last 3 s, the earliest of them where several tie, and what follows stays open as the
/// next utterance. Ties are common: Silero reads exactly 1.0 on most chunks of confident speech
/// (74 % of FLEURS French), and a flat window is cut at its first chunk, about 9 s in, as the
/// bench measured. So a soft cut always comes first, and the 15 s cap is a guarantee that no
/// path reaches rather than a cut that happens.
///
/// A cut is held until what follows it is known to reach 0.3 s. When the utterance ends sooner,
/// that remainder joins the utterance before it instead of being read alone: padded to a second,
/// a 0.23 s scrap of a word comes back from Parakeet as invented words. A remainder is read on
/// its own, short or not, where joining it would break the cap. The wait is
/// a chunk or two, but chunks between 0.35 and 0.5 after a quiet one leave it undecided, so a
/// cut goes out after a second regardless and the next utterance's text is not held up by it.
///
/// Sample indices count from the first sample pushed; one chunk is 4096 samples at 16 kHz.
struct UtteranceCutter {
  enum Event: Equatable, Sendable {
    /// An utterance opened at this sample: speech started, or a cut left a remainder.
    case opened(Int)
    /// The utterance that opened at the range's start closed over it. Empty, rarely, when a cut
    /// went out after its longest wait and the silence that ended the remainder began before
    /// the cut: there is nothing to read.
    case closed(Range<Int>)
  }

  static let sampleRate = 16_000
  /// What Silero reads per call.
  static let chunkSamples = 4_096
  /// Speech starts on a chunk at this probability or more.
  static let speechThreshold: Float = 0.5
  /// And ends on chunks below this one.
  static let silenceThreshold: Float = 0.35
  /// The silence that closes an utterance: 0.25 s.
  static let closingSilenceSamples = 4_000
  /// Kept before the first speech chunk and after the last: 100 ms.
  static let paddingSamples = 1_600
  /// An open utterance this long, 12 s, is cut at its quietest chunk...
  static let softCutSamples = 12 * sampleRate
  /// ...among those ending in the last 3 s.
  static let softCutWindowSamples = 3 * sampleRate
  /// No utterance runs past 15 s, Parakeet v3's window, so the engine never splits one again.
  static let maxUtteranceSamples = 15 * sampleRate
  /// What follows a soft cut joins the utterance before it unless it reaches 0.3 s.
  static let fragmentSamples = 4_800
  /// The longest a cut is held waiting to know, 1 s.
  static let maxHoldSamples = 16_000

  /// A cut made and not yet emitted: the utterance before it, whether it was the cap's, and
  /// how many samples had been pushed when it was made.
  private struct HeldCut {
    let range: Range<Int>
    let capped: Bool
    let madeAt: Int
  }

  /// Samples pushed so far.
  private(set) var processed = 0
  /// Speech seen and not yet ended, in the VAD's own sense: cuts do not reset it.
  private var triggered = false
  /// The end of the first quiet chunk of a silence that may close the utterance.
  private var silenceStart: Int?
  /// Where the open utterance starts: the remainder's start when a cut is held.
  private var start: Int?
  private var held: HeldCut?
  /// The end of the last closed utterance, which no new one starts before.
  private var lastEnd = 0
  /// The open utterance's chunks: each one's end and probability.
  private var chunks: [(end: Int, probability: Float)] = []

  /// The cuts made so far, at the quietest chunk and at the cap, and the remainders joined back.
  private(set) var softCuts = 0
  private(set) var hardCuts = 0
  private(set) var joinedFragments = 0

  /// Where the utterance not yet closed starts, held cut included; nil when there is none.
  var openStart: Int? { held?.range.lowerBound ?? start }

  /// The earliest sample a later event can name: audio before it is no longer needed.
  var keepFrom: Int { openStart ?? max(lastEnd, processed - Self.paddingSamples) }

  /// One chunk's speech probability. `count` is its length in samples: a whole chunk, except
  /// the last of a stream.
  mutating func push(_ probability: Float, count: Int = chunkSamples) -> [Event] {
    processed += count
    var events: [Event] = []

    // FluidAudio's hysteresis.
    if probability >= Self.speechThreshold {
      silenceStart = nil
      if !triggered {
        triggered = true
        let at = max(lastEnd, processed - count - Self.paddingSamples, 0)
        start = at
        events.append(.opened(at))
      }
    } else if probability < Self.silenceThreshold, triggered {
      let silence = silenceStart ?? processed
      silenceStart = silence
      if processed - silence >= Self.closingSilenceSamples {
        events += close(at: silence + Self.paddingSamples - count)
      }
    }

    guard let open = start else { return events }
    chunks.append((processed, probability))

    // Unreachable while the soft cut always fires at 12 s, and kept so that no later change
    // to it can let an utterance outgrow v3's window.
    if held == nil, processed - open >= Self.maxUtteranceSamples {
      let cut = open + Self.maxUtteranceSamples
      held = HeldCut(range: open..<cut, capped: true, madeAt: processed)
      start = cut
    }
    if held == nil, processed - open >= Self.softCutSamples {
      let window = chunks.filter {
        $0.end > processed - Self.softCutWindowSamples && $0.end - Self.chunkSamples >= open
      }
      // `min(by:)` keeps the first of equal minima: the earliest chunk of a flat window.
      if let quietest = window.min(by: { $0.probability < $1.probability }) {
        let cut = quietest.end - Self.chunkSamples / 2
        if cut > open {
          held = HeldCut(range: open..<cut, capped: false, madeAt: processed)
          start = cut
        }
      }
    }

    // A held cut goes out once the remainder cannot end short: the soonest the utterance can
    // close is on a silence already started, or on the next chunk being quiet.
    if let cut = held, let remainder = start {
      let soonest =
        silenceStart.map { $0 + Self.paddingSamples - Self.chunkSamples }
        ?? processed + Self.paddingSamples
      if soonest - remainder >= Self.fragmentSamples
        || processed - cut.madeAt >= Self.maxHoldSamples
      {
        events += release(cut, remainder: remainder)
      }
    }

    if let floor = start { chunks.removeAll { $0.end <= floor } }
    return events
  }

  /// The end of the audio: what is open closes at `end`, the last sample fed.
  mutating func finish(at end: Int) -> [Event] {
    let events = triggered ? close(at: end) : []
    processed = max(processed, end)
    return events
  }

  /// The utterance ends at `end`, joining a held cut's short remainder back.
  private mutating func close(at end: Int) -> [Event] {
    defer {
      triggered = false
      silenceStart = nil
      start = nil
      held = nil
      chunks.removeAll()
    }
    guard let open = start else { return [] }
    // Empty only when a released cut's remainder is ended by a silence that began before it.
    guard let cut = held else {
      lastEnd = max(open, end)
      return [.closed(open..<lastEnd)]
    }
    if !cut.capped, end - open < Self.fragmentSamples,
      end - cut.range.lowerBound <= Self.maxUtteranceSamples
    {
      joinedFragments += 1
      lastEnd = max(open, end)
      return [.closed(cut.range.lowerBound..<lastEnd)]
    }
    // A remainder can be empty: the silence that ends it began before the cut.
    guard end > open else {
      tally(cut)
      lastEnd = cut.range.upperBound
      return [.closed(cut.range)]
    }
    let events = release(cut, remainder: open)
    lastEnd = end
    return events + [.closed(open..<end)]
  }

  private mutating func release(_ cut: HeldCut, remainder: Int) -> [Event] {
    held = nil
    tally(cut)
    lastEnd = cut.range.upperBound
    return [.closed(cut.range), .opened(remainder)]
  }

  private mutating func tally(_ cut: HeldCut) {
    if cut.capped { hardCuts += 1 } else { softCuts += 1 }
  }
}
