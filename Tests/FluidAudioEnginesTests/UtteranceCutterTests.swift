import Testing

@testable import FluidAudioEngines

/// The cutter on speech probabilities alone, one per 256 ms chunk: no audio and no model.
@Suite("Utterance cutter")
struct UtteranceCutterTests {
  static let chunk = UtteranceCutter.chunkSamples
  static let padding = UtteranceCutter.paddingSamples

  /// Every event and the index of the chunk whose push returned it, then what `finish` returns
  /// at the end of the audio, tagged with the chunk count.
  static func cut(_ probabilities: [Float], finish: Bool = true) -> [(
    chunk: Int, event: UtteranceCutter.Event
  )] {
    var cutter = UtteranceCutter()
    var events: [(Int, UtteranceCutter.Event)] = []
    for (index, probability) in probabilities.enumerated() {
      events += cutter.push(probability).map { (index, $0) }
    }
    if finish {
      events += cutter.finish(at: probabilities.count * chunk).map { (probabilities.count, $0) }
    }
    return events
  }

  static func closed(_ events: [(chunk: Int, event: UtteranceCutter.Event)]) -> [Range<Int>] {
    events.compactMap {
      if case .closed(let range) = $0.event { range } else { nil }
    }
  }

  @Test func silenceOpensNothing() {
    #expect(Self.cut([Float](repeating: 0.1, count: 40)).isEmpty)
  }

  /// 12 chunks are 3.07 s. The utterance starts 100 ms before the first speech chunk, clamped
  /// at 0, and ends 100 ms after the last. It closes on the second quiet chunk, the first
  /// whose end is 0.25 s or more past the end of the first.
  @Test func aPauseClosesTheUtterance() {
    let speech = [Float](repeating: 0.9, count: 12)
    let quiet = [Float](repeating: 0.1, count: 4)

    let atZero = Self.cut(speech + quiet)
    #expect(atZero.count == 2)
    #expect(atZero.first?.chunk == 0)
    #expect(atZero.first?.event == .opened(0))
    #expect(atZero.last?.chunk == 13)
    #expect(atZero.last?.event == .closed(0..<(12 * Self.chunk + Self.padding)))

    let later = Self.cut(quiet + speech + quiet)
    #expect(later.count == 2)
    #expect(later.first?.chunk == 4)
    #expect(later.first?.event == .opened(4 * Self.chunk - Self.padding))
    #expect(later.last?.chunk == 17)
    #expect(
      later.last?.event
        == .closed((4 * Self.chunk - Self.padding)..<(16 * Self.chunk + Self.padding)))
  }

  /// 55 chunks (14.08 s) of speech whose only dip is chunk 41 (10.50-10.75 s), at 0.4, inside
  /// the VAD's hysteresis so the VAD itself does nothing with it. The utterance reaches 12 s on
  /// chunk 46 and is cut in the middle of chunk 41, as the bench measured it (595e755). What
  /// follows stays open and closes at the pause.
  @Test func aLongUtteranceIsCutAtItsQuietestChunk() {
    var probabilities = [Float](repeating: 0.9, count: 55)
    probabilities[41] = 0.4
    probabilities += [Float](repeating: 0.1, count: 4)
    let cut = 42 * Self.chunk - Self.chunk / 2
    let events = Self.cut(probabilities)
    #expect(events.map(\.chunk) == [0, 46, 46, 56])
    #expect(
      events.map(\.event) == [
        .opened(0), .closed(0..<cut), .opened(cut), .closed(cut..<(55 * Self.chunk + Self.padding)),
      ])
  }

  /// Flat speech, 79 chunks (20.2 s) at 0.9 like Silero's run of exact 1.0s on confident
  /// speech: every chunk ties, so the cut falls at the first chunk of the window, chunk 35,
  /// 9.09 s in, as round 3 measured. The rest closes at the pause, and nothing passes 15 s.
  @Test func nothingRunsPastTheCap() {
    let probabilities =
      [Float](repeating: 0.9, count: 79) + [Float](repeating: 0.1, count: 4)
    let cut = 36 * Self.chunk - Self.chunk / 2
    let events = Self.cut(probabilities)
    #expect(events.map(\.chunk) == [0, 46, 46, 80])
    #expect(
      events.map(\.event) == [
        .opened(0), .closed(0..<cut), .opened(cut), .closed(cut..<(79 * Self.chunk + Self.padding)),
      ])
    #expect((9 * 16_000..<12 * 16_000).contains(cut))
    #expect(Self.closed(events).allSatisfy { $0.count <= UtteranceCutter.maxUtteranceSamples })
  }

  /// No path reaches the cap: the soft cut fires once an utterance reaches 12 s, a held cut
  /// waits a second at most, and a joined remainder adds under 0.3 s. Over long random runs,
  /// flat ones included, no cut is the cap's and no utterance passes 15 s.
  @Test func theCapIsNeverReached() {
    var random = SplitMix(seed: 0xCA9)
    for _ in 0..<100 {
      var cutter = UtteranceCutter()
      var longest = 0
      for _ in 0..<60 {
        let length = Int(random.next() % 200) + 1
        let level: Float =
          switch random.next() % 4 {
          case 0: 0.1
          case 1: 1.0
          case 2: 0.4
          default: -1
          }
        for _ in 0..<length {
          let probability = level >= 0 ? level : Float(random.next() % 1_000) / 1_000
          for case .closed(let range) in cutter.push(probability) {
            longest = max(longest, range.count)
          }
        }
      }
      for case .closed(let range) in cutter.finish(at: cutter.processed) {
        longest = max(longest, range.count)
      }
      #expect(cutter.hardCuts == 0)
      #expect(longest <= UtteranceCutter.maxUtteranceSamples)
    }
  }

  /// The quietest chunk is the last before a pause, so a cut there would leave 0.23 s between
  /// the cut and the end of the utterance: padded to a second and read on its own, it invents
  /// words. It joins the utterance before it instead.
  @Test func aSoftCutLeavesNoFragment() {
    var probabilities = [Float](repeating: 0.9, count: 47)
    probabilities[46] = 0.6
    probabilities += [Float](repeating: 0.1, count: 4)
    let events = Self.cut(probabilities)
    #expect(events.map(\.event) == [.opened(0), .closed(0..<(47 * Self.chunk + Self.padding))])
  }

  /// An open utterance closes where the audio ends.
  @Test func finishClosesWhatIsOpen() {
    var cutter = UtteranceCutter()
    for _ in 0..<12 { _ = cutter.push(0.9) }
    #expect(cutter.openStart == 0)
    #expect(cutter.finish(at: 12 * Self.chunk + 1_000) == [.closed(0..<(12 * Self.chunk + 1_000))])
    #expect(cutter.openStart == nil)
    #expect(cutter.finish(at: 13 * Self.chunk).isEmpty)
  }

  /// A cut whose remainder stays undecided goes out after a second. Here the quietest chunk was
  /// the first of a silence, and chunks between the thresholds keep that silence from closing
  /// the utterance or being broken: once it closes, the remainder ended before the cut.
  @Test func aCutIsHeldASecondAtMost() {
    var probabilities = [Float](repeating: 0.9, count: 46)
    probabilities += [0.1, 0.4, 0.4, 0.4, 0.4, 0.1]
    let cut = 47 * Self.chunk - Self.chunk / 2
    let events = Self.cut(probabilities)
    #expect(events.map(\.chunk) == [0, 50, 50, 51])
    #expect(
      events.map(\.event) == [.opened(0), .closed(0..<cut), .opened(cut), .closed(cut..<cut)])
  }

  /// Random runs of speech and silence, long enough for soft cuts and flat enough for the cap:
  /// the closed ranges never overlap or pass the cap, each starts where an `opened` said it
  /// would, and together they hold every speech chunk.
  @Test func noSampleIsLostOrRepeated() {
    var random = SplitMix(seed: 0x5EED)
    for _ in 0..<300 {
      var probabilities: [Float] = []
      while probabilities.count < 1_500 {
        let length = Int(random.next() % 90) + 1
        switch random.next() % 5 {
        case 0: probabilities += [Float](repeating: 0.1, count: length)
        case 1: probabilities += [Float](repeating: 0.95, count: length)
        default:
          // Anywhere from 0 to 1, so the VAD's hysteresis band is crossed both ways.
          probabilities += (0..<length).map { _ in Float(random.next() % 1_000) / 1_000 }
        }
      }
      let events = Self.cut(probabilities)
      var open: Int?
      var previous = 0
      var ranges: [Range<Int>] = []
      for (_, event) in events {
        switch event {
        case .opened(let at):
          #expect(open == nil)
          open = at
        case .closed(let range):
          #expect(range.lowerBound == open)
          #expect(range.lowerBound >= previous)
          #expect(range.count <= UtteranceCutter.maxUtteranceSamples, "\(range)")
          previous = range.upperBound
          ranges.append(range)
          open = nil
        }
      }
      #expect(open == nil)
      for (index, probability) in probabilities.enumerated()
      where probability >= UtteranceCutter.speechThreshold {
        let samples = (index * Self.chunk)..<((index + 1) * Self.chunk)
        let covered = ranges.filter { $0.overlaps(samples) }
          .reduce(0) { $0 + $1.clamped(to: samples).count }
        #expect(covered == Self.chunk, "chunk \(index)")
      }
    }
  }
}

/// A seeded generator, so a failure replays.
struct SplitMix: RandomNumberGenerator {
  var state: UInt64
  init(seed: UInt64) { state = seed }
  mutating func next() -> UInt64 {
    state &+= 0x9E37_79B9_7F4A_7C15
    var z = state
    z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
    z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
    return z ^ (z >> 31)
  }
}
