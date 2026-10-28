/// Notes as a player hears chords rather than as a transcriber hears keys. Basic Pitch ends
/// each note when its own key fades, so a pedalled chord comes out with its upper tones cut
/// short, and it hears quiet harmonics of held notes as notes of their own. This snaps each
/// chord's tones onto one start, lets them ring together until the next chord, and drops the
/// quiet notes that sit at a harmonic of a louder one still sounding, or that are short and
/// quiet beside what sounds around them. Notes outside chords that are as loud as their
/// surroundings, a melody, are left as they were. Not in basic-pitch.
public struct ChordCleanup: Sendable, Equatable {
  /// Notes starting within this many seconds of a group's first note join the group.
  public var chordWindow: Double
  /// A group of at least this many notes is a chord.
  public var chordSize: Int
  /// Outside a chord, a note at a harmonic of a louder note still sounding is a ghost when it
  /// is quieter than this share of it.
  public var harmonicShare: Float
  /// Outside a chord, a note shorter than `shortLength` is a ghost when it is quieter than
  /// this share of the loudest note sounding as it starts. In a chord, a tone at a harmonic
  /// is one when it is quieter than this share of the note under it.
  public var quietShare: Float
  public var shortLength: Double

  public init(
    chordWindow: Double = 0.060, chordSize: Int = 3, harmonicShare: Float = 0.7,
    quietShare: Float = 0.6, shortLength: Double = 0.250
  ) {
    self.chordWindow = chordWindow
    self.chordSize = chordSize
    self.harmonicShare = harmonicShare
    self.quietShare = quietShare
    self.shortLength = shortLength
  }

  /// Semitones above a note where its harmonics fall: the octave, twelfth, two octaves, and
  /// the seventeenth and nineteenth above.
  static let harmonics: Set<Int> = [12, 19, 24, 28, 31]
  /// How early another note may start and still count as sounding when one starts.
  static let sounding = 0.030

  public func apply(to notes: [TranscribedNote]) -> [TranscribedNote] {
    let sorted = notes.sorted { ($0.start, $0.pitch) < ($1.start, $1.pitch) }
    var groups: [[Int]] = []
    for (i, note) in sorted.enumerated() {
      if let first = groups.last?.first, note.start - sorted[first].start < chordWindow {
        groups[groups.count - 1].append(i)
      } else {
        groups.append([i])
      }
    }
    let chordStarts = groups.filter { $0.count >= chordSize }.map { sorted[$0[0]].start }

    var kept: [TranscribedNote] = []
    for group in groups {
      let isChord = group.count >= chordSize
      let pitches = Set(group.map { sorted[$0].pitch })
      let start = sorted[group[0]].start
      let next = chordStarts.first { $0 > start } ?? .infinity
      let end = min(group.map { sorted[$0].end }.max()!, next)
      for i in group {
        let note = sorted[i]
        let around = sorted.indices.filter {
          $0 != i && sorted[$0].start <= note.start + Self.sounding && sorted[$0].end > note.start
        }.map { sorted[$0] }
        // Struck with a chord, a tone at a harmonic is more often the chord's own (an added
        // ninth over its fifth), so it must be quieter still to go.
        let share = isChord ? quietShare : harmonicShare
        let ghostHarmonic = around.contains {
          Self.harmonics.contains(Int(note.pitch) - Int($0.pitch))
            && note.amplitude < share * $0.amplitude
        }
        if isChord {
          // An octave doubled in the chord is its voicing, whatever its loudness.
          if ghostHarmonic && !pitches.contains(note.pitch &- 12) { continue }
          kept.append(
            TranscribedNote(start: start, end: end, pitch: note.pitch, amplitude: note.amplitude))
        } else {
          let loudest = around.map(\.amplitude).max() ?? 0
          if ghostHarmonic { continue }
          if note.duration < shortLength && note.amplitude < quietShare * loudest { continue }
          kept.append(note)
        }
      }
    }

    // A key snapped onto a start while it still sounds is one note, not two.
    var merged: [TranscribedNote] = []
    for note in kept.sorted(by: { ($0.pitch, $0.start) < ($1.pitch, $1.start) }) {
      if let last = merged.last, last.pitch == note.pitch, note.start < last.end - 0.020 {
        merged[merged.count - 1] = TranscribedNote(
          start: last.start, end: max(last.end, note.end), pitch: last.pitch,
          amplitude: max(last.amplitude, note.amplitude))
      } else {
        merged.append(note)
      }
    }
    return merged.sorted { ($0.start, $0.pitch) < ($1.start, $1.pitch) }
  }
}
