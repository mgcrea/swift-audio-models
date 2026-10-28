import Testing

@testable import NoteTranscription

/// Notes as the intro of "Je suis" came out of Basic Pitch: chords whose tones start a few
/// milliseconds apart and stop at different times, and quiet ghosts between them.
@Suite("Chord cleanup")
struct ChordCleanupTests {
  func note(_ start: Double, _ end: Double, _ pitch: UInt8, _ amplitude: Float = 0.6)
    -> TranscribedNote
  {
    TranscribedNote(start: start, end: end, pitch: pitch, amplitude: amplitude)
  }

  /// A B minor chord, its tones starting within 11 ms and stopping between 0.77 and 1.62 s,
  /// then a D major one at 1.60 s: the first rings until the second.
  @Test func aChordsTonesStartTogetherAndRingUntilTheNextChord() {
    let notes = [
      note(0.372, 0.767, 66), note(0.372, 1.394, 62), note(0.383, 1.080, 59),
      note(0.383, 1.556, 47), note(0.383, 1.625, 54),
      note(1.602, 1.892, 57), note(1.614, 2.382, 62), note(1.614, 2.858, 45),
      note(1.625, 2.823, 54),
    ]
    let cleaned = ChordCleanup().apply(to: notes)
    let first = cleaned.filter { $0.start < 1 }
    #expect(first.map(\.pitch).sorted() == [47, 54, 59, 62, 66])
    #expect(first.allSatisfy { $0.start == 0.372 && $0.end == 1.602 }, "\(first)")
    let second = cleaned.filter { $0.start > 1 }
    #expect(second.allSatisfy { $0.start == 1.602 && $0.end == 2.858 }, "\(second)")
  }

  /// A5, the third harmonic of a D4 still sounding, heard quietly between two chords.
  @Test func aQuietHarmonicOfAHeldNoteIsDropped() {
    let notes = [
      note(0.372, 1.394, 62, 0.57), note(0.372, 1.0, 59), note(0.383, 1.3, 54),
      note(0.789, 1.056, 81, 0.36),
    ]
    #expect(!ChordCleanup().apply(to: notes).contains { $0.pitch == 81 })
  }

  /// Between chords, a short quiet blip goes; a note as loud as what sounds around it, a
  /// melody note, stays as it was.
  @Test func aShortQuietNoteGoesAndAMelodyNoteStays() {
    let chord = [note(0, 2, 47, 0.7), note(0, 2, 54, 0.7), note(0, 2, 59, 0.7)]
    let blip = note(0.5, 0.6, 64, 0.3)
    let melody = note(1.0, 1.2, 71, 0.6)
    let cleaned = ChordCleanup().apply(to: chord + [blip, melody])
    #expect(!cleaned.contains(blip))
    #expect(cleaned.contains(melody))
  }

  /// An octave doubled inside a chord is a voicing, not a harmonic, even when it is quieter.
  @Test func anOctaveInsideAChordStays() {
    let notes = [note(0, 1, 47, 0.7), note(0, 1, 54, 0.7), note(0, 1, 59, 0.3)]
    #expect(ChordCleanup().apply(to: notes).count == 3)
  }

  /// The D chord at 2.85 s: its E4 is A2's third harmonic and two thirds as loud, but struck
  /// with the chord it is the chord's added ninth. In a chord a harmonic goes only when quieter
  /// than `quietShare` of the note under it.
  @Test func aChordToneAtAHarmonicStaysUnlessMuchQuieter() {
    let chord = [note(2.846, 4, 38, 0.63), note(2.857, 4, 45, 0.67), note(2.857, 4, 50, 0.45)]
    let ninth = note(2.846, 3.2, 64, 0.45)
    #expect(ChordCleanup().apply(to: chord + [ninth]).contains { $0.pitch == 64 })
    let ghost = note(2.846, 3.2, 64, 0.30)
    #expect(!ChordCleanup().apply(to: chord + [ghost]).contains { $0.pitch == 64 })
  }

  /// Two notes together are not a chord: their times are left alone.
  @Test func twoNotesAreNotAChord() {
    let notes = [note(0, 0.5, 60), note(0.02, 0.9, 64)]
    #expect(ChordCleanup().apply(to: notes) == notes)
  }

  /// Two chords that both hold a D4, snapped onto the same start, give one D4.
  @Test func tonesSnappedOntoOneAnotherBecomeOne() {
    let notes = [
      note(0, 1, 50), note(0.01, 1, 54), note(0.02, 1, 57), note(0.03, 0.5, 50),
    ]
    let d3 = ChordCleanup().apply(to: notes).filter { $0.pitch == 50 }
    #expect(d3.count == 1)
    #expect(d3.first?.start == 0 && d3.first?.end == 1)
  }

  @Test func noNotesGiveNoNotes() {
    #expect(ChordCleanup().apply(to: []).isEmpty)
  }
}
