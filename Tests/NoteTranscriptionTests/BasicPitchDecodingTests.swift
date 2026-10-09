import Foundation
import Testing

@testable import NoteTranscription

/// basic-pitch's note_creation.py and this port, on the same activations.
@Suite("Basic Pitch decoding")
struct BasicPitchDecodingTests {
  @Test func eightyMillisecondsIsSevenFrames() throws {
    #expect(BasicPitchDecoding.minimumNoteFrames(0.080) == 7)
    #expect(try BasicPitchFixture.expected().minNoteFrames == 7)
  }

  /// model_frames_to_time, with its per-window correction, at every note boundary.
  @Test func framesTurnIntoPythonsSeconds() throws {
    for note in try BasicPitchFixture.expected().notes {
      #expect(abs(BasicPitchDecoding.time(ofFrame: Int(note[0])) - note[4]) < 1e-9)
      #expect(abs(BasicPitchDecoding.time(ofFrame: Int(note[1])) - note[5]) < 1e-9)
    }
  }

  /// The heart of the port: Python's activations in, Python's notes out, frame for frame.
  @Test func pythonsActivationsGivePythonsNotes() throws {
    let expected = try BasicPitchFixture.expected()
    let notes = BasicPitchDecoding.frameNotes(
      frames: try BasicPitchFixture.frames(), onsets: try BasicPitchFixture.onsets(),
      frameCount: expected.frameCount, options: .default
    ).sorted { ($0.start, $0.end, $0.pitch) < ($1.start, $1.end, $1.pitch) }
    #expect(notes.count == expected.notes.count)
    for (note, row) in zip(notes, expected.notes) {
      #expect(note.start == Int(row[0]))
      #expect(note.end == Int(row[1]))
      #expect(note.pitch == Int(row[2]))
      #expect(abs(note.amplitude - row[3]) < 1e-5)
    }
  }

  /// Thousands of notes, most from the melodia pass: the search for the loudest energy left
  /// takes the same peak as np.argmax every time.
  @Test func denseActivationsGivePythonsNotes() throws {
    let (dense, frames, onsets) = try BasicPitchFixture.dense()
    let notes = BasicPitchDecoding.frameNotes(
      frames: frames, onsets: onsets, frameCount: dense.frameCount, options: .default
    ).sorted { ($0.start, $0.end, $0.pitch) < ($1.start, $1.end, $1.pitch) }
    #expect(notes.count == dense.notes.count)
    let differing = zip(notes, dense.notes).filter { note, row in
      note.start != Int(row[0]) || note.end != Int(row[1]) || note.pitch != Int(row[2])
        || abs(note.amplitude - row[3]) >= 1e-5
    }
    #expect(differing.isEmpty, "first: \(String(describing: differing.first))")
  }

  @Test func notesComeOutInSecondsWithVelocities() throws {
    let expected = try BasicPitchFixture.expected()
    let output = BasicPitchOutput(
      frameCount: expected.frameCount, frames: try BasicPitchFixture.frames(),
      onsets: try BasicPitchFixture.onsets())
    let notes = BasicPitchDecoding.notes(output, options: .default)
    #expect(notes.count == expected.notes.count)
    #expect(notes == notes.sorted { ($0.start, $0.pitch) < ($1.start, $1.pitch) })
    for note in notes {
      #expect(note.end > note.start)
      #expect((1...127).contains(note.velocity))
    }
  }

  /// One key held for twenty frames with one onset: one note, exactly where it was put.
  @Test func oneHeldKeyIsOneNote() {
    let n = 60
    var frames = [Float](repeating: 0, count: n * 88)
    var onsets = [Float](repeating: 0, count: n * 88)
    for t in 10..<30 { frames[t * 88 + 48] = 0.9 }
    onsets[10 * 88 + 48] = 0.8
    let notes = BasicPitchDecoding.frameNotes(
      frames: frames, onsets: onsets, frameCount: n, options: .default)
    #expect(notes.count == 1)
    #expect(notes.first?.start == 10)
    #expect(notes.first?.end == 30)
    #expect(notes.first?.pitch == 69)
    #expect(abs((notes.first?.amplitude ?? 0) - 0.9) < 1e-6)
    let note = TranscribedNote(start: 0, end: 1, pitch: 69, amplitude: 0.9)
    #expect(note.velocity == 114)
  }

  /// Basic Pitch divides by zero on silence (no rise anywhere) and gets NaN, which no onset
  /// passes; the port must give no notes rather than crash or invent some.
  @Test func silenceGivesNoNotes() {
    let n = 100
    let zeros = [Float](repeating: 0, count: n * 88)
    #expect(
      BasicPitchDecoding.frameNotes(frames: zeros, onsets: zeros, frameCount: n, options: .default)
        .isEmpty)
    #expect(
      BasicPitchDecoding.frameNotes(frames: [], onsets: [], frameCount: 0, options: .default)
        .isEmpty)
  }

  /// Six minutes of busy activations: the melodia pass searches the whole grid once per note,
  /// which must stay quick even in a debug build.
  @Test func sixMinutesOfActivationsDecodeQuickly() {
    let n = 31_000
    var generator = SystemRandomNumberGenerator()
    var frames = [Float](repeating: 0, count: n * 88)
    for i in stride(from: 0, to: frames.count, by: 7) {
      frames[i] = Float.random(in: 0...1, using: &generator)
    }
    let onsets = [Float](repeating: 0, count: n * 88)
    let clock = ContinuousClock()
    let elapsed = clock.measure {
      _ = BasicPitchDecoding.frameNotes(
        frames: frames, onsets: onsets, frameCount: n, options: .default)
    }
    #expect(elapsed < .seconds(30), "took \(elapsed)")
  }
}
