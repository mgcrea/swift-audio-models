import Foundation
import Testing

/// What basic-pitch 0.4.0's own Python made of a synthetic clip
/// (Scripts/make_basic_pitch_fixture.py).
enum BasicPitchFixture {
  struct Expected: Decodable {
    let frameCount: Int
    let minNoteFrames: Int
    /// [startFrame, endFrame, pitch, amplitude, startSeconds, endSeconds], sorted.
    let notes: [[Double]]
  }

  static let folder = Bundle.module.url(
    forResource: "basic-pitch", withExtension: nil, subdirectory: "Fixtures")!

  static func floats(_ name: String) throws -> [Float] {
    let data = try Data(contentsOf: folder.appending(path: name))
    return data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
  }

  static func clip() throws -> [Float] { try floats("clip.f32") }
  static func frames() throws -> [Float] { try floats("note.f32") }
  static func onsets() throws -> [Float] { try floats("onset.f32") }

  /// Dense random activations and Python's notes for them: [startFrame, endFrame, pitch,
  /// amplitude], sorted.
  struct Dense: Decodable {
    let frameCount: Int
    let notes: [[Double]]
  }

  static func dense() throws -> (Dense, frames: [Float], onsets: [Float]) {
    let dense = try JSONDecoder().decode(
      Dense.self, from: Data(contentsOf: folder.appending(path: "dense-notes.json")))
    return (dense, try floats("dense-note.f32"), try floats("dense-onset.f32"))
  }

  static func expected() throws -> Expected {
    try JSONDecoder().decode(
      Expected.self, from: Data(contentsOf: folder.appending(path: "notes.json")))
  }
}

@Suite("Basic Pitch fixture")
struct BasicPitchFixtureTests {
  @Test func itHoldsWhatTheScriptWrote() throws {
    let expected = try BasicPitchFixture.expected()
    #expect(try BasicPitchFixture.clip().count == 8 * 22_050)
    #expect(try BasicPitchFixture.frames().count == expected.frameCount * 88)
    #expect(try BasicPitchFixture.onsets().count == expected.frameCount * 88)
    #expect(expected.minNoteFrames == 7)
    #expect(!expected.notes.isEmpty)
  }
}
