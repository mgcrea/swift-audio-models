import AudioModels
import CoreML
import Foundation
import Testing

@testable import NoteTranscription

/// The model through Core ML, on the fixture's clip, against what Python got from the same
/// model on the same samples.
@Suite("Basic Pitch transcriber", .serialized)
struct BasicPitchTranscriberTests {
  /// Windowing, padding and unwrapping as run_inference does them: the same activations,
  /// to float rounding.
  @Test func theModelGivesPythonsActivations() async throws {
    let transcriber = try await BasicPitchTranscriber(computeUnits: .cpuOnly)
    let windows = Updates()
    let output = try transcriber.activations(mono22k: try BasicPitchFixture.clip()) {
      windows.append($0, $1)
    }
    let expected = try BasicPitchFixture.expected()
    #expect(output.frameCount == expected.frameCount)
    let frames = try BasicPitchFixture.frames()
    let onsets = try BasicPitchFixture.onsets()
    let frameError = zip(output.frames, frames).map { abs($0 - $1) }.max() ?? 0
    let onsetError = zip(output.onsets, onsets).map { abs($0 - $1) }.max() ?? 0
    #expect(frameError < 1e-4, "frames off by \(frameError)")
    #expect(onsetError < 1e-4, "onsets off by \(onsetError)")
    #expect(windows.all.last.map { $0.0 == $0.1 } == true)
    #expect(windows.all.last?.1 == 5)
  }

  @Test func onTheCPUItFindsPythonsNotes() async throws {
    let transcriber = try await BasicPitchTranscriber(computeUnits: .cpuOnly)
    let notes = try await transcriber.transcribe(mono22k: try BasicPitchFixture.clip()) { _, _ in }
    let expected = try BasicPitchFixture.expected().notes
    #expect(notes.count == expected.count)
    for row in expected {
      #expect(
        notes.contains {
          Int($0.pitch) == Int(row[2]) && abs($0.start - row[4]) < 1e-6
            && abs($0.end - row[5]) < 1e-6
        }, "missing \(row)")
    }
  }

  /// The Neural Engine computes in FP16. It must find what Python finds: the same pitch,
  /// starting within one frame (11.6 ms), for at least 95% of Python's notes. This test
  /// decides the default compute units.
  @Test func theNeuralEngineFindsWhatPythonFinds() async throws {
    let transcriber = try await BasicPitchTranscriber(computeUnits: .cpuAndNeuralEngine)
    let notes = try await transcriber.transcribe(mono22k: try BasicPitchFixture.clip()) { _, _ in }
    let expected = try BasicPitchFixture.expected().notes
    let found = expected.filter { row in
      notes.contains { Int($0.pitch) == Int(row[2]) && abs($0.start - row[4]) <= 0.0117 }
    }
    #expect(
      Double(found.count) >= 0.95 * Double(expected.count),
      "\(found.count) of \(expected.count)")
  }

  /// What an app hands it: a stem, 44.1 kHz stereo. One second of A4 is one A4.
  @Test func aSecondOfA4IsAnA4() async throws {
    let samples = (0..<44_100).map { i -> Float in
      let t = Double(i) / 44_100
      let envelope = exp(-1.5 * t) * min(1, t / 0.005)
      return Float(
        0.5 * envelope
          * (0..<4).reduce(0.0) { sum, h in
            sum + pow(0.6, Double(h)) * sin(2 * .pi * 440 * Double(h + 1) * t)
          })
    }
    let audio = StereoAudio(left: samples, right: samples)
    #expect(abs(try BasicPitchInput.mono22k(audio).count - 22_050) < 64)
    let transcriber = try await BasicPitchTranscriber()
    let notes = try await transcriber.transcribe(audio) { _, _ in }
    let a4 = try #require(notes.first { $0.pitch == 69 }, "notes: \(notes.map(\.pitch))")
    #expect(a4.start < 0.1)
    #expect(a4.end > 0.6)
  }

  @Test func emptyAudioGivesNoNotes() async throws {
    let transcriber = try await BasicPitchTranscriber()
    #expect(try await transcriber.transcribe(StereoAudio(left: [], right: [])) { _, _ in }.isEmpty)
  }

  /// A stem with nothing pitched in it, Demucs's piano stem of a song with no piano. Digital
  /// silence makes Basic Pitch divide by zero, and hiss far below hearing gives no notes. The
  /// model scales each window to its own loudness, so hiss at -80 dBFS gives Python a few
  /// notes too (2 to 5 on two seconds): it must run, not crash, and give sound notes. Whether
  /// a stem that quiet is worth transcribing is the app's call.
  @Test func nearSilenceGivesNoNotesAndDoesNotCrash() async throws {
    var generator = SystemRandomNumberGenerator()
    func hiss(_ level: Float) -> StereoAudio {
      let samples = (0..<88_200).map { _ in Float.random(in: -level...level, using: &generator) }
      return StereoAudio(left: samples, right: samples)
    }
    let silence = StereoAudio(
      left: [Float](repeating: 0, count: 88_200), right: [Float](repeating: 0, count: 88_200))
    let transcriber = try await BasicPitchTranscriber()
    #expect(try await transcriber.transcribe(silence) { _, _ in }.isEmpty)
    #expect(try await transcriber.transcribe(hiss(1e-6)) { _, _ in }.isEmpty)
    let faint = try await transcriber.transcribe(hiss(1e-4)) { _, _ in }
    #expect(faint.allSatisfy { $0.end > $0.start && (21...108).contains($0.pitch) })
  }

  /// Three seconds of a played C4, then twelve of hiss at -65 dBFS: the rest in a piano stem.
  /// Basic Pitch scales each 2 s window to its own loudness, so it hears notes in the hiss, as
  /// Python does. With a level floor, frames quieter than it give none, and the C4 stays.
  @Test func aLevelFloorSilencesQuietPassages() async throws {
    var state: UInt64 = 7
    let samples = (0..<(15 * 22_050)).map { i -> Float in
      state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
      let hiss = 1e-3 * (Float(state >> 40) / Float(1 << 24) * 2 - 1)
      guard i < 3 * 22_050 else { return hiss }
      let t = Double(i) / 22_050
      let envelope = exp(-0.5 * t) * min(1, t / 0.005)
      let tone = (0..<4).reduce(0.0) { sum, h in
        sum + pow(0.6, Double(h)) * sin(2 * .pi * 261.63 * Double(h + 1) * t)
      }
      return Float(0.4 * envelope * tone) + hiss
    }
    let faithful = try await BasicPitchTranscriber(computeUnits: .cpuOnly)
    let ghosts = try await faithful.transcribe(mono22k: samples) { _, _ in }.filter {
      $0.start > 3.5
    }
    #expect(!ghosts.isEmpty, "Basic Pitch hears notes in hiss; if not, this test proves nothing")

    let gated = try await BasicPitchTranscriber(
      options: BasicPitchOptions(levelFloor: -50), computeUnits: .cpuOnly)
    let notes = try await gated.transcribe(mono22k: samples) { _, _ in }
    #expect(notes.filter { $0.start > 3.5 }.isEmpty, "\(notes)")
    #expect(notes.contains { $0.pitch == 60 && $0.start < 0.1 }, "\(notes)")
  }

  @Test func errorsNameNoApp() {
    for error in [TranscriptionError.unexpectedModel("x"), .unreadableAudio] {
      let text = error.errorDescription ?? ""
      #expect(!text.isEmpty && !text.contains("Pupitre") && !text.contains("—"))
    }
  }
}

/// Collects (done, total) pairs from any thread.
final class Updates: @unchecked Sendable {
  private let lock = NSLock()
  private var items: [(Int, Int)] = []
  func append(_ done: Int, _ total: Int) { lock.withLock { items.append((done, total)) } }
  var all: [(Int, Int)] { lock.withLock { items } }
}
