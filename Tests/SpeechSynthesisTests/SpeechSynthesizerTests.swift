import AudioModels
import Foundation
import MLXSupport
import Testing

@testable import SpeechSynthesis

/// What the synthesizer refuses before any MLX work, offline.
@Suite("Speech synthesizer")
struct SpeechSynthesizerTests {
  private let temp = TempDir()

  @Test func aFolderWithoutTheModelIsRefused() async {
    await #expect(throws: SpeechSynthesisError.unexpectedModel("config.json is missing")) {
      _ = try await SpeechSynthesizer(modelFolder: temp.url)
    }
  }

  /// The checkpoint's every file but its weights: the configs and tokenizer read, and the
  /// missing weights are named.
  @Test func aCheckpointWithoutWeightsIsRefused() async {
    await #expect(throws: SpeechSynthesisError.unexpectedModel("no weights in checkpoint")) {
      _ = try await SpeechSynthesizer(modelFolder: Fixtures.checkpoint)
    }
  }

  /// Every instance runs MLX on one process-wide queue, the load included: two synthesizers,
  /// or a load beside another's `speak`, must never run MLX on two tasks at once (#461).
  @Test func mlxWorkRunsOnTheSharedQueue() async throws {
    let onQueue = try await SpeechSynthesizer.onQueue {
      dispatchPrecondition(condition: .onQueue(MLXQueue.queue))
      return true
    }
    #expect(onQueue)
  }

  /// A load waiting at a closed GPU gate stops when its task is cancelled, though it runs in
  /// a dispatch block where the task's own cancellation never shows.
  @Test func cancellingALoadStopsItsWaitForTheGPU() async {
    let loading = Task {
      try await MLXQueue.run(cancellable: { cancelled in
        try GPUGate.wait(until: { false }, every: 0.01, cancelled: cancelled)
      })
    }
    try? await Task.sleep(for: .milliseconds(50))
    loading.cancel()
    await #expect(throws: CancellationError.self) { try await loading.value }
  }

  @Test func emptyTextIsRefused() throws {
    #expect(throws: SpeechSynthesisError.emptyText) {
      _ = try SpeechSynthesizer.check(" \n\t", transcript: "Bonjour.")
    }
    #expect(throws: SpeechSynthesisError.emptyTranscript) {
      _ = try SpeechSynthesizer.check("Bonjour.", transcript: "  ")
    }
    #expect(
      try SpeechSynthesizer.check(" Bonjour.\n", transcript: "Salut. ") == ("Bonjour.", "Salut."))
  }

  @Test func aReferenceOutsideOneToThirtySecondsIsRefused() throws {
    for seconds in [0.5, 31.0] {
      let url = temp.url.appending(path: "\(seconds).wav")
      try MonoAudio(
        samples: .init(repeating: 0.1, count: Int(seconds * 24_000)), sampleRate: 24_000
      ).writeWAV(to: url)
      #expect(throws: SpeechSynthesisError.referenceLength(seconds)) {
        _ = try SpeechSynthesizer.referenceClip(at: url)
      }
    }
    let fine = temp.url.appending(path: "fine.wav")
    try MonoAudio(samples: .init(repeating: 0.1, count: 48_000), sampleRate: 24_000)
      .writeWAV(to: fine)
    #expect(try SpeechSynthesizer.referenceClip(at: fine).duration == 2)
  }

  @Test func aMissingReferenceIsUnreadable() {
    #expect(throws: AudioDecodingError.unreadable) {
      _ = try SpeechSynthesizer.referenceClip(at: temp.url.appending(path: "none.wav"))
    }
  }

  /// Fix 4: the reference cache is keyed by the clip's bytes. The port keyed it by an array's
  /// address, which a later clip's array can reuse.
  @Test func aReferenceIsKnownByItsContents() throws {
    let first = temp.url.appending(path: "a.wav")
    let copy = temp.url.appending(path: "b.wav")
    try Data("one clip".utf8).write(to: first)
    try Data("one clip".utf8).write(to: copy)
    let original = try ReferenceKey(contentsOf: first)
    #expect(try ReferenceKey(contentsOf: copy) == original)
    try Data("another clip".utf8).write(to: first)
    #expect(try ReferenceKey(contentsOf: first) != original)
  }
}
