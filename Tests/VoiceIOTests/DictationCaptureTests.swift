@preconcurrency import AVFoundation
import Testing

@testable import VoiceIO

/// The microphone's permission prompt stays up for as long as the person likes, and a
/// dictation can be cancelled, or overtaken by the next one, while it does. A start answered
/// after that must not open the microphone: nothing would ever stop it, and the orange dot
/// would stay on.
///
/// The tests answer the prompt themselves, so none of them raises a real one, and every answer
/// that would reach `AVAudioEngine` is one the start generation refuses: no microphone needed.
@MainActor
@Suite("DictationCapture")
struct DictationCaptureTests {

  /// Stands in for the system prompt: each request waits until the test answers it.
  @MainActor
  final class Prompt {
    private var pending: [CheckedContinuation<Bool, Never>] = []

    func request() async -> Bool {
      await withCheckedContinuation { pending.append($0) }
    }

    func waitForRequests(_ count: Int) async {
      while pending.count < count { await Task.yield() }
    }

    /// Answers the `index`th request still waiting, oldest first.
    func answer(_ index: Int, granted: Bool) {
      pending.remove(at: index).resume(returning: granted)
    }
  }

  private func start(_ capture: DictationCapture) throws -> Task<Void, any Error> {
    let format = try #require(AVAudioFormat(standardFormatWithSampleRate: 16_000, channels: 1))
    return Task { try await capture.start(format: format, feed: { _ in }) }
  }

  @Test func stoppedWhileThePromptIsUp_neverOpensTheMicrophone() async throws {
    let prompt = Prompt()
    let capture = DictationCapture(requestMicrophone: prompt.request)

    let starting = try start(capture)
    await prompt.waitForRequests(1)
    capture.stop()
    prompt.answer(0, granted: true)

    await #expect(throws: CancellationError.self) { try await starting.value }
    #expect(!capture.isRunning)
    #expect(!capture.isDelivering)
  }

  /// Two dictations both waiting on the prompt, the older answered last: it must not stop the
  /// newer one's engine on its way to opening its own.
  @Test func anOvertakenStart_neverOpensTheMicrophone() async throws {
    let prompt = Prompt()
    let capture = DictationCapture(requestMicrophone: prompt.request)

    let older = try start(capture)
    await prompt.waitForRequests(1)
    let newer = try start(capture)
    await prompt.waitForRequests(2)

    prompt.answer(1, granted: false)
    await #expect(throws: DictationCapture.Failure.microphoneDenied) { try await newer.value }
    prompt.answer(0, granted: true)
    await #expect(throws: CancellationError.self) { try await older.value }
    #expect(!capture.isRunning)
  }

  @Test func suspendedWhileThePromptIsUp_neverOpensTheMicrophone() async throws {
    let prompt = Prompt()
    let capture = DictationCapture(requestMicrophone: prompt.request)

    let starting = try start(capture)
    await prompt.waitForRequests(1)
    capture.suspend()
    prompt.answer(0, granted: true)

    await #expect(throws: CancellationError.self) { try await starting.value }
    #expect(!capture.isRunning)
  }

  @Test func aDeniedPrompt_saysSo() async throws {
    let prompt = Prompt()
    let capture = DictationCapture(requestMicrophone: prompt.request)

    let starting = try start(capture)
    await prompt.waitForRequests(1)
    prompt.answer(0, granted: false)

    await #expect(throws: DictationCapture.Failure.microphoneDenied) { try await starting.value }
    #expect(!capture.isRunning)
  }
}
