@preconcurrency import AVFoundation
import Foundation

#if os(iOS)
  import os
#endif

/// The microphone, for as long as a dictation or a recording runs. Moved from Cadence, which
/// ported it from Armada.
///
/// **It keeps nothing itself.** Each buffer is converted to the format its caller asked for and
/// handed to `feed`, on the audio thread, and its level to `onLevel`, on the main actor. A
/// dictation starts it with its `LiveDictation`'s `format` and `feed`.
///
/// **The system's microphone indicator is the truth.** The engine starts in `start` and stops
/// in `stop`, so the orange dot is on exactly while the app says it is listening. Stop it before
/// awaiting a dictation's final text, not after.
///
/// **A start that was overtaken opens nothing.** The permission prompt stays up for as long as
/// the person likes, and a start that was stopped, or overtaken by another, while it waited
/// throws `CancellationError` once it is answered: nothing would ever stop that microphone.
///
/// Its failures (`Failure`) carry no words: the app says them in its own name.
@MainActor
public final class DictationCapture {
  /// Why the microphone did not open, for the app to word.
  public enum Failure: Error, Equatable, Sendable {
    /// The person refused the microphone, now or before.
    case microphoneDenied
    /// No input device, or one with no channels.
    case noMicrophone
    /// iOS refused the audio session: a call or another app holds it.
    case microphoneBusy
    /// iOS refused to start recording with the app in the background.
    case microphoneInBackground
  }

  private var engine: AVAudioEngine?
  private var levels: Task<Void, Never>?
  /// Bumped by every `start`, `stop` and `suspend`: a start whose number is no longer the last
  /// one when the permission prompt is answered was stopped or overtaken.
  private var attempt = 0
  private let requestMicrophone: @MainActor () async -> Bool

  #if os(iOS)
    /// The audio session's options while this capture holds it. The default lets other apps'
    /// sound play alongside (`.mixWithOthers`: a video or an alarm does not end a recording, and
    /// what still interrupts a mixable session, a call or Siri, does), hears a headset's
    /// microphone (`.allowBluetoothHFP`), and keeps sound on the speaker, where
    /// `.playAndRecord` alone sends it to the earpiece (`.defaultToSpeaker`).
    public var sessionOptions: AVAudioSession.CategoryOptions = [
      .mixWithOthers, .allowBluetoothHFP, .defaultToSpeaker,
    ]
    /// Whether this capture activated the session, so a `stop` that finds nothing started
    /// leaves alone a session someone else holds.
    private var holdsSession = false
    private static let log = Logger(
      subsystem: Bundle.main.bundleIdentifier ?? "VoiceIO", category: "microphone")
  #endif

  /// `requestMicrophone` is for tests, which answer the permission prompt themselves rather
  /// than raise a real one.
  public init(
    requestMicrophone: @escaping @MainActor () async -> Bool = DictationCapture.requestMicrophone
  ) {
    self.requestMicrophone = requestMicrophone
  }

  /// Whether a start succeeded and nothing has stopped it since.
  public var isRunning: Bool { engine != nil }

  /// Whether buffers are flowing. An interruption stops the engine from outside, sometimes
  /// before iOS posts a word about it, and `isRunning` does not see that.
  public var isDelivering: Bool { engine?.isRunning == true }

  public static var microphoneStatus: AVAuthorizationStatus {
    AVCaptureDevice.authorizationStatus(for: .audio)
  }

  /// Asks for the microphone when nobody has been asked yet; true when it is allowed.
  public static func requestMicrophone() async -> Bool {
    switch microphoneStatus {
    case .authorized: true
    case .notDetermined: await AVCaptureDevice.requestAccess(for: .audio)
    default: false
    }
  }

  /// Starts the microphone, converting every buffer to `format` for `feed` and reporting each
  /// buffer's level in dBFS to `onLevel`. Returns once the tap is installed and the engine
  /// runs.
  ///
  /// Called while it runs, it starts over: a new engine on the input as it is now, with a tap
  /// whose converter is built from that input's format. That is how a recording carries on
  /// after the input changes.
  ///
  /// Throws `Failure`, `UnsupportedAudioConversion` when the microphone's format cannot be
  /// converted to `format` (nothing is left open), the engine's own error, or
  /// `CancellationError` when a `stop` or another `start` came while the permission prompt was
  /// up.
  public func start(
    format: AVAudioFormat,
    feed: @escaping @Sendable (AVAudioPCMBuffer) -> Void,
    onLevel: (@MainActor (Float) -> Void)? = nil
  ) async throws {
    attempt += 1
    let attempt = attempt
    guard await requestMicrophone() else { throw Failure.microphoneDenied }
    guard attempt == self.attempt else { throw CancellationError() }
    tearDown()
    // Before the engine exists: on iOS the input's format is the session's.
    try takeSession()
    let engine = AVAudioEngine()
    let node = engine.inputNode
    let micFormat = node.outputFormat(forBus: 0)
    guard micFormat.channelCount > 0, micFormat.sampleRate > 0 else {
      releaseSession()
      throw Failure.noMicrophone
    }
    var levelContinuation: AsyncStream<Float>.Continuation?
    var levelStream: AsyncStream<Float>?
    if onLevel != nil {
      let (stream, continuation) = AsyncStream<Float>.makeStream(
        bufferingPolicy: .bufferingNewest(16))
      levelStream = stream
      levelContinuation = continuation
    }
    let pipe: TapPipe
    do {
      pipe = try TapPipe.checked(from: micFormat, to: format, feed: feed, levels: levelContinuation)
    } catch {
      // Nothing started yet: the engine goes with this scope, the session goes back.
      levelContinuation?.finish()
      releaseSession()
      throw error
    }
    node.installTap(onBus: 0, bufferSize: 2048, format: micFormat, block: pipe.block())
    engine.prepare()
    do {
      try engine.start()
    } catch {
      node.removeTap(onBus: 0)
      levelContinuation?.finish()
      releaseSession()
      throw error
    }
    self.engine = engine
    if let onLevel, let levelStream {
      levels = Task {
        for await level in levelStream { onLevel(level) }
      }
    }
  }

  /// Stops the microphone, and on iOS gives the audio session back. Also makes a start still
  /// waiting on the permission prompt open nothing.
  public func stop() {
    attempt += 1
    tearDown()
    releaseSession()
  }

  /// For an interruption: the engine stops and the tap goes, and the iOS audio session is not
  /// deactivated. iOS took it for the call or the alarm, and telling other apps they may carry
  /// on (`notifyOthersOnDeactivation`) would speak for a session that is not this app's to
  /// give. `start` takes it again.
  public func suspend() {
    attempt += 1
    tearDown()
    #if os(iOS)
      holdsSession = false
    #endif
  }

  // MARK: - The iOS audio session

  /// Takes the iOS audio session for recording. Nothing on the Mac has one.
  ///
  /// Two refusals are thrown, because they say why in words the person can act on, where the
  /// engine would only report a microphone it cannot find: a call or another app holding the
  /// session, and iOS refusing to record for an app in the background. Any other failure is
  /// logged: the engine still tries, and if the microphone truly cannot open, its own error
  /// says so.
  private func takeSession() throws {
    #if os(iOS)
      let session = AVAudioSession.sharedInstance()
      do {
        try session.setCategory(.playAndRecord, mode: .default, options: sessionOptions)
        try session.setActive(true)
        holdsSession = true
      } catch {
        Self.log.error("The audio session did not activate: \(error, privacy: .public)")
        switch AVAudioSession.ErrorCode(rawValue: (error as NSError).code) {
        case .cannotStartRecording: throw Failure.microphoneInBackground
        case .insufficientPriority, .cannotInterruptOthers, .isBusy:
          throw Failure.microphoneBusy
        default: break
        }
      }
    #endif
  }

  /// Gives the session back once the engine has stopped, telling any app this one quietened
  /// that it may carry on. Logged, never thrown: the capture is over either way.
  private func releaseSession() {
    #if os(iOS)
      guard holdsSession else { return }
      holdsSession = false
      do {
        try AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
      } catch {
        Self.log.error("The audio session did not deactivate: \(error, privacy: .public)")
      }
    #endif
  }

  private func tearDown() {
    if let engine {
      engine.inputNode.removeTap(onBus: 0)
      engine.stop()
    }
    engine = nil
    levels?.cancel()
    levels = nil
  }
}
