@preconcurrency import AVFoundation
import Foundation
import Testing

@testable import AppleSpeech
@testable import SpeechTranscription

/// The real dictation analyzer, fed speech `say` makes as a microphone would: in buffers, in the
/// format the dictation asks for. Off unless AUDIO_MODELS_LIVE=1:
/// `AUDIO_MODELS_LIVE=1 swift test --filter LiveAppleDictationTests`.
@Suite(
  "Live Apple dictation",
  .enabled(if: ProcessInfo.processInfo.environment["AUDIO_MODELS_LIVE"] == "1"),
  .serialized,
  .timeLimit(.minutes(10)))
struct LiveAppleDictationTests {
  @Test func englishIsDictated() async throws {
    let url = try Speech.say("The quick brown fox jumps over the lazy dog.", language: "en")
    defer { try? FileManager.default.removeItem(at: url) }
    let recognizer = AppleDictationRecognizer(
      language: .english, contextualStrings: ["Drakar", "swift-audio-models"])
    try await recognizer.warmUp()
    let dictation = try await recognizer.start()
    let partials = Task {
      var heard = [String]()
      for await partial in dictation.partials { heard.append(partial) }
      return heard
    }
    try Self.feed(url, to: dictation)
    let text = try await dictation.finish().lowercased()
    #expect(text.contains("fox") && text.contains("dog"), "\(text)")
    #expect(!(await partials.value).isEmpty)
  }

  @Test func cancellingEndsThePartials() async throws {
    let dictation = try await AppleDictationRecognizer(language: .english).start()
    await dictation.cancel()
    for await _ in dictation.partials {}
  }

  /// The file in `dictation.format`, in 100 ms buffers.
  static func feed(_ url: URL, to dictation: LiveDictation) throws {
    let file = try AVAudioFile(forReading: url)
    let whole = try #require(
      AVAudioPCMBuffer(
        pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length)))
    try file.read(into: whole)
    let converter = try #require(AVAudioConverter(from: whole.format, to: dictation.format))
    let ratio = dictation.format.sampleRate / whole.format.sampleRate
    let converted = try #require(
      AVAudioPCMBuffer(
        pcmFormat: dictation.format,
        frameCapacity: AVAudioFrameCount(Double(whole.frameLength) * ratio) + 1))
    var supplied = false
    var error: NSError?
    _ = converter.convert(to: converted, error: &error) { _, status in
      if supplied {
        status.pointee = .endOfStream
        return nil
      }
      supplied = true
      status.pointee = .haveData
      return whole
    }
    if let error { throw error }

    let step = AVAudioFrameCount(dictation.format.sampleRate / 10)
    var offset: AVAudioFrameCount = 0
    while offset < converted.frameLength {
      let count = min(step, converted.frameLength - offset)
      let piece = try #require(AVAudioPCMBuffer(pcmFormat: dictation.format, frameCapacity: count))
      piece.frameLength = count
      let bytes = Int(count) * Int(dictation.format.streamDescription.pointee.mBytesPerFrame)
      let from = converted.audioBufferList.pointee.mBuffers
      let to = piece.mutableAudioBufferList.pointee.mBuffers
      let start = Int(offset) * Int(dictation.format.streamDescription.pointee.mBytesPerFrame)
      memcpy(to.mData, from.mData?.advanced(by: start), bytes)
      dictation.feed(piece)
      offset += count
    }
  }
}
