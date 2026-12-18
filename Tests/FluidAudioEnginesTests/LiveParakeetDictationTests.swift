@preconcurrency import AVFoundation
import AudioModels
import Foundation
import SpeechTranscription
import Testing

@testable import FluidAudioEngines

/// Dictation on the real Parakeet v3, fed speech `say` makes as a microphone would: 16 kHz mono
/// in 100 ms buffers, at about the pace it is spoken. Installs the model as `LiveFluidAudioTests`
/// does, into the same cache. Off unless AUDIO_MODELS_LIVE=1:
/// `AUDIO_MODELS_LIVE=1 swift test --filter LiveParakeetDictationTests`.
@Suite(
  "Live Parakeet dictation",
  .enabled(if: ProcessInfo.processInfo.environment["AUDIO_MODELS_LIVE"] == "1"),
  .serialized,
  .timeLimit(.minutes(30)))
struct LiveParakeetDictationTests {
  @Test func frenchIsDictatedWithLiveWords() async throws {
    let folder = try await LiveFluidAudioTests.installed(.parakeetV3)
    let url = try Spoken.say(
      "Il était une fois une petite fille de village, la plus jolie qu'on eût su voir.",
      language: "fr")
    defer { try? FileManager.default.removeItem(at: url) }

    try await LiveFluidAudioTests.offline {
      let recognizer = ParakeetDictationRecognizer(
        engine: try ParakeetEngine(entry: .parakeetV3, folder: folder),
        expectedLanguages: ["fr"])
      try await recognizer.warmUp()
      let dictation = try await recognizer.start()
      let partials = Task {
        var heard = [String]()
        for await partial in dictation.partials { heard.append(partial) }
        return heard
      }
      for piece in try Self.pieces(of: url, in: dictation.format) {
        dictation.feed(piece)
        try await Task.sleep(for: .milliseconds(25))
      }
      let text = try await dictation.finish().lowercased()
      #expect(text.contains("fois") && text.contains("village"), "\(text)")
      let heard = await partials.value
      #expect(heard.count >= 2, "\(heard)")
      #expect(heard.last?.lowercased() == text)
    }
  }

  /// The file in `format` (16 kHz mono float), in 100 ms buffers.
  static func pieces(of url: URL, in format: AVAudioFormat) throws -> [AVAudioPCMBuffer] {
    let file = try AVAudioFile(forReading: url)
    let whole = try #require(
      AVAudioPCMBuffer(
        pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length)))
    try file.read(into: whole)
    let converter = try #require(AVAudioConverter(from: whole.format, to: format))
    let converted = try #require(
      AVAudioPCMBuffer(
        pcmFormat: format,
        frameCapacity: AVAudioFrameCount(
          Double(whole.frameLength) * format.sampleRate / whole.format.sampleRate) + 1))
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
    let samples = try #require(converted.floatChannelData?[0])
    let step = Int(format.sampleRate / 10)
    return try stride(from: 0, to: Int(converted.frameLength), by: step).map { start in
      let count = min(step, Int(converted.frameLength) - start)
      let piece = try #require(
        AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(count)))
      piece.frameLength = AVAudioFrameCount(count)
      try #require(piece.floatChannelData?[0]).update(from: samples + start, count: count)
      return piece
    }
  }
}
