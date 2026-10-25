import AVFoundation
import Foundation
import Testing

/// Audio for the live tests, in the temporary folder, spoken by macOS's own `say`: real
/// speech whose words are known exactly, and which regenerates the same on any Mac.
enum Spoken {
  /// `text` spoken by the first installed voice of `language`, as AIFF. `LiveSpeechTests`'
  /// `Speech.say`.
  static func say(_ text: String, language: String) throws -> URL {
    let url = FileManager.default.temporaryDirectory
      .appending(path: "speech-\(UUID().uuidString).aiff")
    _ = try run("/usr/bin/say", ["-v", try voice(for: language), "-o", url.path, text])
    return url
  }

  /// Four turns of a conversation, alternating Samantha and Daniel, as one 16 kHz mono WAV.
  /// The two differ in both pitch and accent, the pair a diarizer should find easiest: if it
  /// cannot split these, the problem is the wiring, not the model. Cadence's
  /// `makeAudioFixtures.sh` two-speaker fixture, built here rather than committed.
  static func twoSpeakers() throws -> URL {
    let turns = [
      (
        "Samantha",
        "Thanks for making the time today. I wanted to walk through the migration plan "
          + "before we commit to a date."
      ),
      (
        "Daniel",
        "Of course. My main worry is the data backfill. Last time it took most of a weekend "
          + "and we still found gaps."
      ),
      (
        "Samantha",
        "That is fair. This time we are running it in batches so we can stop halfway "
          + "without losing the work."
      ),
      (
        "Daniel",
        "That would help a lot. Let us pencil in the fifteenth and see how the dry run goes."
      ),
    ]
    let url = FileManager.default.temporaryDirectory
      .appending(path: "two-speakers-\(UUID().uuidString).wav")
    var output: AVAudioFile?
    for (voice, line) in turns {
      let part = FileManager.default.temporaryDirectory
        .appending(path: "turn-\(UUID().uuidString).wav")
      defer { try? FileManager.default.removeItem(at: part) }
      _ = try run(
        "/usr/bin/say",
        [
          "-v", voice, "--file-format=WAVE", "--data-format=LEI16@16000", "-o", part.path,
          line,
        ])
      let input = try AVAudioFile(forReading: part)
      let buffer = try #require(
        AVAudioPCMBuffer(
          pcmFormat: input.processingFormat, frameCapacity: AVAudioFrameCount(input.length)))
      try input.read(into: buffer)
      #expect(input.processingFormat.sampleRate == 16_000)
      #expect(input.processingFormat.channelCount == 1)
      if output == nil {
        output = try AVAudioFile(forWriting: url, settings: input.fileFormat.settings)
      }
      try output?.write(from: buffer)
    }
    output = nil  // closes the file, so its header has the final length
    return url
  }

  /// `say -v ?` lists "Name   fr_FR    # sample"; the name may hold spaces. Apple's plain
  /// voices first: the first listed for en_US is a novelty one (Albert) that recognizers
  /// mishear.
  private static func voice(for language: String) throws -> String {
    var voices: [String] = []
    for line in try run("/usr/bin/say", ["-v", "?"]).split(separator: "\n") {
      let fields = line.split(separator: "#", maxSplits: 1)[0].split(separator: " ")
      guard let locale = fields.last, locale.hasPrefix("\(language)_") else { continue }
      voices.append(fields.dropLast().joined(separator: " "))
    }
    let plain = ["Samantha", "Thomas", "Eddy", "Flo", "Daniel"]
    if let voice = voices.first(where: { name in plain.contains { name.hasPrefix($0) } }) {
      return voice
    }
    guard let voice = voices.first else {
      throw CocoaError(
        .fileNoSuchFile, userInfo: [NSLocalizedDescriptionKey: "No \(language) voice"])
    }
    return voice
  }

  private static func run(_ tool: String, _ arguments: [String]) throws -> String {
    let process = Process()
    process.executableURL = URL(fileURLWithPath: tool)
    process.arguments = arguments
    let pipe = Pipe()
    process.standardOutput = pipe
    try process.run()
    let data = pipe.fileHandleForReading.readDataToEndOfFile()
    process.waitUntilExit()
    guard process.terminationStatus == 0 else {
      throw CocoaError(.executableLoad, userInfo: [NSLocalizedDescriptionKey: "\(tool) failed"])
    }
    return String(decoding: data, as: UTF8.self)
  }
}
