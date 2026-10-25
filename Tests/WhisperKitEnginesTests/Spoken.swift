import Foundation

/// Audio for the live tests, in the temporary folder, spoken by macOS's own `say`: real
/// speech whose words are known exactly, and which regenerates the same on any Mac.
/// FluidAudioEnginesTests' `Spoken.say`, mirrored, as test targets share no code.
enum Spoken {
  /// `text` spoken by the first installed voice of `language`, as AIFF.
  static func say(_ text: String, language: String) throws -> URL {
    let url = FileManager.default.temporaryDirectory
      .appending(path: "speech-\(UUID().uuidString).aiff")
    _ = try run("/usr/bin/say", ["-v", try voice(for: language), "-o", url.path, text])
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
