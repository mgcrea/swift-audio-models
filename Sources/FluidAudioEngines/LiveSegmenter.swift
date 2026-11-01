import Foundation
import SpeechTranscription

/// The live transcript built up from what the engine reads: each closed utterance settles as a
/// segment, and the open one's latest reading is the tail. Times come in as samples at 16 kHz,
/// counted from the first buffer fed, and go out as seconds.
struct LiveSegmenter {
  static let sampleRate = 16_000.0

  private(set) var transcript = LiveTranscript()

  /// The open utterance read so far, replacing the last reading.
  mutating func tail(_ text: String) {
    transcript.tail = text.trimmingCharacters(in: .whitespacesAndNewlines)
  }

  /// A closed utterance, over samples `start..<end`. It clears the tail, which was a reading of
  /// this same utterance; one that read as nothing adds no segment.
  mutating func settle(_ text: String, start: Int, end: Int) {
    let text = text.trimmingCharacters(in: .whitespacesAndNewlines)
    if !text.isEmpty {
      transcript.settled.append(
        LiveSegment(
          text: text, start: Double(start) / Self.sampleRate, end: Double(end) / Self.sampleRate))
    }
    transcript.tail = ""
  }
}
