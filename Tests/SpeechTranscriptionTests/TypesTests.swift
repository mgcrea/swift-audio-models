import Foundation
import Testing

@testable import SpeechTranscription

@Suite("Types")
struct TypesTests {
  @Test func aLanguageIsItsLowercaseBase() {
    #expect(LanguageCode("fr-CA").rawValue == "fr")
    #expect(LanguageCode("EN").rawValue == "en")
    #expect(LanguageCode("de") == "de")
  }

  @Test func aLanguageEncodesAsItsCode() throws {
    let data = try JSONEncoder().encode(LanguageCode("fr-FR"))
    #expect(String(decoding: data, as: UTF8.self) == "\"fr\"")
    #expect(try JSONDecoder().decode(LanguageCode.self, from: Data("\"EN-gb\"".utf8)) == .english)
  }

  @Test func progressStaysBetweenZeroAndOne() {
    let heard = Heard()
    let sink = ProgressSink { heard.append($0) }
    sink(-0.5)
    sink(0.4)
    sink(1.5)
    #expect(heard.values == [0, 0.4, 1])
  }

  @Test func onlyAFileHasAURL() {
    let url = URL(fileURLWithPath: "/tmp/a.wav")
    #expect(AudioSource.file(url).fileURL == url)
    #expect(AudioSource.samples([0, 0], sampleRate: 16_000).fileURL == nil)
  }

  @Test func appleSpeechIsNamedAsTheBenchmarkNamesIt() {
    #expect(EngineDescriptor.appleSpeech.engineID == "apple.speech")
    #expect(EngineDescriptor.appleSpeech.displayName == "Apple Speech")
  }

  @Test func aWordWithNoLengthIsInstantaneous() {
    #expect(TimedWord(text: ".", start: 2, end: 2).isInstantaneous)
    #expect(TimedWord(text: "fois", start: 1, end: 1.5).duration == 0.5)
  }
}

/// Values a `@Sendable` closure hears, read back on the test's side.
final class Heard: @unchecked Sendable {
  private let lock = NSLock()
  private var stored: [Double] = []
  func append(_ value: Double) { lock.withLock { stored.append(value) } }
  var values: [Double] { lock.withLock { stored } }
}
