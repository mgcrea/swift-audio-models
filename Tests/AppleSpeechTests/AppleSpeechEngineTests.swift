import CoreMedia
import Foundation
import Speech
import Testing

@testable import AppleSpeech
@testable import SpeechTranscription

@Suite("Apple Speech, offline")
struct AppleSpeechEngineTests {
  private func timed(_ text: String, _ start: Double, _ end: Double) -> AttributedString {
    var run = AttributedString(text)
    run[AttributeScopes.SpeechAttributes.TimeRangeAttribute.self] = CMTimeRange(
      start: CMTime(seconds: start, preferredTimescale: 600),
      end: CMTime(seconds: end, preferredTimescale: 600))
    return run
  }

  /// A run's span is shared out by character count: "Il" gets 2/7 of a second, "était" 5/7.
  @Test func aRunIsSharedOutByCharacters() throws {
    let words = AppleSpeechEngine.words(in: timed("Il était ", 1, 2))
    #expect(words.map(\.text) == ["Il", "était"])
    #expect(abs(words[0].start - 1) < 1e-9)
    #expect(abs(words[0].end - (1 + 2.0 / 7)) < 1e-9)
    #expect(abs(words[1].start - words[0].end) < 1e-9)
    #expect(abs(words[1].end - 2) < 1e-9)
  }

  @Test func runsFollowEachOther() {
    let words = AppleSpeechEngine.words(in: timed("une ", 2, 2.5) + timed("fois", 2.5, 3))
    #expect(words.map(\.text) == ["une", "fois"])
    #expect(words.map(\.end) == [2.5, 3])
  }

  @Test func runsWithoutTimeOrTextGiveNoWords() {
    let untimed = AttributedString("sans temps")
    let blank = timed("   ", 0, 1)
    #expect(AppleSpeechEngine.words(in: untimed + blank).isEmpty)
  }

  private let supported = ["fr_BE", "fr_CA", "fr_FR", "en_GB", "en_US", "de_DE"].map {
    Locale(identifier: $0)
  }

  private func resolved(_ identifier: String, among list: [Locale]? = nil) -> String? {
    AppleSpeechEngine.resolve(Locale(identifier: identifier), among: list ?? supported)?
      .identifier(.bcp47)
  }

  @Test func anOfferedLocaleIsKept() {
    #expect(resolved("fr-CA") == "fr-CA")
    #expect(resolved("fr_CA") == "fr-CA")
  }

  @Test func aBareLanguagePicksItsHomeRegion() {
    #expect(resolved("fr") == "fr-FR")
    #expect(resolved("en") == "en-US")
  }

  @Test func anUnofferedRegionFallsBackToTheHomeRegion() {
    #expect(resolved("fr-CH") == "fr-FR")
  }

  @Test func anUnofferedLanguageFallsBackToEnglish() {
    #expect(resolved("ja") == "en-US")
  }

  @Test func noEnglishAndNoMatchIsNothing() {
    #expect(resolved("ja", among: [Locale(identifier: "de_DE")]) == nil)
  }

  /// The Mac's locale carries its preferences as extensions (first weekday, hour cycle, a
  /// measurement region): they name no other way of speaking, so the offered locale of its
  /// language and region is kept rather than the language's home region.
  @Test(arguments: [
    ("en_GB@fw=mon", "en-GB"), ("zh_TW@rg=twzzzz", "zh-TW"), ("fr_CA@hours=h23", "fr-CA"),
    ("en_US@rg=frzzzz", "en-US"), ("en_GB@rg=uszzzz;fw=sun", "en-GB"), ("zh-Hant-TW", "zh-TW"),
  ])
  func aLocalesExtensionsDoNotHideItsRegion(identifier: String, expected: String) {
    let among = ["en_US", "en_GB", "fr_FR", "fr_CA", "zh_CN", "zh_TW"].map {
      Locale(identifier: $0)
    }
    #expect(resolved(identifier, among: among) == expected, "\(identifier)")
  }

  /// A measurement region (`rg`) is not the language's: a Mac in English (US) set to France's
  /// units still dictates American English, not a region nobody speaks it in.
  @Test func aRegionOverrideIsNotTheLanguagesRegion() {
    #expect(
      resolved("en_AU@rg=frzzzz", among: ["en_US", "en_AU"].map { Locale(identifier: $0) })
        == "en-AU")
    #expect(
      !AppleSpeechEngine.sameVariety(
        Locale(identifier: "zh_TW").language, Locale(identifier: "zh_Hans_TW").language))
  }

  @Test func aSameLanguageLocaleStandsInWhenTheHomeRegionIsMissing() {
    #expect(resolved("fr", among: [Locale(identifier: "fr_CA")]) == "fr-CA")
  }

  /// macOS lets an app hold a few speech locales at once and refuses the next one: a run
  /// in a new language frees the oldest first, and only when it has to.
  private func freed(_ reserved: [String], for wanted: String, maximum: Int = 3) -> [String] {
    AppleSpeechEngine.localesToRelease(
      reserved: reserved.map { Locale(identifier: $0) }, for: Locale(identifier: wanted),
      maximum: maximum
    ).map { $0.identifier(.bcp47) }
  }

  @Test func nothingIsFreedUnderTheLimit() {
    #expect(freed(["en_US", "de_DE"], for: "fr_FR").isEmpty)
  }

  @Test func nothingIsFreedForALocaleAlreadyHeld() {
    #expect(freed(["en_US", "de_DE", "fr_FR"], for: "fr-FR").isEmpty)
  }

  @Test func theOldestIsFreedAtTheLimit() {
    #expect(freed(["en_US", "de_DE", "es_ES"], for: "fr_FR") == ["en-US"])
  }

  @Test func enoughAreFreedOverTheLimit() {
    #expect(freed(["en_US", "de_DE", "es_ES", "it_IT"], for: "fr_FR") == ["en-US", "de-DE"])
  }

  /// A hint names a language; the Mac's own region wins for its own language, so a Mac set
  /// to Taiwan gets Traditional Chinese for "zh", and any other Mac the language's home.
  @Test func theMacsRegionWinsForItsOwnLanguage() {
    func requested(_ hint: LanguageCode?, _ mac: String) -> String {
      AppleSpeechEngine.requestedLocale(hint: hint, fallback: Locale(identifier: mac))
        .identifier(.bcp47)
    }
    #expect(requested("zh", "zh_TW") == "zh-TW")
    #expect(requested("pt", "pt_PT") == "pt-PT")
    #expect(requested("fr", "en_US") == "fr")
    #expect(requested(nil, "fr_CA") == "fr-CA")
    #expect(
      AppleSpeechEngine.resolve(
        Locale(identifier: requested("zh", "zh_TW")),
        among: ["zh_CN", "zh_TW", "en_US"].map { Locale(identifier: $0) })?.identifier(.bcp47)
        == "zh-TW")
  }

  private struct Failed: Error, Equatable {}

  /// The analyzer may throw `CancellationError` from its waiting methods when a module fails;
  /// the module's own error is the one a run reports, and only a real cancel reads as Stop.
  @Test func aModulesErrorIsReportedOverTheAnalyzersCancellation() {
    let error = AppleSpeechEngine.reported(
      CancellationError(), cancelled: false, collected: Failed())
    #expect(error is Failed)
  }

  @Test func aRealCancelIsReportedAsCancellation() {
    #expect(
      AppleSpeechEngine.reported(Failed(), cancelled: true, collected: nil) is CancellationError)
  }

  @Test func anErrorOfItsOwnIsReportedAsItIs() {
    #expect(AppleSpeechEngine.reported(Failed(), cancelled: false, collected: nil) is Failed)
    #expect(
      AppleSpeechEngine.reported(CancellationError(), cancelled: false, collected: nil)
        is CancellationError)
  }

  @Test func samplesAreRefused() async {
    let engine = AppleSpeechEngine()
    await #expect(throws: AppleSpeechError.requiresFileInput) {
      _ = try await engine.transcribe(
        TranscriptionRequest(audio: .samples([0, 0, 0], sampleRate: 16_000)))
    }
  }

  @Test func aFileThatIsNotAudioFailsBeforeSpeech() async throws {
    let url = FileManager.default.temporaryDirectory
      .appending(path: "not-audio-\(UUID().uuidString).wav")
    try Data("not audio at all".utf8).write(to: url)
    defer { try? FileManager.default.removeItem(at: url) }
    let engine = AppleSpeechEngine()
    await #expect(throws: AppleSpeechError.unreadable(url.lastPathComponent)) {
      _ = try await engine.transcribe(TranscriptionRequest(audio: .file(url), languageHint: "fr"))
    }
  }

  @Test func errorsNameNoAppAndNoOtherEngine() {
    let errors: [AppleSpeechError] = [
      .requiresFileInput, .unreadable("story.mp3"), .noSupportedLocale("fr-CH"),
    ]
    for error in errors {
      let text = error.errorDescription ?? ""
      #expect(!text.isEmpty)
      for name in ["Pochette", "Pupitre", "Cadence", "Parakeet", "Whisper", "—"] {
        #expect(!text.contains(name), "\(error) mentions \(name)")
      }
    }
  }
}
