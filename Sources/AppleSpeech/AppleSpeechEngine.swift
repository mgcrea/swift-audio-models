import AVFoundation
import CoreMedia
import Foundation
import Speech
import SpeechTranscription

/// Apple's on-device speech recognition, `SpeechAnalyzer` with `SpeechTranscriber`, built
/// into macOS 26.
///
/// Nothing to download but each language's assets, which the system installs on first use
/// (`AssetInventory`) and shares with every app on the Mac: nothing here reports their size
/// or removes them. Copied from Cadence's CadenceEngines at 824d462, where it is the default
/// engine.
public actor AppleSpeechEngine: TranscriptionEngine {
  public nonisolated let descriptor: EngineDescriptor

  /// Only for a request that names no language. The language a run uses comes from the
  /// request, because one engine serves many runs and binding a locale to it would give the
  /// second run the first one's language.
  private let fallbackLocale: Locale

  public init(descriptor: EngineDescriptor = .appleSpeech, locale: Locale = .current) {
    self.descriptor = descriptor
    self.fallbackLocale = locale
  }

  /// The languages the system can transcribe, installed or not.
  public static func supportedLanguages() async -> Set<LanguageCode> {
    Set(await SpeechTranscriber.supportedLocales.compactMap(Self.language(of:)))
  }

  /// The languages whose assets are on this Mac.
  public static func installedLanguages() async -> Set<LanguageCode> {
    Set(await SpeechTranscriber.installedLocales.compactMap(Self.language(of:)))
  }

  /// Downloads a language's assets now rather than on its first run, reporting the
  /// download; an installed language reports 1 at once. Cancelling the task stops the
  /// download.
  public static func installAssets(
    for language: LanguageCode, progress: ProgressSink = .ignore
  ) async throws {
    _ = try await installedTranscriber(
      for: try await resolveLocale(Locale(identifier: language.rawValue)), progress: progress)
    progress(1)
  }

  public func prepare() async throws {
    _ = try await Self.installedTranscriber(for: try await Self.resolveLocale(fallbackLocale))
  }

  public func transcribe(_ request: TranscriptionRequest) async throws -> TranscriptionOutput {
    guard let url = request.audio.fileURL else { throw AppleSpeechError.requiresFileInput }
    let started = Date()

    // Opened before anything reaches the speech assets: a file that isn't audio fails here,
    // the same way online or off.
    let file: AVAudioFile
    do {
      file = try AVAudioFile(forReading: url)
    } catch {
      throw AppleSpeechError.unreadable(url.lastPathComponent)
    }
    let rate = file.processingFormat.sampleRate
    let duration = rate > 0 ? Double(file.length) / rate : 0

    // A transcriber takes its locale at construction and never changes it, so each run
    // builds one for the request's language.
    let resolved = try await Self.resolveLocale(
      Self.requestedLocale(hint: request.languageHint, fallback: fallbackLocale))
    let transcriber = try await Self.installedTranscriber(for: resolved)
    let analyzer = SpeechAnalyzer(modules: [transcriber])

    // Results arrive while the file is read, so the consumer runs before the file goes in:
    // collecting afterwards would race the analyzer's end and lose the transcript's tail.
    let progress = request.progress
    let collector = Task {
      var words = [TimedWord]()
      var segments = [TimedWord]()
      var text = ""
      for try await result in transcriber.results where result.isFinal {
        let run = result.text
        text += String(run.characters)
        segments.append(
          TimedWord(
            text: String(run.characters), start: result.range.start.seconds,
            end: result.range.end.seconds))
        words.append(contentsOf: Self.words(in: run))
        if duration > 0 { progress(result.range.end.seconds / duration) }
      }
      return (text, words, segments)
    }

    do {
      try await withTaskCancellationHandler {
        try await analyzer.start(inputAudioFile: file, finishAfterFile: true)
        try await analyzer.finalizeAndFinishThroughEndOfInput()
      } onCancel: {
        collector.cancel()
        Task { await analyzer.cancelAndFinishNow() }
      }
      try Task.checkCancellation()
    } catch {
      let cancelled = Task.isCancelled
      await analyzer.cancelAndFinishNow()
      var collected: (any Error)?
      if cancelled {
        collector.cancel()
      } else {
        // Not a Stop: a module that fails makes the analyzer's waiting methods throw
        // `CancellationError`, and its own error is in the results the collector reads.
        do { _ = try await collector.value } catch { collected = error }
      }
      throw Self.reported(error, cancelled: cancelled, collected: collected)
    }

    let (text, words, segments) = try await collector.value
    try Task.checkCancellation()
    progress(1)

    return TranscriptionOutput(
      text: text.trimmingCharacters(in: .whitespacesAndNewlines),
      words: words,
      segments: segments,
      audioDuration: duration,
      processingTime: Date().timeIntervalSince(started),
      // What it ran in, not what was asked: this engine can't detect, and a run that fell
      // back to English must not be labelled French.
      detectedLanguage: Self.language(of: resolved) ?? .english,
      descriptor: descriptor)
  }

  /// The error a failed run reports: `CancellationError` only for a real cancel, so a caller
  /// can tell Stop from a failure; else the results' own error over the analyzer's
  /// `CancellationError`, which stands for it (Apple's "SpeechAnalyzer: Respond to errors").
  static func reported(_ thrown: any Error, cancelled: Bool, collected: (any Error)?)
    -> any Error
  {
    if cancelled { return CancellationError() }
    if thrown is CancellationError, let collected, !(collected is CancellationError) {
      return collected
    }
    return thrown
  }

  // MARK: - Locales

  /// The locale a request asks for: the Mac's own when the hint is its language, so a Mac
  /// set to Taiwan, Portugal or Quebec keeps its region; the bare language otherwise, which
  /// `resolve` takes to the language's home; the Mac's with no hint.
  static func requestedLocale(hint: LanguageCode?, fallback: Locale) -> Locale {
    guard let hint else { return fallback }
    if fallback.language.languageCode?.identifier == hint.rawValue { return fallback }
    return Locale(identifier: hint.rawValue)
  }

  private static func language(of locale: Locale) -> LanguageCode? {
    locale.language.languageCode.map { LanguageCode($0.identifier) }
  }

  private static func resolveLocale(_ requested: Locale) async throws -> Locale {
    guard let locale = resolve(requested, among: await SpeechTranscriber.supportedLocales)
    else { throw AppleSpeechError.noSupportedLocale(requested.identifier(.bcp47)) }
    return locale
  }

  /// The locale a request runs in: the one asked for when the system offers it; else the
  /// same language in its likely region (French in France for "fr" or "fr-CH"), else any
  /// locale of that language; else English the same way. Nil only when there is no English.
  ///
  /// "The one asked for" is its language, script and region, nothing else: the Mac's own
  /// locale carries its preferences as extensions (`en_GB@fw=mon` is `en-GB-u-fw-mon`,
  /// `en_US@rg=frzzzz` a measurement region), which name no other way of speaking, and a
  /// whole-identifier match would miss every offered locale and fall to the home region.
  static func resolve(_ requested: Locale, among supported: [Locale]) -> Locale? {
    if let exact = supported.first(where: { sameVariety($0.language, requested.language) }) {
      return exact
    }
    return closest(to: requested.language, among: supported)
      ?? closest(to: Locale.Language(identifier: "en"), among: supported)
  }

  /// Whether two languages are spoken alike: the same language, region and script, a script
  /// left out read as the one the language implies there (zh-TW is zh-Hant-TW).
  /// `Locale.Language`'s region is the language's own, not an `rg` override.
  static func sameVariety(_ one: Locale.Language, _ other: Locale.Language) -> Bool {
    func script(_ language: Locale.Language) -> Locale.Script? {
      language.script ?? Locale.Language(identifier: language.maximalIdentifier).script
    }
    return one.languageCode == other.languageCode && one.region == other.region
      && script(one) == script(other)
  }

  private static func closest(to language: Locale.Language, among supported: [Locale])
    -> Locale?
  {
    guard let code = language.languageCode else { return nil }
    let same = supported.filter { $0.language.languageCode == code }
    // From the bare language: "fr-CH" maximizes to fr-Latn-CH, which is the region not on
    // offer; "fr" maximizes to fr-Latn-FR.
    let home = Locale.Language(
      identifier: Locale.Language(identifier: code.identifier)
        .maximalIdentifier
    ).region
    return same.first { $0.region == home } ?? same.first
  }

  // MARK: - Transcriber

  private static func makeTranscriber(for locale: Locale) -> SpeechTranscriber {
    // `.audioTimeRange` is what gives the words their times.
    SpeechTranscriber(
      locale: locale, transcriptionOptions: [], reportingOptions: [],
      attributeOptions: [.audioTimeRange])
  }

  /// A transcriber for `locale`, its assets installed, room made for it among the locales
  /// this app holds.
  private static func installedTranscriber(
    for locale: Locale, progress: ProgressSink = .ignore
  ) async throws -> SpeechTranscriber {
    await makeRoomForLocale(locale)
    let transcriber = makeTranscriber(for: locale)
    if let request = try await AssetInventory.assetInstallationRequest(supporting: [transcriber]) {
      let observation = request.progress.observe(\.fractionCompleted) { reported, _ in
        progress(reported.fractionCompleted)
      }
      defer { observation.invalidate() }
      // Stop during a first download must not wait for it to end.
      try await withTaskCancellationHandler {
        try await request.downloadAndInstall()
      } onCancel: {
        request.progress.cancel()
      }
      try Task.checkCancellation()
    }
    return transcriber
  }

  /// Lets go of this app's oldest reserved locales when holding one more would be refused,
  /// and reserves `locale`. Before any module for `locale` asks for its assets: file
  /// transcription's and dictation's.
  ///
  /// One at a time for the whole process (`LocaleReservations.shared`): two requests for
  /// different new languages at the limit would otherwise both read the same reservations,
  /// both release the same oldest locale, and the second's reservation would be refused.
  static func makeRoomForLocale(_ locale: Locale) async {
    await LocaleReservations.shared.makeRoom(for: locale)
  }

  /// The locales to let go before `locale` can be used: none while this app holds fewer than
  /// `maximum` or already holds it, else the oldest, enough to leave one place.
  ///
  /// macOS lets an app hold a few speech locales (five on macOS 26) and refuses the next with
  /// "Too many allocated locales"; without this, the sixth language anyone tries would fail
  /// for good. Releasing drops only this app's claim: the system decides when the assets go.
  static func localesToRelease(reserved: [Locale], for locale: Locale, maximum: Int) -> [Locale] {
    let wanted = locale.identifier(.bcp47)
    guard reserved.count >= maximum,
      !reserved.contains(where: { $0.identifier(.bcp47) == wanted })
    else { return [] }
    return Array(reserved.prefix(reserved.count - maximum + 1))
  }

  /// Words from a result's runs.
  ///
  /// The engine times each run, and a run is usually a word but not always, so runs are split
  /// on whitespace and their span shared out by character count: an approximation, and far
  /// better than giving a whole phrase one instant.
  static func words(in run: AttributedString) -> [TimedWord] {
    var words = [TimedWord]()
    for element in run.runs {
      guard let range = element.audioTimeRange else { continue }
      let pieces = String(run[element.range].characters)
        .split(whereSeparator: \.isWhitespace).map(String.init)
      guard !pieces.isEmpty else { continue }

      let start = range.start.seconds
      let span = max(0, range.end.seconds - start)
      let characters = pieces.reduce(0) { $0 + $1.count }
      var cursor = start
      for piece in pieces {
        let share = characters > 0 ? span * Double(piece.count) / Double(characters) : 0
        words.append(TimedWord(text: piece, start: cursor, end: cursor + share))
        cursor += share
      }
    }
    return words
  }
}

public enum AppleSpeechError: Error, LocalizedError, Equatable {
  case requiresFileInput
  case unreadable(String)
  case noSupportedLocale(String)

  public var errorDescription: String? {
    switch self {
    case .requiresFileInput: "Apple Speech reads audio from a file."
    case .unreadable(let name): "“\(name)” couldn't be read as audio."
    case .noSupportedLocale(let identifier): "macOS can't transcribe \(identifier)."
    }
  }
}
