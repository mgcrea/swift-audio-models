@preconcurrency import AVFoundation
import Foundation
import Speech
import SpeechTranscription

/// Dictation on Apple's `SpeechAnalyzer`. Moved from Cadence's CadenceEngines, with Armada's
/// contextual strings and the reserved-locale release `AppleSpeechEngine` does.
///
/// **`DictationTranscriber`, not the `SpeechTranscriber` the file engine uses.** It is tuned
/// for short, punctuated speech typed into a field, which is what this is, and it streams
/// natively: finished stretches arrive final, and the one still being revised arrives
/// volatile, replacing the last volatile one.
///
/// **It needs a language up front**, unlike Parakeet. `nil` means the device's own; a
/// language the system does not offer falls back as `AppleSpeechEngine` does, to the same
/// language in its home region, then to English.
public struct AppleDictationRecognizer: DictationRecognizer {
  /// A result stream that never ends after finalizing must not hold the text hostage.
  private static let finishDeadline: Duration = .seconds(3)
  /// Armada's bounds, which `SpeechAnalyzer` takes without complaint: more strings, or longer
  /// ones, are names and titles that would not be said as they are written.
  static let maximumContextualStrings = 100
  static let maximumContextualLength = 60

  public let language: LanguageCode?
  /// Words the speaker is likely to say, given to the analyzer's context: names of projects,
  /// people, sessions. Already bounded (`contextual(_:)`).
  public let contextualStrings: [String]

  public init(language: LanguageCode?, contextualStrings: [String] = []) {
    self.language = language
    self.contextualStrings = Self.contextual(contextualStrings)
  }

  /// The strings worth giving the analyzer, as Armada keeps them: trimmed, none empty or over
  /// 60 characters (dropped, not cut: half a title is not what anyone says), each once whatever
  /// its case, the first 100.
  static func contextual(_ strings: [String]) -> [String] {
    var seen = Set<String>()
    var kept = [String]()
    for string in strings {
      let trimmed = string.trimmingCharacters(in: .whitespacesAndNewlines)
      guard !trimmed.isEmpty, trimmed.count <= maximumContextualLength,
        seen.insert(trimmed.lowercased()).inserted
      else { continue }
      kept.append(trimmed)
      if kept.count == maximumContextualStrings { break }
    }
    return kept
  }

  public func warmUp() async throws {
    _ = try await makeTranscriber()
  }

  public func start() async throws -> LiveDictation {
    let transcriber = try await makeTranscriber()
    let analyzer = SpeechAnalyzer(modules: [transcriber])
    guard let format = await SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: [transcriber])
    else { throw DictationError.unsupportedAudioFormat }
    try await analyzer.prepareToAnalyze(in: format)
    if !contextualStrings.isEmpty {
      let context = AnalysisContext()
      context.contextualStrings[.general] = contextualStrings
      // A hint the analyzer refuses costs some accuracy on names, not the dictation.
      try? await analyzer.setContext(context)
    }

    let (partials, output) = AsyncStream<String>.makeStream(bufferingPolicy: .bufferingNewest(1))
    let text = AppleDictationText()
    // Subscribed before any audio is fed, as the file engine does: a result stream taken
    // afterwards races the first results. Returns the stream's failure, if it had one.
    let results = Task { () -> (any Error)? in
      do {
        for try await result in transcriber.results {
          output.yield(await text.absorb(String(result.text.characters), isFinal: result.isFinal))
        }
        return nil
      } catch {
        return error
      }
    }

    let (inputs, input) = AsyncStream<AnalyzerInput>.makeStream()
    do {
      try await analyzer.start(inputSequence: inputs)
    } catch {
      results.cancel()
      output.finish()
      await analyzer.cancelAndFinishNow()
      throw error
    }

    return LiveDictation(
      format: format,
      feed: { buffer in input.yield(AnalyzerInput(buffer: buffer)) },
      partials: partials,
      finish: {
        input.finish()
        var finalizing: (any Error)?
        do {
          try await analyzer.finalizeAndFinishThroughEndOfInput()
        } catch {
          finalizing = error
        }
        let deadline = Task {
          try? await Task.sleep(for: Self.finishDeadline)
          results.cancel()
        }
        let failed = await results.value
        deadline.cancel()
        output.finish()
        try Task.checkCancellation()
        // The results' own error over the analyzer's: a module that fails makes the analyzer's
        // waiting methods throw `CancellationError`, and that stands for it. A stream the
        // deadline cancelled is not a failure: its text so far is the text. Finalizing alone
        // failing after words were heard costs at most the last volatile stretch's final
        // form, so the words are returned, as Cadence did.
        let heard = await text.current
        if let error = Self.failure(results: failed, finalizing: finalizing, heard: heard) {
          throw DictationError.recognitionFailed(error.localizedDescription)
        }
        return heard
      },
      cancel: {
        input.finish()
        results.cancel()
        output.finish()
        await analyzer.cancelAndFinishNow()
      }
    )
  }

  /// The failure a finish reports, if any, never a `CancellationError`, which here only says
  /// the stream was stopped: the results' error whatever was heard; the analyzer's failing to
  /// finalize only when nothing was heard, since the words that did arrive are the dictation.
  static func failure(results: (any Error)?, finalizing: (any Error)?, heard: String)
    -> (any Error)?
  {
    if let results, !(results is CancellationError) { return results }
    if let finalizing, !(finalizing is CancellationError), heard.isEmpty { return finalizing }
    return nil
  }

  private func makeTranscriber() async throws -> DictationTranscriber {
    let locale = try await Self.locale(for: language)
    await AppleSpeechEngine.makeRoomForLocale(locale)
    let transcriber = DictationTranscriber(
      locale: locale,
      contentHints: [.shortForm],
      transcriptionOptions: [.punctuation],
      reportingOptions: [.volatileResults, .frequentFinalization],
      attributeOptions: []
    )
    if let request = try await AssetInventory.assetInstallationRequest(supporting: [transcriber]) {
      try await request.downloadAndInstall()
    }
    return transcriber
  }

  /// The languages dictation can use, installed or not, for a Settings picker.
  public static func supportedLanguages() async -> Set<LanguageCode> {
    Set(
      await DictationTranscriber.supportedLocales.compactMap {
        $0.language.languageCode.map { LanguageCode($0.identifier) }
      })
  }

  static func locale(for language: LanguageCode?) async throws -> Locale {
    let requested = AppleSpeechEngine.requestedLocale(hint: language, fallback: .current)
    guard
      let locale = AppleSpeechEngine.resolve(
        requested, among: await DictationTranscriber.supportedLocales)
    else { throw DictationError.noSupportedLanguage }
    return locale
  }
}

/// Final segments joined, with the volatile tail on the end.
private actor AppleDictationText {
  private var finalized = ""
  private var volatile = ""

  var current: String {
    (finalized + volatile).trimmingCharacters(in: .whitespacesAndNewlines)
  }

  func absorb(_ text: String, isFinal: Bool) -> String {
    if isFinal {
      finalized += text
      volatile = ""
    } else {
      volatile = text
    }
    return current
  }
}
