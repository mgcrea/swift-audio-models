import AudioModels
import Foundation
import SpeechTranscription
import Testing

@testable import MLXTranscription

/// The entry, the install check and the language the engine prompts with. No model.
@Suite("Cohere engine")
struct CohereEngineTests {
  @Test func theEntryPinsFourFilesAtOneCommit() throws {
    let entry = ModelEntry.cohereTranscribe2Nano
    let source = try #require(entry.huggingFace)
    #expect(source.repo == "nativ-community/cohere-transcribe-2.0-nano-8bit")
    #expect(source.revision == "799ef690ef530fe42b00cbe07d6eb3a401498cc8")
    #expect(source.format == .mlx)
    #expect(
      source.files.map(\.path) == [
        "config.json", "model.safetensors", "processor_config.json", "tokenizer.json",
      ])
    #expect(source.files.reduce(0) { $0 + $1.bytes } == 566_576_448)
    #expect(entry.step == .transcribe)
    #expect(entry.license == .apache2)
  }

  /// The committed small files are the pinned ones, so the offline tests read what ships.
  @Test func theFixturesAreThePinnedFiles() throws {
    let source = try #require(ModelEntry.cohereTranscribe2Nano.huggingFace)
    for file in source.files where file.path != "model.safetensors" {
      let data = try Data(contentsOf: Fixtures.checkpoint.appending(path: file.path))
      #expect(Int64(data.count) == file.bytes, "\(file.path)")
    }
  }

  @Test func aFolderMissingTheWeightsIsNotInstalled() throws {
    let source = try #require(ModelEntry.cohereTranscribe2Nano.huggingFace)
    #expect(!CohereEngine.isInstalled(source, in: Fixtures.checkpoint))
  }

  @Test func anotherEntryIsRefused() {
    #expect(throws: MLXTranscriptionError.wrongModel("demucs")) {
      try CohereEngine(
        entry: ModelEntry(
          id: "demucs", step: .separate, displayName: "x", summary: "x", source: .planned,
          license: .mit),
        folder: Fixtures.checkpoint)
    }
  }

  @Test func theHintIsUsedOnlyWhenTheModelKnowsIt() {
    func language(_ hint: LanguageCode?, expected: Set<LanguageCode> = []) -> LanguageCode? {
      CohereEngine.language(
        for: TranscriptionRequest(
          audio: .samples([], sampleRate: 16_000), languageHint: hint,
          expectedLanguages: expected))
    }
    #expect(language("ko") == "ko")
    #expect(language("ru") == nil)
    #expect(language(nil, expected: ["ja"]) == "ja")
    #expect(language(nil, expected: ["ja", "zh"]) == nil)
    #expect(language(nil, expected: ["ru"]) == nil)
  }

  /// The checkpoint's config.json decodes, with its 8-bit quantization and both heads.
  @Test func theConfigDecodes() throws {
    let config = try JSONDecoder().decode(
      CohereTranscribe2Config.self,
      from: Data(contentsOf: Fixtures.checkpoint.appending(path: "config.json")))
    #expect(config.quantization?.bits == 8)
    #expect(config.quantization?.groupSize == 64)
    #expect(config.alignment?.timestampLayer != nil)
    #expect(config.alignment?.boundaryLayer != nil)
  }

  /// With the GPU unavailable the engine waits, and goes on once it is available again.
  @Test func aClosedGateWaitsUntilItOpens() async throws {
    let gate = Gate()
    let waiting = Task.detached {
      try CohereEngine.wait(until: { gate.isOpen }, every: 0.01)
      return Date()
    }
    try await Task.sleep(for: .milliseconds(100))
    let opened = Date()
    gate.isOpen = true
    #expect(try await waiting.value >= opened)
  }

  /// A task cancelled while the GPU is unavailable stops waiting.
  @Test func cancellingStopsTheWait() async {
    let waiting = Task.detached {
      try CohereEngine.wait(until: { false }, every: 0.01)
    }
    try? await Task.sleep(for: .milliseconds(50))
    waiting.cancel()
    await #expect(throws: CancellationError.self) { try await waiting.value }
  }

  /// A script that only one of the model's languages writes names it, from one short sentence.
  @Test func aScriptOfOneLanguageNamesIt() {
    #expect(CohereEngine.scriptLanguage(of: "تشكلت في المحيط الأطلسي اليوم") == "ar")
    #expect(CohereEngine.scriptLanguage(of: "회의는 다음 주 목요일로 연기되었습니다.") == "ko")
    #expect(CohereEngine.scriptLanguage(of: "Η συνάντηση αναβλήθηκε.") == "el")
    #expect(CohereEngine.scriptLanguage(of: "The meeting with 김 was moved.") == nil)
    #expect(CohereEngine.scriptLanguage(of: "") == nil)
  }

  /// No gate means the GPU is always available.
  @Test func noGateNeverWaits() throws {
    try CohereEngine.wait(until: nil)
  }
}

private final class Gate: @unchecked Sendable {
  private let lock = NSLock()
  private var open = false
  var isOpen: Bool {
    get { lock.withLock { open } }
    set { lock.withLock { open = newValue } }
  }
}
