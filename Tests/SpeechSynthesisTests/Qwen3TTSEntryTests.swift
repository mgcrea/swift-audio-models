import AudioModels
import Foundation
import Testing

@testable import SpeechSynthesis

/// The entry is data typed in from the Hugging Face API, so these are its spell-checker: a
/// typo in a hash or a path fails here, not on a user's Mac.
@Suite("Qwen3-TTS entry")
struct Qwen3TTSEntryTests {
  private let hex = Set("0123456789abcdef")
  private let entry = ModelEntry.qwen3TTS06BBase8bit

  @Test func isPinnedAndChecked() throws {
    let source = try #require(entry.huggingFace)
    #expect(source.revision == "50f45ef0047cde7e84c2ef04326acb8ada2436a7")
    #expect(source.revision.count == 40 && source.revision.allSatisfy(hex.contains))
    // The repository keeps its files at the root.
    #expect(source.packagePath == "")
    #expect(Set(source.files.map(\.path)).count == source.files.count)
    for file in source.files {
      #expect(!file.path.hasPrefix("/"), "\(file.path)")
      #expect(file.bytes > 0, "\(file.path) has no size")
      #expect(file.sha256.count == 64 && file.sha256.allSatisfy(hex.contains), "\(file.path)")
    }
  }

  /// Every file the loader reads, and only those: 8 files, 1.99 GB.
  @Test func pinsTheFilesTheLoaderReads() throws {
    let source = try #require(entry.huggingFace)
    #expect(
      source.files.map(\.path) == [
        "config.json", "generation_config.json", "merges.txt", "model.safetensors",
        "tokenizer_config.json", "vocab.json", "speech_tokenizer/config.json",
        "speech_tokenizer/model.safetensors",
      ])
    #expect(entry.totalBytes == 1_991_218_425)
    #expect(source.format == .mlx)
  }

  @Test func everyFileHasADownloadURL() throws {
    let source = try #require(entry.huggingFace)
    let weights = try #require(
      source.files.first { $0.path == "speech_tokenizer/model.safetensors" })
    #expect(
      source.url(for: weights).absoluteString
        == "https://huggingface.co/mlx-community/Qwen3-TTS-12Hz-0.6B-Base-8bit/resolve/"
        + "50f45ef0047cde7e84c2ef04326acb8ada2436a7/speech_tokenizer/model.safetensors")
    for file in source.files {
      #expect(source.url(for: file).host() == "huggingface.co", "\(file.path)")
    }
  }

  @Test func isTheSpeakStepsAndCreditsAlibaba() {
    #expect(entry.id == "qwen3-tts-0.6b-base-8bit")
    #expect(entry.step == .speak)
    #expect(entry.author == "Alibaba (Qwen team)")
    #expect(entry.license == .apache2)
    #expect(entry.attribution?.contains("Qwen3-TTS") == true)
    #expect(!entry.summary.contains("—"))
  }

  /// MIT asks for mlx-audio-swift's copyright and licence to travel with the code; Apache 2.0
  /// for the model's attribution.
  @Test func theNoticeShipsWithTheCode() throws {
    let text = try String(contentsOf: SpeechSynthesisResources.notice, encoding: .utf8)
    #expect(text.contains("Copyright (c) 2025 Prince Canuma"))
    #expect(text.contains("Permission is hereby granted, free of charge"))
    #expect(text.contains("Qwen3-TTS"))
    #expect(text.contains("Apache License"))
  }
}
