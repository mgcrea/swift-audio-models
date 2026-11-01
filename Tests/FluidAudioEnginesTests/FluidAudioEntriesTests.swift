import AudioModels
import Foundation
import StemSeparation
import Testing

@testable import FluidAudioEngines

/// The entries are data typed in by hand from Hugging Face listings, so these tests are their
/// spell-checker: a wrong commit, size or folder fails here, not on a user's Mac.
@Suite("FluidAudio entries")
struct FluidAudioEntriesTests {
  private let hex = Set("0123456789abcdef")
  private let entries: [ModelEntry] = [
    .parakeetV3, .parakeetV3Int4, .parakeetUltra, .parakeetV2, .pyannoteDiarizer,
    .nemotron3Diarizer,
  ]

  @Test func everyEntryPinsAFullCommit() throws {
    for entry in entries {
      let source = try #require(entry.sdk, "\(entry.id)")
      #expect(source.sdk == FluidAudioFetcher.sdk, "\(entry.id)")
      #expect(source.folderExtension == "fluid", "\(entry.id)")
      #expect(!source.pins.isEmpty, "\(entry.id)")
      for pin in source.pins {
        #expect(pin.repo.hasPrefix("FluidInference/"), "\(entry.id)")
        #expect(pin.revision.count == 40, "\(entry.id): revision must be a full commit")
        #expect(pin.revision.allSatisfy(hex.contains), "\(entry.id): revision is not hex")
      }
    }
  }

  /// The download's size and the weights' count and total, per entry, as listed at the pinned
  /// commits. A weight left out would install unchecked; a size off would show the wrong
  /// download and misjudge the free-space check.
  @Test func everyEntryHasItsBytesAndWeights() throws {
    let expected: [(ModelEntry, bytes: Int64, weights: Int, weightBytes: Int64)] = [
      (.parakeetV3, 483_257_242, 3, 481_434_956),
      (.parakeetV3Int4, 335_897_098, 3, 334_160_076),
      (.parakeetUltra, 632_314_500, 3, 630_459_084),
      (.parakeetV2, 464_413_250, 2, 459_617_152),
      (.pyannoteDiarizer, 21_786_966, 1, 13_412_288),
      (.nemotron3Diarizer, 199_096_509, 1, 198_590_592),
    ]
    #expect(expected.map(\.0.id) == entries.map(\.id))
    for (entry, bytes, count, weightBytes) in expected {
      let source = try #require(entry.sdk, "\(entry.id)")
      #expect(source.bytes == bytes, "\(entry.id)")
      #expect(entry.totalBytes == bytes, "\(entry.id)")
      #expect(source.weights.count == count, "\(entry.id)")
      #expect(source.weights.reduce(0) { $0 + $1.bytes } == weightBytes, "\(entry.id)")
      #expect(weightBytes < bytes, "\(entry.id): the weights are part of the download")
      for file in source.weights {
        #expect(file.sha256.count == 64 && file.sha256.allSatisfy(hex.contains), "\(file.path)")
      }
    }
  }

  @Test func idsAndStepsAreTheOnesAppsStore() {
    #expect(
      entries.map(\.id) == [
        "parakeet-tdt-0.6b-v3", "parakeet-tdt-0.6b-v3-int4", "parakeet-ultra",
        "parakeet-tdt-0.6b-v2", "pyannote-community-1", "nemotron-3-diarization-fast128",
      ])
    #expect(
      entries.map(\.step) == [
        .transcribe, .transcribe, .transcribe, .transcribe, .diarize, .diarize,
      ]
    )
  }

  @Test func everyEntryIsAFluidAudioModel() {
    for entry in entries {
      #expect(FluidAudioModel.of(entry) != nil, "\(entry.id)")
    }
    #expect(FluidAudioModel.of(.demucs6Stem) == nil)
  }

  /// FluidAudio's loaders and CLI write `parakeet-tdt-0.6b-v3`, not the repo's
  /// `parakeet-tdt-0.6b-v3-coreml`, and the weights are checked where they write them.
  @Test func weightsLiveUnderFluidAudiosFolderNames() throws {
    let folders: [(ModelEntry, String)] = [
      (.parakeetV3, "parakeet-tdt-0.6b-v3"),
      (.parakeetV3Int4, "parakeet-tdt-0.6b-v3"),
      (.parakeetUltra, "parakeet-ultra"),
      (.parakeetV2, "parakeet-tdt-0.6b-v2"),
      (.pyannoteDiarizer, "speaker-diarization"),
      (.nemotron3Diarizer, "nemotron-3-diarization"),
    ]
    for (entry, folder) in folders {
      let model = try #require(FluidAudioModel.of(entry), "\(entry.id)")
      #expect(model.folderName == folder, "\(entry.id)")
      for file in try #require(entry.sdk).weights {
        #expect(file.path.split(separator: "/").first.map(String.init) == folder, "\(file.path)")
      }
    }
  }

  /// CC BY asks for credit and for a modification to be indicated, and these weights are
  /// FluidInference's Core ML conversions: the credit names both.
  @Test func namesItsAuthorsLicencesAndCredits() {
    for entry in [ModelEntry.parakeetV3, .parakeetV3Int4, .parakeetV2] {
      #expect(entry.author == "NVIDIA", "\(entry.id)")
      #expect(entry.license == .ccBy4, "\(entry.id)")
      #expect(
        entry.attribution
          == "Parakeet TDT 0.6B by NVIDIA, Core ML conversion by FluidInference", "\(entry.id)")
    }
    #expect(ModelEntry.parakeetUltra.author == "moondream")
    #expect(ModelEntry.parakeetUltra.license == .ccBy4)
    #expect(ModelEntry.parakeetUltra.attribution?.contains("by NVIDIA") == true)
    #expect(ModelEntry.pyannoteDiarizer.author == "pyannote")
    #expect(ModelEntry.pyannoteDiarizer.license == .ccBy4)
    #expect(ModelEntry.nemotron3Diarizer.author == "NVIDIA")
    #expect(ModelEntry.nemotron3Diarizer.license.name == "OpenMDW 1.1")
    #expect(License.ccBy4.url.absoluteString == "https://creativecommons.org/licenses/by/4.0/")
  }

  /// Silero's entry has tests of its own: its step is not a transcriber's or a diarizer's,
  /// and its weights are one small compiled model.
  @Test func vadEntryIsPinnedToACommit() throws {
    let source = try #require(ModelEntry.sileroVad.sdk)
    #expect(source.sdk == FluidAudioFetcher.sdk)
    #expect(source.folderExtension == "fluid")
    #expect(source.pins.map(\.repo) == ["FluidInference/silero-vad-coreml"])
    for pin in source.pins {
      #expect(pin.revision.count == 40 && pin.revision.allSatisfy(hex.contains), "\(pin.repo)")
    }
    #expect(!source.weights.isEmpty)
    for file in source.weights {
      #expect(file.sha256.count == 64 && file.sha256.allSatisfy(hex.contains), "\(file.path)")
      #expect(file.bytes > 0, "\(file.path)")
    }
  }

  @Test func vadEntryDeclaresTheSpeechStep() {
    #expect(ModelEntry.sileroVad.id == "silero-vad")
    #expect(ModelEntry.sileroVad.step == .detectSpeech)
  }

  /// What FluidAudio fetches for the VAD, as listed at the pinned commit: the compiled model's
  /// five files and the root `config.json`.
  @Test func vadEntryBytesAreTheSumOfItsFiles() throws {
    let source = try #require(ModelEntry.sileroVad.sdk)
    let files: [Int64] = [243, 625, 3_335, 176_918, 882_304, 2]
    #expect(source.bytes == files.reduce(0, +))
    #expect(ModelEntry.sileroVad.totalBytes == source.bytes)
    #expect(source.weights.count == 1)
    #expect(source.weights.reduce(0) { $0 + $1.bytes } == 882_304)
    #expect(882_304 < source.bytes, "the weights are part of the download")
  }

  /// Silero VAD is MIT; its model card credits the Silero Team for the model and FluidAudio
  /// for the conversion.
  @Test func vadNamesItsAuthorLicenceAndCredit() throws {
    let entry = ModelEntry.sileroVad
    #expect(entry.author == "Silero Team")
    #expect(entry.license == .mit)
    #expect(entry.attribution == "Silero VAD by Silero Team, Core ML conversion by FluidAudio")
    let model = try #require(FluidAudioModel.of(entry))
    #expect(model.folderName == "silero-vad")
    for file in try #require(entry.sdk).weights {
      #expect(file.path.hasPrefix("silero-vad/"), "\(file.path)")
    }
  }

  @Test func noUserStringHasAnEmDashOrAnApp() {
    for entry in entries + [.sileroVad] {
      for text in [entry.displayName, entry.summary, entry.attribution ?? ""] {
        #expect(!text.contains("—"), "\(entry.id): \(text)")
        for app in ["Pochette", "Pupitre", "Cadence"] {
          #expect(!text.contains(app), "\(entry.id): \(text)")
        }
      }
      #expect(!entry.summary.isEmpty, "\(entry.id)")
      #expect(entry.attribution?.isEmpty == false, "\(entry.id)")
    }
  }
}
