import Accelerate
import FluidAudio
import Foundation

/// A voice for a stretch of audio, in the space of pyannote Community-1's speaker centroids:
/// FluidAudio's `OfflineDiarizerManager.embedSpans` (public since 0.18.0), which feeds the
/// same FBANK and WeSpeaker models a span the way its own re-embedding does, repeated to fill
/// the window rather than zero-padded (FluidAudio #968) and re-centred on the frames that hold
/// signal (#981). That is what lets a diarizer without embeddings (Nemotron) produce voices a
/// library built from pyannote's can be matched against. `LiveFluidAudioTests` holds it to
/// pyannote's own centroids.
///
/// Until 0.18.0 this was a copy of the internal `embedSpan`, which truncated a span longer
/// than a window where `embedSpans` averages its pieces. `SoloSpans` never hands over a span
/// longer than a window, so the two agree here.
///
/// `@unchecked Sendable` for the manager, a non-`Sendable` class written once, here: its span
/// embedding runs on an actor of its own, one call at a time.
struct SpanVoiceEmbedder: @unchecked Sendable {

  private let manager: OfflineDiarizerManager

  init(models: OfflineDiarizerModels) {
    manager = OfflineDiarizerManager(config: .default)
    manager.initialize(models: models)
  }

  /// Each speaker's voice: the mean of their spans' raw embeddings, as pyannote's centroid is
  /// the mean of its segments'. All the spans go in one call, which FluidAudio batches. A span
  /// FluidAudio would refuse (not finite, reversed, or starting after the audio ends) is left
  /// out first, since one refusal fails the whole call; an embedding that is not finite (one
  /// NaN would make the whole mean NaN) is skipped; a speaker none of whose spans embedded is
  /// left out. A call that fails anyway, cancellation included, gives no voices.
  func voices(_ samples: [Float], spans: [String: [SoloSpans.Span]]) async -> [String: [Float]] {
    let seconds = Double(samples.count) / Double(OfflineDiarizerConfig.default.sampleRate)
    let queued = spans.flatMap { key, spans in
      spans.filter {
        $0.start.isFinite && $0.end.isFinite && $0.start < $0.end && $0.start < seconds
      }
      .map { (key: key, range: $0.start..<$0.end) }
    }
    guard !queued.isEmpty,
      let embeddings = try? await manager.embedSpans(
        audioSource: ArrayAudioSampleSource(samples: samples), spans: queued.map(\.range)),
      embeddings.count == queued.count
    else { return [:] }

    var bySpeaker: [String: [[Float]]] = [:]
    for (span, embedding) in zip(queued, embeddings) where embedding.allSatisfy(\.isFinite) {
      bySpeaker[span.key, default: []].append(embedding)
    }
    return bySpeaker.compactMapValues(Self.mean)
  }

  static func mean(_ vectors: [[Float]]) -> [Float]? {
    guard let first = vectors.first, vectors.allSatisfy({ $0.count == first.count }) else {
      return nil
    }
    var sum = [Float](repeating: 0, count: first.count)
    for vector in vectors { vDSP.add(sum, vector, result: &sum) }
    return vDSP.multiply(1 / Float(vectors.count), sum)
  }
}
