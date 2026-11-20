import Accelerate
import CoreML
import FluidAudio
import Foundation

/// A voice for a stretch of audio, in the space of pyannote Community-1's speaker centroids:
/// the same FBANK and WeSpeaker models, fed the way FluidAudio's own span re-embedding feeds
/// them. That is what lets a diarizer without embeddings (Nemotron) produce voices a library
/// built from pyannote's can be matched against.
///
/// A copy of `OfflineEmbeddingExtractor.embedSpan` and of `SilenceAwareFbank`, FluidAudio
/// 0.17.7, both `internal` there. Only the plumbing differs: shapes are read from the models'
/// descriptions rather than resolved with fallbacks, since the bundle pinned in
/// `ModelEntry.pyannoteDiarizer` has fixed ones. `LiveFluidAudioTests` holds the copy to its
/// source by embedding pyannote's own segments and comparing with pyannote's centroids. When
/// FluidAudio makes `embedSpan` public, this goes.
struct SpanVoiceEmbedder {

  enum Failure: Error, Equatable {
    case unexpectedModel(String)
    case emptySpan
  }

  static let sampleRate = 16_000

  private let fbankModel: MLModel
  private let embeddingModel: MLModel
  private let audioShape: [NSNumber]
  private let weightsShape: [NSNumber]
  private let windowSamples: Int
  private let weightFrames: Int
  private let memory = ANEMemoryOptimizer()

  init(models: OfflineDiarizerModels, config: OfflineDiarizerConfig = .default) throws {
    fbankModel = models.fbankModel
    embeddingModel = models.embeddingModel

    let fbankInputs = models.fbankModel.modelDescription.inputDescriptionsByName
    let embeddingInputs = models.embeddingModel.modelDescription.inputDescriptionsByName
    guard let audio = fbankInputs["audio"]?.multiArrayConstraint,
      models.fbankModel.modelDescription.outputDescriptionsByName["fbank_features"] != nil,
      embeddingInputs["fbank_features"] != nil,
      let weights = embeddingInputs["weights"]?.multiArrayConstraint,
      models.embeddingModel.modelDescription.outputDescriptionsByName["embedding"] != nil
    else { throw Failure.unexpectedModel("inputs or outputs renamed") }

    audioShape = try Self.fixedShape(audio, name: "audio")
    weightsShape = try Self.fixedShape(weights, name: "weights")
    windowSamples = min(config.samplesPerWindow, audioShape.last!.intValue)
    weightFrames = weightsShape.last!.intValue
  }

  /// The raw 256-number embedding of `start` to `end` of `samples` (16 kHz mono), not
  /// normalized, as pyannote's centroids are not. A span longer than the model's window is
  /// cut to it; a shorter one is repeated end to end to fill it, since zero padding would
  /// drag the FBANK's per-window mean to the log floor and lose the voice (FluidAudio #968).
  func embed(_ samples: [Float], from start: TimeInterval, to end: TimeInterval) throws -> [Float] {
    let rate = Double(Self.sampleRate)
    let first = max(0, Int((start * rate).rounded()))
    let last = min(samples.count, Int((end * rate).rounded()))
    let length = min(last - first, windowSamples)
    guard length > 0 else { throw Failure.emptySpan }

    let window = Self.tiled(samples[first..<(first + length)], length: windowSamples)

    let audio = try memory.createAlignedArray(shape: audioShape, dataType: .float32)
    let audioPointer = audio.dataPointer.assumingMemoryBound(to: Float.self)
    vDSP_vclr(audioPointer, 1, vDSP_Length(audio.count))
    window.withUnsafeBufferPointer {
      audioPointer.update(from: $0.baseAddress!, count: min(window.count, audio.count))
    }

    let fbankOutput = try fbankModel.prediction(
      from: ZeroCopyDiarizerFeatureProvider(features: ["audio": MLFeatureValue(multiArray: audio)])
    )
    guard let features = fbankOutput.featureValue(for: "fbank_features")?.multiArrayValue else {
      throw Failure.unexpectedModel("no fbank_features")
    }
    Self.recenterOnSignal(features, audio: audio)

    // Every frame holds the span's own audio, so the mask covers the whole window.
    let weights = try memory.createAlignedArray(shape: weightsShape, dataType: .float32)
    let weightsPointer = weights.dataPointer.assumingMemoryBound(to: Float.self)
    vDSP_vclr(weightsPointer, 1, vDSP_Length(weights.count))
    var one: Float = 1
    vDSP_vfill(&one, weightsPointer, 1, vDSP_Length(min(weightFrames, weights.count)))

    let output = try embeddingModel.prediction(
      from: ZeroCopyDiarizerFeatureProvider(features: [
        "fbank_features": MLFeatureValue(multiArray: features),
        "weights": MLFeatureValue(multiArray: weights),
      ])
    )
    guard let embedding = output.featureValue(for: "embedding")?.multiArrayValue else {
      throw Failure.unexpectedModel("no embedding")
    }
    let pointer = embedding.dataPointer.assumingMemoryBound(to: Float.self)
    return Array(UnsafeBufferPointer(start: pointer, count: embedding.count))
  }

  /// Each speaker's voice: the mean of their spans' embeddings, as pyannote's centroid is the
  /// mean of its segments'. A span that fails to embed, or embeds to a non-finite number (one
  /// NaN would make the whole mean NaN), is skipped; a speaker none of whose spans embedded is
  /// left out.
  func voices(_ samples: [Float], spans: [String: [SoloSpans.Span]]) -> [String: [Float]] {
    spans.compactMapValues { spans in
      let embeddings = spans.compactMap { try? embed(samples, from: $0.start, to: $0.end) }
        .filter { $0.allSatisfy(\.isFinite) }
      return Self.mean(embeddings)
    }
  }

  static func mean(_ vectors: [[Float]]) -> [Float]? {
    guard let first = vectors.first, vectors.allSatisfy({ $0.count == first.count }) else {
      return nil
    }
    var sum = [Float](repeating: 0, count: first.count)
    for vector in vectors { vDSP.add(sum, vector, result: &sum) }
    return vDSP.multiply(1 / Float(vectors.count), sum)
  }

  /// Repeats `span` end to end until it fills `length` samples.
  static func tiled(_ span: ArraySlice<Float>, length: Int) -> [Float] {
    guard !span.isEmpty else { return [Float](repeating: 0, count: length) }
    var window = [Float]()
    window.reserveCapacity(length)
    while window.count < length {
      window.append(contentsOf: span.prefix(length - window.count))
    }
    return window
  }

  private static func fixedShape(_ constraint: MLMultiArrayConstraint, name: String) throws
    -> [NSNumber]
  {
    let shape = constraint.shapeConstraint.enumeratedShapes.first ?? constraint.shape
    guard !shape.isEmpty, shape.allSatisfy({ $0.intValue > 0 }) else {
      throw Failure.unexpectedModel("\(name) has no fixed shape")
    }
    return shape
  }

  // MARK: - SilenceAwareFbank (FluidAudio #981)

  /// The bundled FBANK subtracts each band's mean over the window, and a frame of exact
  /// digital silence sits at the log floor, so silence drags every speech frame with it.
  /// Re-centring on the frames that hold signal undoes that. Windows without a silent frame
  /// are left untouched.
  private static func recenterOnSignal(_ features: MLMultiArray, audio: MLMultiArray) {
    guard features.dataType == .float32, audio.dataType == .float32, features.shape.count == 4
    else { return }
    let bands = features.shape[2].intValue
    let frames = features.shape[3].intValue
    let bandStride = features.strides[2].intValue
    let frameStride = features.strides[3].intValue
    let samples = UnsafeBufferPointer(
      start: audio.dataPointer.assumingMemoryBound(to: Float.self), count: audio.count)
    let silent = silentFrames(samples, frameCount: frames)

    let voiced = silent.indices.filter { !silent[$0] }
    guard !voiced.isEmpty, voiced.count < silent.count else { return }
    let base = features.dataPointer.assumingMemoryBound(to: Float.self)
    for band in 0..<bands {
      let row = base + band * bandStride
      var sum: Float = 0
      for frame in voiced { sum += row[frame * frameStride] }
      let mean = sum / Float(voiced.count)
      for frame in silent.indices { row[frame * frameStride] -= mean }
    }
  }

  /// FBANK frames are 25 ms every 10 ms at 16 kHz; a frame is silent when all its samples are
  /// exactly zero.
  static func silentFrames(_ audio: UnsafeBufferPointer<Float>, frameCount: Int) -> [Bool] {
    let frameLength = 400
    let frameShift = 160
    var nonZeroBefore = [Int](repeating: 0, count: audio.count + 1)
    for index in 0..<audio.count {
      nonZeroBefore[index + 1] = nonZeroBefore[index] + (audio[index] != 0 ? 1 : 0)
    }
    return (0..<frameCount).map { frame in
      let start = min(frame * frameShift, audio.count)
      let end = min(start + frameLength, audio.count)
      return nonZeroBefore[end] == nonZeroBefore[start]
    }
  }
}
