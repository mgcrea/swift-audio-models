import Accelerate
import CoreML
import Foundation

/// HTDemucs through Core ML, over a whole song. The model takes a fixed-length stereo chunk
/// (`audio`, shape 1×2×segment) and returns every stem for it (`sources`, 1×stems×2×segment);
/// the spectral transforms are inside the model. This follows
/// docs/spikes/2026-09-25-htdemucs-coreml/separate.swift, which matched PyTorch to 70–84 dB.
public final class DemucsSeparator: StemSeparator, @unchecked Sendable {
  // @unchecked: MLModel is used for one prediction at a time, from one `separate` call.
  private let model: MLModel
  private let segment: Int
  private let names: [String]

  public init(compiledModel: URL, entry: ModelEntry) async throws {
    let configuration = MLModelConfiguration()
    // The Neural Engine gives identical output and loads slower; the model card agrees.
    configuration.computeUnits = .cpuAndGPU
    model = try await MLModel.load(contentsOf: compiledModel, configuration: configuration)
    let description = model.modelDescription
    // Shape 1×2×segment in, 1×stems×2×segment out: channel counts and the output's sample
    // length are load-bearing, not cosmetic — `accumulate` reads the output through raw
    // pointers at `stem * strides[1] + channel * strides[2] + i * strides[3]`, and a
    // shorter-than-segment output would read past its end for the tail of every chunk.
    guard let input = description.inputDescriptionsByName["audio"]?.multiArrayConstraint,
      input.shape.count == 3, input.shape[1].intValue == 2,
      let output = description.outputDescriptionsByName["sources"]?.multiArrayConstraint,
      output.shape.count == 4, output.shape[2].intValue == 2
    else { throw SeparationError.unexpectedModel("no audio input or sources output") }
    guard output.shape[1].intValue == entry.outputs.count else {
      throw SeparationError.unexpectedModel(
        "\(output.shape[1]) stems, the registry lists \(entry.outputs.count)")
    }
    let segmentLength = input.shape[2].intValue
    guard output.shape[3].intValue >= segmentLength else {
      throw SeparationError.unexpectedModel(
        "sources length \(output.shape[3]) is shorter than the \(segmentLength)-sample segment")
    }
    segment = segmentLength
    names = entry.outputs
  }

  @concurrent
  public func separate(
    _ audio: StereoAudio, progress: @escaping @Sendable (Int, Int) -> Void
  ) async throws -> Stems {
    let total = audio.count
    let stemCount = names.count
    guard total > 0 else {
      return Stems(names: names, audio: names.map { _ in StereoAudio(left: [], right: []) })
    }
    let (mean, std) = DemucsChunking.normalisation(left: audio.left, right: audio.right)
    let offsets = DemucsChunking.offsets(total: total, segment: segment)
    let weights = DemucsChunking.weights(segment: segment)
    // One array per stem per channel, filled chunk by chunk, de-normalised in place below and
    // moved into the result — never duplicated into a second, equally large structure.
    var left = [[Float]](repeating: [Float](repeating: 0, count: total), count: stemCount)
    var right = [[Float]](repeating: [Float](repeating: 0, count: total), count: stemCount)
    var weightSum = [Float](repeating: 0, count: total)
    let input = try MLMultiArray(shape: [1, 2, NSNumber(value: segment)], dataType: .float32)

    for (index, offset) in offsets.enumerated() {
      try Task.checkCancellation()
      let count = min(segment, total - offset)
      input.withUnsafeMutableBufferPointer(ofType: Float.self) { buffer, strides in
        let channelStride = strides[1]
        for (channel, samples) in [audio.left, audio.right].enumerated() {
          let base = channel * channelStride
          for i in 0..<count { buffer[base + i] = (samples[offset + i] - mean) / std }
          for i in count..<segment { buffer[base + i] = 0 }
        }
      }
      let features = try MLDictionaryFeatureProvider(dictionary: ["audio": input])
      let result = try await model.prediction(from: features)
      guard let sources = result.featureValue(for: "sources")?.multiArrayValue else {
        throw SeparationError.unexpectedModel("no sources in the prediction")
      }
      let strides = sources.strides.map(\.intValue)
      for stem in 0..<stemCount {
        try left[stem].withUnsafeMutableBufferPointer { destination in
          try Self.accumulate(
            sources, strides: strides, stem: stem, channel: 0, count: count,
            weights: weights, into: destination, at: offset)
        }
        try right[stem].withUnsafeMutableBufferPointer { destination in
          try Self.accumulate(
            sources, strides: strides, stem: stem, channel: 1, count: count,
            weights: weights, into: destination, at: offset)
        }
      }
      for i in 0..<count { weightSum[offset + i] += weights[i] }
      progress(index + 1, offsets.count)
    }

    // De-normalise in place (divide by the summed weights, then undo the global mix
    // normalisation) and move each channel straight into its `StereoAudio`: `left[stem]` and
    // `right[stem]` are read once each and never written again, so this is a reference move
    // under copy-on-write, not a second full-size copy of the song.
    var stems: [StereoAudio] = []
    stems.reserveCapacity(stemCount)
    for stem in 0..<stemCount {
      Self.denormalise(&left[stem], weightSum: weightSum, mean: mean, std: std)
      Self.denormalise(&right[stem], weightSum: weightSum, mean: mean, std: std)
      stems.append(StereoAudio(left: left[stem], right: right[stem]))
    }
    return Stems(names: names, audio: stems)
  }

  /// `channel = channel / weightSum * std + mean`, entirely in place through raw pointers:
  /// `vDSP_vdiv` and `vDSP_vsmsa` both read a position before they write it, so the same
  /// buffer standing in as both source and destination is safe, and no second array of the
  /// song's length is ever allocated.
  private static func denormalise(
    _ channel: inout [Float], weightSum: [Float], mean: Float, std: Float
  ) {
    channel.withUnsafeMutableBufferPointer { buffer in
      weightSum.withUnsafeBufferPointer { sum in
        vDSP_vdiv(
          sum.baseAddress!, 1, buffer.baseAddress!, 1, buffer.baseAddress!, 1,
          vDSP_Length(buffer.count))
      }
      var scale = std
      var shift = mean
      vDSP_vsmsa(
        buffer.baseAddress!, 1, &scale, &shift, buffer.baseAddress!, 1, vDSP_Length(buffer.count))
    }
  }

  /// Reads the output by its element type: the FP32 package returns Float32, the FP16 one
  /// Float16 with padded rows.
  private static func accumulate(
    _ array: MLMultiArray, strides: [Int], stem: Int, channel: Int, count: Int,
    weights: [Float], into destination: UnsafeMutableBufferPointer<Float>, at start: Int
  ) throws {
    switch array.dataType {
    case .float32:
      array.withUnsafeBufferPointer(ofType: Float.self) { source in
        DemucsChunking.accumulate(
          source, strides: strides, stem: stem, channel: channel, count: count,
          weights: weights, into: destination, at: start)
      }
    case .float16:
      array.withUnsafeBufferPointer(ofType: Float16.self) { source in
        DemucsChunking.accumulate(
          source, strides: strides, stem: stem, channel: channel, count: count,
          weights: weights, into: destination, at: start)
      }
    default:
      throw SeparationError.unexpectedModel("output type \(array.dataType.rawValue)")
    }
  }
}
