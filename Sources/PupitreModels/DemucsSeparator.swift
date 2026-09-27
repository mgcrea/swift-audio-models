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

  /// `computeUnits` is the CPU alone by default. On macOS 27 the GPU gives wrong output
  /// whenever another process uses it, with no error (docs/spikes/2026-09-25-htdemucs-coreml);
  /// the Neural Engine gives the GPU's output and loads slower; the CPU is exact, at about 27 s
  /// a song. On the GPU, MLXDemucsSeparator is the correct path.
  public init(
    compiledModel: URL, entry: ModelEntry, computeUnits: MLComputeUnits = .cpuOnly
  ) async throws {
    let configuration = MLModelConfiguration()
    configuration.computeUnits = computeUnits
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
    let input = try MLMultiArray(shape: [1, 2, NSNumber(value: segment)], dataType: .float32)
    return try await DemucsChunking.separate(
      audio, names: names, segment: segment, progress: progress
    ) { chunk in
      input.withUnsafeMutableBufferPointer(ofType: Float.self) { buffer, strides in
        for channel in 0..<2 {
          let samples = chunk[(channel * segment)..<((channel + 1) * segment)]
          _ = UnsafeMutableBufferPointer(rebasing: buffer[(channel * strides[1])...])
            .initialize(from: samples)
        }
      }
      let features = try MLDictionaryFeatureProvider(dictionary: ["audio": input])
      let result = try await model.prediction(from: features)
      guard let sources = result.featureValue(for: "sources")?.multiArrayValue else {
        throw SeparationError.unexpectedModel("no sources in the prediction")
      }
      let strides = sources.strides.map(\.intValue)
      return { stem, channel, count, weights, destination, start in
        try Self.accumulate(
          sources, strides: strides, stem: stem, channel: channel, count: count,
          weights: weights, into: destination, at: start)
      }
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
    // Float16 does not exist on Intel Macs, which a universal Release build also compiles.
    #if arch(arm64)
      case .float16:
        array.withUnsafeBufferPointer(ofType: Float16.self) { source in
          DemucsChunking.accumulate(
            source, strides: strides, stem: stem, channel: channel, count: count,
            weights: weights, into: destination, at: start)
        }
    #endif
    default:
      throw SeparationError.unexpectedModel("output type \(array.dataType.rawValue)")
    }
  }
}
