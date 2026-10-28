import AudioModels
import CoreML
import Foundation

/// Basic Pitch through Core ML, over a whole song: run_inference's windows, then
/// note_creation's decoding.
public final class BasicPitchTranscriber: NoteTranscriber, @unchecked Sendable {
  // @unchecked: the model is only read, and Core ML predictions are safe from any thread.
  private let model: MLModel
  private let options: BasicPitchOptions

  /// Compiles the packaged model (a few hundred milliseconds) and loads it. The Neural Engine
  /// by default: it agrees with the CPU on the notes (BasicPitchTranscriberTests).
  @concurrent
  public init(
    options: BasicPitchOptions = .default, computeUnits: MLComputeUnits = .cpuAndNeuralEngine
  ) async throws {
    let compiled = try await MLModel.compileModel(at: BasicPitch.modelURL)
    let configuration = MLModelConfiguration()
    configuration.computeUnits = computeUnits
    model = try await MLModel.load(contentsOf: compiled, configuration: configuration)
    self.options = options
    try? FileManager.default.removeItem(at: compiled)
  }

  @concurrent
  public func transcribe(
    _ audio: StereoAudio, progress: @escaping @Sendable (Int, Int) -> Void
  ) async throws -> [TranscribedNote] {
    try await transcribe(mono22k: BasicPitchInput.mono22k(audio), progress: progress)
  }

  /// Samples already at 22.05 kHz mono, as Basic Pitch's Python reads them.
  @concurrent
  public func transcribe(
    mono22k samples: [Float], progress: @escaping @Sendable (Int, Int) -> Void
  ) async throws -> [TranscribedNote] {
    guard !samples.isEmpty else { return [] }
    var output = try activations(mono22k: samples, progress: progress)
    if let floor = options.levelFloor {
      output = BasicPitchDecoding.gated(output, samples: samples, floor: floor)
    }
    return BasicPitchDecoding.notes(output, options: options, samples: samples)
  }

  /// run_inference: windows of 43,844 samples overlapping by 30 frames, after half an overlap
  /// of silence; from each window's 172 frames, the middle 142; trimmed to the audio.
  func activations(
    mono22k samples: [Float], progress: @escaping @Sendable (Int, Int) -> Void
  ) throws -> BasicPitchOutput {
    let keys = BasicPitchDecoding.keys
    let size = BasicPitchDecoding.windowSamples
    let overlapFrames = 30
    let overlap = overlapFrames * BasicPitchDecoding.hop
    let step = size - overlap
    let padded = [Float](repeating: 0, count: overlap / 2) + samples
    let starts = Array(stride(from: 0, to: padded.count, by: step))
    var frames: [Float] = []
    var onsets: [Float] = []
    for (done, start) in starts.enumerated() {
      let input = try MLMultiArray(shape: [1, NSNumber(value: size), 1], dataType: .float32)
      let count = min(size, padded.count - start)
      input.withUnsafeMutableBufferPointer(ofType: Float.self) { buffer, strides in
        let stride = strides[1]
        for i in 0..<size { buffer[i * stride] = i < count ? padded[start + i] : 0 }
      }
      let result = try model.prediction(
        from: MLDictionaryFeatureProvider(dictionary: ["input_2": MLFeatureValue(multiArray: input)]
        ))
      guard let note = result.featureValue(for: "Identity_1")?.multiArrayValue,
        let onset = result.featureValue(for: "Identity_2")?.multiArrayValue
      else { throw TranscriptionError.unexpectedModel("no frame or onset output") }
      let half = overlapFrames / 2
      try Self.append(note, rows: half..<(BasicPitchDecoding.framesPerWindow - half), to: &frames)
      try Self.append(onset, rows: half..<(BasicPitchDecoding.framesPerWindow - half), to: &onsets)
      progress(done + 1, starts.count)
    }
    // As Basic Pitch counts them: with 86 frames a second, not 86.13.
    let frameCount = Int(
      (Double(samples.count) * (86.0 / Double(BasicPitchDecoding.sampleRate))).rounded(.down))
    let kept = min(frameCount, frames.count / keys)
    return BasicPitchOutput(
      frameCount: kept, frames: Array(frames.prefix(kept * keys)),
      onsets: Array(onsets.prefix(kept * keys)))
  }

  /// Rows of a `[1, 172, 88]` output, whatever its strides and float width.
  private static func append(_ array: MLMultiArray, rows: Range<Int>, to out: inout [Float]) throws
  {
    guard array.shape.count == 3, array.shape[1].intValue == BasicPitchDecoding.framesPerWindow,
      array.shape[2].intValue == BasicPitchDecoding.keys
    else { throw TranscriptionError.unexpectedModel("an output of shape \(array.shape)") }
    let rowStride = array.strides[1].intValue
    let keyStride = array.strides[2].intValue
    switch array.dataType {
    case .float32:
      array.withUnsafeBufferPointer(ofType: Float.self) { buffer in
        for t in rows {
          for k in 0..<BasicPitchDecoding.keys { out.append(buffer[t * rowStride + k * keyStride]) }
        }
      }
    #if arch(arm64)
      // Float16 does not exist on Intel Macs, and the Neural Engine is not there either.
      case .float16:
        array.withUnsafeBufferPointer(ofType: Float16.self) { buffer in
          for t in rows {
            for k in 0..<BasicPitchDecoding.keys {
              out.append(Float(buffer[t * rowStride + k * keyStride]))
            }
          }
        }
    #endif
    default:
      throw TranscriptionError.unexpectedModel("outputs of type \(array.dataType.rawValue)")
    }
  }
}
