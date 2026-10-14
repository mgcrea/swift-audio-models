import Foundation
@preconcurrency import MLX

/// The speaker encoder's input, computed as Python mlx-audio's `mel_spectrogram` does for
/// Qwen3-TTS (qwen3_tts.py), the one step 0 measured: reflect-pad 384 samples each side,
/// 1024-sample symmetric Hann frames every 256 samples, the magnitude spectrum, a 128-band
/// Slaney-scale, Slaney-normalised filterbank from 0 to 12 kHz, natural log.
///
/// mlx-audio-swift computed Whisper's instead (power, HTK scale, a centred pad of 512, log10,
/// clamped and rescaled): an input the encoder never saw, so a voice's x-vector came out
/// wrong.
enum SpeakerMel {
  static let fftSize = 1024
  static let hop = 256
  static let bands = 128
  static let sampleRate = 24_000.0
  static let maxFrequency = 12_000.0

  /// The fewest samples a mel can be taken of: the reflect pad needs one more than its width.
  static let minimumSamples = (fftSize - hop) / 2 + 2

  /// `samples` at 24 kHz to [1, frames, 128] float32.
  static func compute(_ samples: [Float]) -> MLXArray {
    precondition(samples.count >= minimumSamples, "too short for a mel frame")
    let pad = (fftSize - hop) / 2
    let n = samples.count
    let padded =
      Array(samples[1...pad].reversed()) + samples
      + Array(samples[(n - 1 - pad)..<(n - 1)].reversed())
    let frames = 1 + (padded.count - fftSize) / hop
    var windowed = [Float](repeating: 0, count: frames * fftSize)
    for frame in 0..<frames {
      for i in 0..<fftSize {
        windowed[frame * fftSize + i] = padded[frame * hop + i] * window[i]
      }
    }
    let spectrum = rfft(MLXArray(windowed, [frames, fftSize]), axis: -1)
    let magnitude = sqrt(abs(spectrum).square() + 1e-9)
    let filterbank = MLXArray(filterbankWeights, [bands, fftSize / 2 + 1])
    let mel = matmul(magnitude, filterbank.transposed())
    return log(clip(mel, min: 1e-5)).expandedDimensions(axis: 0)
  }

  /// Symmetric Hann: 0.5 (1 − cos(2πi / (N − 1))).
  static let window: [Float] = (0..<fftSize).map {
    Float(0.5 * (1 - cos(2 * Double.pi * Double($0) / Double(fftSize - 1))))
  }

  /// [128, 513], row-major: triangles between band edges evenly spaced on the Slaney mel
  /// scale, each scaled by 2 / its width in Hz (Slaney normalisation), as torchaudio and
  /// mlx-audio build them.
  static let filterbankWeights: [Float] = {
    let bins = fftSize / 2 + 1
    let low = hzToMel(0)
    let high = hzToMel(maxFrequency)
    let edges = (0..<(bands + 2)).map {
      melToHz(low + (high - low) * Double($0) / Double(bands + 1))
    }
    var weights = [Float](repeating: 0, count: bands * bins)
    for band in 0..<bands {
      let (left, centre, right) = (edges[band], edges[band + 1], edges[band + 2])
      let norm = 2 / (right - left)
      for bin in 0..<bins {
        let hz = Double(bin) * sampleRate / 2 / Double(bins - 1)
        let rising = (hz - left) / (centre - left)
        let falling = (right - hz) / (right - centre)
        weights[band * bins + bin] = Float(max(0, min(rising, falling)) * norm)
      }
    }
    return weights
  }()

  /// Slaney's mel scale: linear below 1 kHz, logarithmic above.
  static func hzToMel(_ hz: Double) -> Double {
    let linear = hz / (200.0 / 3)
    guard hz >= 1000 else { return linear }
    return 15 + log(hz / 1000) / (log(6.4) / 27)
  }

  static func melToHz(_ mel: Double) -> Double {
    guard mel >= 15 else { return mel * 200.0 / 3 }
    return 1000 * exp((log(6.4) / 27) * (mel - 15))
  }
}
