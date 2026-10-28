import Accelerate
import Foundation

/// The model's activations for a whole song, one row per frame of 88 keys, A0 first.
struct BasicPitchOutput: Sendable, Equatable {
  let frameCount: Int
  /// Row-major, frameCount × 88: how sure the model is that each key sounds.
  let frames: [Float]
  /// Row-major, frameCount × 88: how sure it is that each key starts.
  let onsets: [Float]
}

/// basic-pitch 0.4.0's note_creation.py without pitch bends: activations to notes. Every
/// comparison, rounding and order follows the Python, so the same activations give the same
/// notes (BasicPitchDecodingTests, on a fixture its own code made).
enum BasicPitchDecoding {
  static let sampleRate = 22_050
  static let hop = 256
  static let keys = 88
  /// MIDI number of the first key, A0.
  static let midiOffset = 21
  /// Frames one 2 s window yields: ANNOT_N_FRAMES, 86 × 2.
  static let framesPerWindow = 172
  /// Samples one window takes: AUDIO_N_SAMPLES, 2 s less one hop.
  static let windowSamples = 43_844
  /// Frames a note may sit under the frame threshold before it is over.
  static let energyTolerance = 11

  struct FrameNote: Equatable, Sendable {
    var start: Int
    var end: Int
    var pitch: Int
    var amplitude: Double
  }

  static func minimumNoteFrames(_ seconds: Double) -> Int {
    Int((seconds * (Double(sampleRate) / Double(hop))).rounded(.toNearestOrEven))
  }

  /// model_frames_to_time: librosa's frame time, less the drift each window adds, because a
  /// window yields 172 frames for 171.27 hops of audio.
  static func time(ofFrame frame: Int) -> Double {
    let original = Double(frame * hop) / Double(sampleRate)
    let windowOffset =
      (Double(hop) / Double(sampleRate))
      * (Double(framesPerWindow) - Double(windowSamples) / Double(hop)) + 0.0018
    return original - windowOffset * (Double(frame) / Double(framesPerWindow)).rounded(.down)
  }

  /// Zeroes the frames whose audio is quieter than `floor` dBFS: the RMS of 2048 samples
  /// (93 ms) centred on each frame's time. Not in basic-pitch: `BasicPitchOptions.levelFloor`.
  static func gated(_ output: BasicPitchOutput, samples: [Float], floor: Double)
    -> BasicPitchOutput
  {
    let threshold = Float(pow(10, floor / 20))
    let half = 1024
    var frames = output.frames
    var onsets = output.onsets
    for t in 0..<output.frameCount {
      let centre = Int((time(ofFrame: t) * Double(sampleRate)).rounded())
      let lower = max(0, centre - half)
      let upper = min(samples.count, centre + half)
      var rms: Float = 0
      if upper > lower {
        samples.withUnsafeBufferPointer {
          vDSP_rmsqv($0.baseAddress! + lower, 1, &rms, vDSP_Length(upper - lower))
        }
      }
      guard rms < threshold else { continue }
      for f in 0..<keys {
        frames[t * keys + f] = 0
        onsets[t * keys + f] = 0
      }
    }
    return BasicPitchOutput(frameCount: output.frameCount, frames: frames, onsets: onsets)
  }

  /// `samples`, the audio the activations came from, is read only for
  /// `BasicPitchOptions.restrikeRise`.
  /// Frames a key must sound above the frame threshold, just before an onset, for the onset to
  /// be on a held key. Not in basic-pitch: `BasicPitchOptions.restrikeRise`.
  static let heldFrames = 3
  /// Samples (93 ms) on each side of an onset that `rise` compares.
  static let riseWindow = 2048
  private static let riseHann = (0..<riseWindow).map {
    0.5 - 0.5 * cos(2 * Double.pi * Double($0) / Double(riseWindow - 1))
  }

  /// How much louder `pitch` sounds in the `riseWindow` samples from `centre` than in those
  /// before it, in dB: its fundamental and next two harmonics, through a Hann window, by
  /// Goertzel. Nil when either side runs past the audio. Not in basic-pitch.
  static func rise(at centre: Int, pitch: Int, samples: [Float]) -> Double? {
    let n = riseWindow
    guard centre >= n, centre + n <= samples.count else { return nil }
    let fundamental = 440 * pow(2, Double(pitch - 69) / 12)
    func energy(from start: Int) -> Double {
      var total = 0.0
      for harmonic in 1...3 {
        let frequency = fundamental * Double(harmonic)
        guard frequency < Double(sampleRate) / 2 else { break }
        let coefficient = 2 * cos(2 * Double.pi * frequency / Double(sampleRate))
        var s1 = 0.0
        var s2 = 0.0
        for i in 0..<n {
          let s = Double(samples[start + i]) * riseHann[i] + coefficient * s1 - s2
          s2 = s1
          s1 = s
        }
        total += s1 * s1 + s2 * s2 - coefficient * s1 * s2
      }
      return total
    }
    return 10 * log10((energy(from: centre) + 1e-12) / (energy(from: centre - n) + 1e-12))
  }

  static func notes(_ output: BasicPitchOutput, options: BasicPitchOptions, samples: [Float] = [])
    -> [TranscribedNote]
  {
    frameNotes(
      frames: output.frames, onsets: output.onsets, frameCount: output.frameCount,
      options: options, samples: samples
    )
    .map {
      TranscribedNote(
        start: time(ofFrame: $0.start), end: time(ofFrame: $0.end), pitch: UInt8($0.pitch),
        amplitude: Float($0.amplitude))
    }
    .sorted { ($0.start, $0.pitch, $0.end) < ($1.start, $1.pitch, $1.end) }
  }

  /// output_to_notes_polyphonic: notes from onset peaks, then the melodia pass for what
  /// sounds with no onset, in frames.
  static func frameNotes(
    frames: [Float], onsets: [Float], frameCount n: Int, options: BasicPitchOptions,
    samples: [Float] = []
  ) -> [FrameNote] {
    guard n > 0 else { return [] }
    let k = keys
    let threshold = options.frameThreshold
    let minimumLength = minimumNoteFrames(options.minimumNoteLength)
    var remaining = frames.map(Double.init)
    var notes: [FrameNote] = []

    func clear(_ t: Int, _ f: Int) {
      remaining[t * k + f] = 0
      if f < k - 1 { remaining[t * k + f + 1] = 0 }
      if f > 0 { remaining[t * k + f - 1] = 0 }
    }

    func mean(_ f: Int, _ start: Int, _ end: Int) -> Double {
      var sum = 0.0
      for t in start..<end { sum += Double(frames[t * k + f]) }
      return sum / Double(end - start)
    }

    // Onsets, latest first, as the Python walks them.
    var peaks = onsetPeaks(
      frames: frames, onsets: onsets, frameCount: n, threshold: options.onsetThreshold)
    if let restrikeRise = options.restrikeRise {
      peaks = peaks.filter { t, f in
        // A fresh key keeps its onset; so does one too near either end to measure.
        guard t >= heldFrames,
          (t - heldFrames..<t).allSatisfy({ Double(frames[$0 * k + f]) >= threshold }),
          let rise = rise(
            at: Int((time(ofFrame: t) * Double(sampleRate)).rounded()), pitch: f + midiOffset,
            samples: samples)
        else { return true }
        return rise >= restrikeRise
      }
    }
    for (start, f) in peaks.reversed() {
      if start >= n - 1 { continue }
      var i = start + 1
      var below = 0
      while i < n - 1 && below < energyTolerance {
        if remaining[i * k + f] < threshold { below += 1 } else { below = 0 }
        i += 1
      }
      i -= below
      if i - start <= minimumLength { continue }
      for t in start..<i { clear(t, f) }
      notes.append(
        FrameNote(start: start, end: i, pitch: f + midiOffset, amplitude: mean(f, start, i)))
    }

    // The melodia trick: the loudest energy left becomes a note, grown both ways. np.argmax
    // takes the first maximum in row-major order: the first frame holding the loudest value,
    // then its first key. Each frame's own maximum is kept, so a step searches n values
    // rather than n × 88, and only the frames a step touched are measured again.
    var rowMax = [Double](repeating: 0, count: n)
    func measure(_ t: Int) {
      var m = 0.0
      remaining.withUnsafeBufferPointer {
        vDSP_maxvD($0.baseAddress! + t * k, 1, &m, vDSP_Length(k))
      }
      rowMax[t] = m
    }
    for t in 0..<n { measure(t) }
    while true {
      var peak = 0.0
      var row: vDSP_Length = 0
      vDSP_maxviD(rowMax, 1, &peak, &row, vDSP_Length(n))
      guard peak > threshold else { break }
      let middle = Int(row)
      let f = (0..<k).first { remaining[middle * k + $0] == peak }!
      remaining[middle * k + f] = 0

      var i = middle + 1
      var below = 0
      while i < n - 1 && below < energyTolerance {
        if remaining[i * k + f] < threshold { below += 1 } else { below = 0 }
        clear(i, f)
        i += 1
      }
      let end = i - 1 - below
      let lastTouched = i - 1

      i = middle - 1
      below = 0
      while i > 0 && below < energyTolerance {
        if remaining[i * k + f] < threshold { below += 1 } else { below = 0 }
        clear(i, f)
        i -= 1
      }
      let start = i + 1 + below
      for t in max(0, i + 1)...max(middle, lastTouched) { measure(t) }

      if end - start <= minimumLength { continue }
      notes.append(
        FrameNote(start: start, end: end, pitch: f + midiOffset, amplitude: mean(f, start, end)))
    }
    return notes
  }

  /// get_infered_onsets, then scipy.signal.argrelmax over time, kept where at least
  /// `threshold`, as (frame, key) in NumPy's order: by frame, then key. With no rise anywhere
  /// Basic Pitch divides by zero and gets NaN, which no onset passes: no onsets here either.
  static func onsetPeaks(
    frames: [Float], onsets: [Float], frameCount n: Int, threshold: Double
  ) -> [(Int, Int)] {
    let k = keys
    guard n > 2 else { return [] }
    var rise = [Double](repeating: 0, count: n * k)
    var maxRise = 0.0
    for t in 2..<n {
      for f in 0..<k {
        let x = Double(frames[t * k + f])
        let d = min(x - Double(frames[(t - 1) * k + f]), x - Double(frames[(t - 2) * k + f]))
        if d > 0 {
          rise[t * k + f] = d
          maxRise = max(maxRise, d)
        }
      }
    }
    guard maxRise > 0 else { return [] }
    let maxOnset = Double(onsets.max() ?? 0)
    var combined = [Double](repeating: 0, count: n * k)
    for i in 0..<(n * k) {
      combined[i] = max(Double(onsets[i]), maxOnset * rise[i] / maxRise)
    }
    var peaks: [(Int, Int)] = []
    for t in 1..<(n - 1) {
      for f in 0..<k {
        let x = combined[t * k + f]
        if x > combined[(t - 1) * k + f] && x > combined[(t + 1) * k + f] && x >= threshold {
          peaks.append((t, f))
        }
      }
    }
    return peaks
  }
}
