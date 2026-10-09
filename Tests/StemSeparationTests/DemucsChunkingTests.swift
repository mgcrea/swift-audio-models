import Foundation
import Testing

import AudioModels
@testable import StemSeparation

@Suite("Demucs chunking")
struct DemucsChunkingTests {
  @Test func chunksCoverTheSongWithAQuarterOverlap() {
    #expect(DemucsChunking.offsets(total: 1000, segment: 400) == [0, 300, 600, 900])
  }

  /// Review Focus 4: a song shorter than one chunk is one padded chunk.
  @Test func aShortSongIsOneChunk() {
    #expect(DemucsChunking.offsets(total: 10, segment: 400) == [0])
    #expect(DemucsChunking.offsets(total: 0, segment: 400) == [])
  }

  private func window(_ offset: Int, _ count: Int, _ start: Int) -> DemucsChunking.Window {
    DemucsChunking.Window(offset: offset, count: count, start: start)
  }

  /// The windows demucs 4.1's own `TensorChunk(mix, offset, segment).padded(segment)` and
  /// `center_trim` give for the same songs, printed by running them on `arange(1, total + 1)`:
  /// a full chunk is its own window, and a chunk running past the end is centred, starting
  /// half its shortfall early (rounded down) on real audio.
  @Test func aChunkPastTheEndIsCentredAsDemucsCentresIt() {
    #expect(
      DemucsChunking.windows(total: 1000, segment: 400) == [
        window(0, 400, 0), window(300, 400, 300), window(600, 400, 600), window(900, 100, 750),
      ])
    // Two chunks run past the end: both are centred, each on its own shortfall.
    #expect(
      DemucsChunking.windows(total: 950, segment: 400) == [
        window(0, 400, 0), window(300, 400, 300), window(600, 350, 575), window(900, 50, 725),
      ])
    // An odd shortfall (299) starts the window 149 early, not 150.
    #expect(DemucsChunking.windows(total: 1001, segment: 400).last == window(900, 101, 751))
    #expect(DemucsChunking.windows(total: 1000, segment: 300).last == window(900, 100, 800))
  }

  /// A song shorter than a segment sits in the middle of its window, zeros on both sides.
  @Test func aSongShorterThanASegmentIsCentredInItsWindow() {
    let only = window(0, 10, -195)
    #expect(DemucsChunking.windows(total: 10, segment: 400) == [only])
    #expect(only.lead == 195)
  }

  /// What the model is handed for the last chunk: the song's preceding samples, its own, then
  /// zeros past the end, never the chunk at the window's start with zeros filling the rest.
  @Test func theLastWindowHoldsRealAudioBeforeTheChunk() async throws {
    let total = 1_000
    let segment = 300
    let left = (0..<total).map { Float($0) }
    let inputs = ChunkInputs()
    _ = try await DemucsChunking.separate(
      StereoAudio(left: left, right: left), names: ["a"], segment: segment,
      progress: { _, _ in },
      predict: { chunk in
        inputs.append(chunk)
        return { _, _, _, _, _, _, _ in }
      })
    let (mean, std) = DemucsChunking.normalisation(left: left, right: left)
    let last = try #require(inputs.all.last)
    // Window (900, 100, 800): song samples 800 ..< 1000, then 100 zeros, in each channel.
    for channel in 0..<2 {
      let samples = Array(last[(channel * segment)..<(channel * segment + segment)])
      let expected = (800..<1000).map { (Float($0) - mean) / std }
      #expect(zip(samples[..<200], expected).allSatisfy { abs($0 - $1) < 1e-5 })
      #expect(samples[200...].allSatisfy { $0 == 0 })
    }
  }

  /// The whole-song driver, with a "model" that returns its input as every stem: normalising,
  /// chunking, weighting and de-normalising must give the song back, stem for stem, with the
  /// zeros either side of a centred chunk dropped.
  @Test func anIdentityModelGivesTheSongBack() async throws {
    let total = 1_000
    let segment = 300
    let left = (0..<total).map { Float(sin(Double($0) / 7)) * 0.5 + 0.1 }
    let right = (0..<total).map { Float(cos(Double($0) / 11)) * 0.3 }
    let chunks = ChunkCount()
    let stems = try await DemucsChunking.separate(
      StereoAudio(left: left, right: right), names: ["a", "b"], segment: segment,
      progress: { done, of in chunks.record(done, of) },
      predict: { chunk in
        #expect(chunk.count == 2 * segment)
        return { _, channel, from, count, weights, destination, start in
          for i in 0..<count {
            destination[start + i] += chunk[channel * segment + from + i] * weights[i]
          }
        }
      })
    #expect(stems.names == ["a", "b"])
    for stem in stems.audio {
      #expect(zip(stem.left, left).allSatisfy { abs($0 - $1) < 1e-5 })
      #expect(zip(stem.right, right).allSatisfy { abs($0 - $1) < 1e-5 })
    }
    #expect(chunks.last == [5, 5])  // offsets 0, 225, 450, 675, 900
  }

  /// The same with a song shorter than one segment, whose window has zeros on both sides.
  @Test func anIdentityModelGivesAShortSongBack() async throws {
    let segment = 300
    let left = (0..<101).map { Float(sin(Double($0) / 5)) }
    let stems = try await DemucsChunking.separate(
      StereoAudio(left: left, right: left), names: ["a"], segment: segment,
      progress: { _, _ in },
      predict: { chunk in
        return { _, channel, from, count, weights, destination, start in
          for i in 0..<count {
            destination[start + i] += chunk[channel * segment + from + i] * weights[i]
          }
        }
      })
    #expect(zip(stems.audio[0].left, left).allSatisfy { abs($0 - $1) < 1e-5 })
  }

  @Test func anEmptySongGivesEmptyStemsWithoutRunningTheModel() async throws {
    let stems = try await DemucsChunking.separate(
      StereoAudio(left: [], right: []), names: ["a"], segment: 300, progress: { _, _ in },
      predict: { _ in
        Issue.record("the model ran on an empty song")
        return { _, _, _, _, _, _, _ in }
      })
    #expect(stems.audio.map(\.count) == [0])
  }

  @Test func weightsAreATrianglePeakingAtOne() {
    let w = DemucsChunking.weights(segment: 6)
    let expected: [Float] = [1 / 3, 2 / 3, 1, 1, 2 / 3, 1 / 3]
    #expect(w == expected)
  }

  /// Blending a constant with these weights must give the constant back everywhere, which is
  /// also the proof that no sample ends with zero total weight.
  @Test func overlapAddOfAConstantIsTheConstant() {
    let total = 1_234
    let segment = 400
    let w = DemucsChunking.weights(segment: segment)
    var sum = [Float](repeating: 0, count: total)
    var acc = [Float](repeating: 0, count: total)
    for offset in DemucsChunking.offsets(total: total, segment: segment) {
      for i in 0..<min(segment, total - offset) {
        acc[offset + i] += 0.5 * w[i]
        sum[offset + i] += w[i]
      }
    }
    #expect(sum.allSatisfy { $0 > 0 })
    #expect(zip(acc, sum).allSatisfy { abs($0 / $1 - 0.5) < 1e-6 })
  }

  @Test func normalisationUsesTheMonoMix() {
    let n = DemucsChunking.normalisation(left: [1, 3, 1, 3], right: [3, 1, 3, 1])
    #expect(n.mean == 2)
    #expect(n.std == 1e-8)  // the mono mix is constant: clamped, never zero
  }

  /// Review Focus 4: silence must not divide by zero.
  @Test func silenceNormalisesWithoutNaN() {
    let n = DemucsChunking.normalisation(left: [0, 0, 0], right: [0, 0, 0])
    #expect(n.mean == 0)
    #expect(n.std > 0)
  }

  /// The model's output goes through vDSP; it must add exactly what the scalar sum adds, over a
  /// layout whose samples are not contiguous and into a destination that already holds data.
  @Test func accumulatesFloat32LikeTheScalarSum() {
    // shape (1, 2 stems, 2 channels, 7 samples), samples interleaved two apart
    let strides = [28, 14, 1, 2]
    let raw = (0..<28).map { Float($0) * 0.25 - 3 }
    let weights: [Float] = [0.5, 1, 0.25, 2, 1, 0.75, 1.5]
    var out = [Float](repeating: 1, count: 12)
    raw.withUnsafeBufferPointer { source in
      out.withUnsafeMutableBufferPointer { destination in
        DemucsChunking.accumulate(
          source, strides: strides, stem: 1, channel: 1, count: 7, weights: weights,
          into: destination, at: 3)
      }
    }
    var expected = [Float](repeating: 1, count: 12)
    for i in 0..<7 { expected[3 + i] += raw[14 + 1 + i * 2] * weights[i] }
    #expect(out == expected)
  }

  /// A centred chunk's samples come back from the middle of the output, not its start.
  @Test func accumulatesFromAnOffsetIntoTheOutput() {
    let strides = [8, 8, 4, 1]  // (1, 1 stem, 2 channels, 4 samples)
    let raw = (0..<8).map(Float.init)
    var out = [Float](repeating: 0, count: 3)
    raw.withUnsafeBufferPointer { source in
      out.withUnsafeMutableBufferPointer { destination in
        DemucsChunking.accumulate(
          source, strides: strides, stem: 0, channel: 1, from: 1, count: 2, weights: [1, 2],
          into: destination, at: 1)
      }
    }
    #expect(out == [0, 5, 12])
  }

  /// One window of model input: normalised samples, then zeros for the part past the song.
  @Test func fillsAWindowNormalisedAndZeroPadded() {
    let samples: [Float] = [1, 2, 3, 4, 5]
    var chunk = [Float](repeating: 9, count: 10)
    chunk.withUnsafeMutableBufferPointer { destination in
      DemucsChunking.fill(
        destination, at: 2, segment: 6, from: samples, start: 3, mean: 2, std: 4)
    }
    // (4 - 2) / 4, (5 - 2) / 4, then four zeros; the two samples either side untouched.
    #expect(chunk == [9, 9, 0.5, 0.75, 0, 0, 0, 0, 9, 9])
  }

  /// A window that starts before the song has zeros first, then the song, then zeros.
  @Test func fillsAWindowThatStartsBeforeTheSong() {
    let samples: [Float] = [2, 6]
    var chunk = [Float](repeating: 9, count: 7)
    chunk.withUnsafeMutableBufferPointer { destination in
      DemucsChunking.fill(
        destination, at: 1, segment: 5, from: samples, start: -2, mean: 2, std: 4)
    }
    #expect(chunk == [9, 0, 0, 0, 1, 0, 9])
  }

  @Test func addsTheWeightsOfAChunk() {
    var sum: [Float] = [1, 1, 1, 1, 1]
    DemucsChunking.addWeights([0.5, 0.25, 2], count: 2, into: &sum, at: 2)
    #expect(sum == [1, 1, 1.5, 1.25, 1])
  }
}

/// Every window the model was handed, from any thread.
private final class ChunkInputs: @unchecked Sendable {
  private let lock = NSLock()
  private var items: [[Float]] = []
  func append(_ chunk: [Float]) { lock.withLock { items.append(chunk) } }
  var all: [[Float]] { lock.withLock { items } }
}

/// The last progress report, from any thread.
private final class ChunkCount: @unchecked Sendable {
  private let lock = NSLock()
  private var value: [Int] = []
  func record(_ done: Int, _ total: Int) { lock.withLock { value = [done, total] } }
  var last: [Int] { lock.withLock { value } }
}
