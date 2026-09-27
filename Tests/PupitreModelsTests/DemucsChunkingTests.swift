import Foundation
import Testing

@testable import PupitreModels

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

  /// The whole-song driver, with a "model" that returns its input as every stem: normalising,
  /// chunking, weighting and de-normalising must give the song back, stem for stem, with the
  /// last chunk's zero padding dropped.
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
        return { _, channel, count, weights, destination, start in
          for i in 0..<count {
            destination[start + i] += chunk[channel * segment + i] * weights[i]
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

  @Test func anEmptySongGivesEmptyStemsWithoutRunningTheModel() async throws {
    let stems = try await DemucsChunking.separate(
      StereoAudio(left: [], right: []), names: ["a"], segment: 300, progress: { _, _ in },
      predict: { _ in
        Issue.record("the model ran on an empty song")
        return { _, _, _, _, _, _ in }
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

  /// The FP16 package returns Float16 with padded rows; this is that layout, by hand.
  @Test func readsAPaddedFloat16Array() {
    // shape (1, 2 stems, 2 channels, 5 samples), rows padded to 6
    let strides = [24, 12, 6, 1]
    var raw = [Float16](repeating: -99, count: 24)
    for stem in 0..<2 {
      for channel in 0..<2 {
        for i in 0..<5 {
          raw[stem * 12 + channel * 6 + i] = Float16(stem * 100 + channel * 10 + i)
        }
      }
    }
    var out = [Float](repeating: 0, count: 10)  // one stem: [channel 0 | channel 1]
    raw.withUnsafeBufferPointer { source in
      out.withUnsafeMutableBufferPointer { destination in
        for channel in 0..<2 {
          DemucsChunking.accumulate(
            source, strides: strides, stem: 1, channel: channel, count: 5,
            weights: [1, 1, 1, 1, 1], into: destination, at: channel * 5)
        }
      }
    }
    #expect(out == [100, 101, 102, 103, 104, 110, 111, 112, 113, 114])
  }

  /// The Float32 path goes through vDSP; it must add exactly what the scalar sum adds, over a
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

  /// One chunk of model input: normalised samples, then zeros for the part past the song.
  @Test func fillsAChunkNormalisedAndZeroPadded() {
    let samples: [Float] = [1, 2, 3, 4, 5]
    var chunk = [Float](repeating: 9, count: 10)
    chunk.withUnsafeMutableBufferPointer { destination in
      DemucsChunking.fill(
        destination, at: 2, segment: 6, from: samples, offset: 3, mean: 2, std: 4)
    }
    // (4 - 2) / 4, (5 - 2) / 4, then four zeros; the two samples either side untouched.
    #expect(chunk == [9, 9, 0.5, 0.75, 0, 0, 0, 0, 9, 9])
  }

  @Test func addsTheWeightsOfAChunk() {
    var sum: [Float] = [1, 1, 1, 1, 1]
    DemucsChunking.addWeights([0.5, 0.25, 2], count: 2, into: &sum, at: 2)
    #expect(sum == [1, 1, 1.5, 1.25, 1])
  }
}

/// The last progress report, from any thread.
private final class ChunkCount: @unchecked Sendable {
  private let lock = NSLock()
  private var value: [Int] = []
  func record(_ done: Int, _ total: Int) { lock.withLock { value = [done, total] } }
  var last: [Int] { lock.withLock { value } }
}
