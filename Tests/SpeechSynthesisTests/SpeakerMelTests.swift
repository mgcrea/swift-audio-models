import MLX
import Testing

@testable import SpeechSynthesis

/// Fix 1: the speaker encoder's mel is Python mlx-audio's (magnitude, Slaney, pad 384,
/// natural log), checked on its own output for a synthetic second (Fixtures/python/mel.f32).
@Suite("Speaker mel", .serialized)
struct SpeakerMelTests {
  init() { MLXTestSupport.metalLibrary }

  @Test func matchesPythonsMel() throws {
    let input = try Fixtures.floats(Fixtures.python.appending(path: "mel-input.f32"))
    let expected = try Fixtures.floats(Fixtures.python.appending(path: "mel.f32"))
    let mel = SpeakerMel.compute(input)
    // (24000 + 2 × 384 − 1024) / 256 + 1 frames of 128 bands.
    #expect(mel.shape == [1, 93, 128])
    #expect(expected.count == 93 * 128)
    let worst = zip(mel.asArray(Float.self), expected).map { abs($0 - $1) }.max() ?? 1
    // Log magnitudes of order −10 to 5: 1e-3 is float32 noise between two FFTs, while the
    // port's Whisper-style mel differs by whole units.
    #expect(worst < 1e-3, "largest difference \(worst)")
  }

  @Test func theFilterbankIsSlaneyNormalised() {
    let weights = SpeakerMel.filterbankWeights
    #expect(weights.count == 128 * 513)
    // Slaney normalisation makes each triangle's area about 1 (in Hz × weight): a band's
    // weights times the bin width add up to about 1.
    let binHz = 12_000.0 / 512
    for band in [0, 64, 127] {
      let area = weights[(band * 513)..<((band + 1) * 513)].reduce(0) { $0 + Double($1) } * binHz
      #expect(abs(area - 1) < 0.15, "band \(band): \(area)")
    }
  }
}
