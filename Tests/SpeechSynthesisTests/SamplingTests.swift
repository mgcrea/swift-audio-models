import MLX
import Testing

@testable import SpeechSynthesis

/// Fix 6: the sampler against mlx-audio's own `_sample_token` (Fixtures/python/sampling.json),
/// and its top-k, which no seed can make agree with Python draw for draw.
@Suite("Sampling", .serialized)
struct SamplingTests {
  struct Expected: Decodable {
    struct Case: Decodable {
      let name: String
      let history: [Int]
      let token: Int
    }
    let vocabulary: Int
    let eos: Int
    let repetitionPenalty: Float
    let cases: [Case]
  }

  init() { MLXTestSupport.metalLibrary }

  private let greedy = SamplingParameters(
    temperature: 0, topK: 50, topP: 1, repetitionPenalty: 1.5, maxTokens: 1)

  /// Fix 6: sampling comes from the checkpoint, with Python's cloning penalty.
  @Test func cloningSamplesAsPythonDoes() throws {
    let generation = try Fixtures.json(
      Qwen3TTSGenerationConfig.self, Fixtures.checkpoint.appending(path: "generation_config.json"))
    let parameters = SamplingParameters(cloning: generation)
    #expect(parameters.temperature == 0.9)
    #expect(parameters.topK == 50)
    #expect(parameters.topP == 1)
    #expect(parameters.repetitionPenalty == 1.5)
    #expect(parameters.repetitionContext == 64)
    #expect(parameters.maxTokens == 8192)
  }

  @Test func greedyPicksArePythons() throws {
    let expected = try Fixtures.json(
      Expected.self, Fixtures.python.appending(path: "sampling.json"))
    let logits = try Fixtures.floats(Fixtures.python.appending(path: "sampling-logits.f32"))
    let v = expected.vocabulary
    let suppressed = (v - 1024..<v).filter { $0 != expected.eos }
    #expect(expected.cases.count == 6)
    for (index, item) in expected.cases.enumerated() {
      let row = MLXArray(Array(logits[(index * v)..<((index + 1) * v)]), [1, 1, v])
        .asType(.bfloat16)
      let token = TokenSampler.sample(
        row, parameters: greedy, history: item.history, suppressed: suppressed,
        random: MLXRandom.RandomState(seed: 0))
      #expect(Int(token.item(Int32.self)) == item.token, "\(item.name)")
    }
  }

  /// Logits falling gently from token 0: past the 50th, tokens are still likely enough to be
  /// drawn, so only top-k keeps them out. The port's top-k of 0 drew them.
  @Test func onlyTheFiftyLikeliestAreDrawn() {
    let logits = MLXArray((0..<2048).map { -Float($0) * 0.01 }, [1, 1, 2048])
    let parameters = SamplingParameters(
      temperature: 0.9, topK: 50, topP: 1, repetitionPenalty: 1.5, maxTokens: 1)
    let random = MLXRandom.RandomState(seed: 7)
    let draws = (0..<300).map { _ in
      Int(TokenSampler.sample(logits, parameters: parameters, random: random).item(Int32.self))
    }
    #expect(draws.allSatisfy { $0 < 50 }, "\(draws.filter { $0 >= 50 })")
    #expect(Set(draws).count > 20)
  }

  /// Python filters end-of-speech like any token; the port kept its logit past top-k.
  @Test func endOfSpeechOutsideTheTopKIsNotDrawn() {
    var values = (0..<3072).map { -Float($0) * 0.01 }
    values.swapAt(0, 2150)
    values.swapAt(2150, 60)  // end of speech is now the 61st likeliest
    let logits = MLXArray(values, [1, 1, 3072])
    let parameters = SamplingParameters(
      temperature: 0.9, topK: 50, topP: 1, repetitionPenalty: 1.5, maxTokens: 1)
    let random = MLXRandom.RandomState(seed: 1)
    for _ in 0..<200 {
      let token = TokenSampler.sample(logits, parameters: parameters, random: random)
      #expect(token.item(Int32.self) != 2150)
    }
  }

  @Test func aSeedRepeatsTheDrawsAndAnotherChangesThem() {
    let logits = MLXArray((0..<2048).map { -Float($0) * 0.01 }, [1, 1, 2048])
    let parameters = SamplingParameters(
      temperature: 0.9, topK: 50, topP: 1, repetitionPenalty: 1.5, maxTokens: 1)
    func draws(_ seed: UInt64) -> [Int32] {
      let random = MLXRandom.RandomState(seed: seed)
      return (0..<40).map { _ in
        TokenSampler.sample(logits, parameters: parameters, random: random).item(Int32.self)
      }
    }
    #expect(draws(42) == draws(42))
    #expect(draws(42) != draws(43))
  }
}
