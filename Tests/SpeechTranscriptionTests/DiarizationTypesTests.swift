import Foundation
import Testing

@testable import SpeechTranscription

/// These encodings are what Cadence has stored since 1.0, so they must not move.
@Suite("Diarization types")
struct DiarizationTypesTests {
  @Test func speakerCountsEncodeAsCadenceStoresThem() throws {
    let json = { (hint: SpeakerCountHint) throws in
      String(decoding: try JSONEncoder.sorted.encode(hint), as: UTF8.self)
    }
    #expect(try json(.automatic) == #"{"automatic":{}}"#)
    #expect(try json(.exactly(3)) == #"{"exactly":{"_0":3}}"#)
    #expect(try json(.between(min: 2, max: 4)) == #"{"between":{"max":4,"min":2}}"#)
  }

  @Test func aTurnEncodesItsFourFields() throws {
    let turn = DiarizedTurn(speakerKey: "S1", start: 1, end: 2.5, quality: 0.5)
    let json = String(decoding: try JSONEncoder.sorted.encode(turn), as: UTF8.self)
    #expect(json == #"{"end":2.5,"quality":0.5,"speakerKey":"S1","start":1}"#)
    #expect(try JSONDecoder().decode(DiarizedTurn.self, from: Data(json.utf8)) == turn)
    #expect(turn.duration == 1.5)
  }

  @Test func aWordEncodesItsFourFields() throws {
    let word = TimedWord(text: "fois", start: 1, end: 1.5, confidence: 0.25)
    let json = String(decoding: try JSONEncoder.sorted.encode(word), as: UTF8.self)
    #expect(json == #"{"confidence":0.25,"end":1.5,"start":1,"text":"fois"}"#)
  }

  @Test func aRequestDefaultsToAutomaticAndSilent() {
    let request = DiarizationRequest(audio: .samples([], sampleRate: 16_000))
    #expect(request.speakerCount == .automatic)
    request.progress(0.5)
  }

  @Test func theModelLanguageSetsAreCadences() {
    #expect(LanguageCode.parakeetV3.count == 25 && LanguageCode.parakeetV3.contains("fr"))
    #expect(LanguageCode.whisperLargeV3.count == 100 && LanguageCode.whisperLargeV3.contains("yue"))
  }
}

extension JSONEncoder {
  static var sorted: JSONEncoder {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys]
    return encoder
  }
}
