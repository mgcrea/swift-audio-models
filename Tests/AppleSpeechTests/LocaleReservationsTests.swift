import Foundation
import Speech
import Testing

@testable import AppleSpeech

/// `LocaleReservations` against a stand-in inventory that holds two locales, refuses a third
/// as Speech does, and takes its time over each call so concurrent requests interleave.
@Suite("Locale reservations")
struct LocaleReservationsTests {
  actor Inventory {
    let maximum: Int
    private(set) var reserved: [String]
    private(set) var released: [String] = []
    private(set) var refused: [String] = []
    /// Reservations refused for the limit whatever is held, before the real check.
    var refuseNext = 0

    init(reserved: [String], maximum: Int) {
      self.reserved = reserved
      self.maximum = maximum
    }

    func read() async -> [Locale] {
      try? await Task.sleep(for: .milliseconds(10))
      return reserved.map { Locale(identifier: $0) }
    }

    func release(_ locale: Locale) async {
      try? await Task.sleep(for: .milliseconds(10))
      released.append(locale.identifier(.bcp47))
      reserved.removeAll { $0 == locale.identifier(.bcp47) }
    }

    func reserve(_ locale: Locale) async throws {
      try? await Task.sleep(for: .milliseconds(10))
      let id = locale.identifier(.bcp47)
      if refuseNext > 0 || (reserved.count >= maximum && !reserved.contains(id)) {
        refuseNext = max(0, refuseNext - 1)
        refused.append(id)
        throw NSError(
          domain: SFSpeechError.errorDomain,
          code: SFSpeechError.Code.tooManyAssetLocalesAllocated.rawValue)
      }
      if !reserved.contains(id) { reserved.append(id) }
    }

    func setRefuseNext(_ count: Int) { refuseNext = count }
  }

  private func reservations(_ inventory: Inventory) -> LocaleReservations {
    LocaleReservations(
      inventory: .init(
        reserved: { await inventory.read() }, maximum: { inventory.maximum },
        release: { await inventory.release($0) }, reserve: { try await inventory.reserve($0) }))
  }

  /// Two new languages asked for at once at the limit: each releases a different oldest
  /// locale and both are reserved.
  @Test func concurrentRequestsAtTheLimitReleaseDifferentLocales() async {
    let inventory = Inventory(reserved: ["en-US", "de-DE"], maximum: 2)
    let gate = reservations(inventory)
    async let french: Void = gate.makeRoom(for: Locale(identifier: "fr_FR"))
    async let spanish: Void = gate.makeRoom(for: Locale(identifier: "es_ES"))
    _ = await (french, spanish)
    #expect(await inventory.released.sorted() == ["de-DE", "en-US"])
    #expect(await inventory.refused.isEmpty)
    #expect(await Set(inventory.reserved) == ["fr-FR", "es-ES"])
  }

  /// A reservation refused for the limit after room was made is tried once more, the
  /// reservations read again.
  @Test func aReservationRefusedForTheLimitIsTriedOnceMore() async {
    let inventory = Inventory(reserved: ["en-US"], maximum: 2)
    await inventory.setRefuseNext(1)
    await reservations(inventory).makeRoom(for: Locale(identifier: "fr_FR"))
    #expect(await inventory.refused == ["fr-FR"])
    #expect(await inventory.reserved == ["en-US", "fr-FR"])
  }

  /// Only once: a second refusal is left to the module's asset request to report.
  @Test func aSecondRefusalIsLeftToTheAssetRequest() async {
    let inventory = Inventory(reserved: ["en-US"], maximum: 2)
    await inventory.setRefuseNext(5)
    await reservations(inventory).makeRoom(for: Locale(identifier: "fr_FR"))
    #expect(await inventory.refused.count == 2)
    #expect(await inventory.reserved == ["en-US"])
  }

  @Test func onlySpeechsLimitErrorIsTheLimit() {
    #expect(
      LocaleReservations.isReservationLimit(
        NSError(
          domain: SFSpeechError.errorDomain,
          code: SFSpeechError.Code.tooManyAssetLocalesAllocated.rawValue)))
    #expect(!LocaleReservations.isReservationLimit(CancellationError()))
  }

  /// The gate runs each piece after the one before it has ended, in the order asked.
  @Test func theGateRunsOneAtATimeInOrder() async {
    let gate = SerialGate()
    let log = Log()
    await withTaskGroup(of: Void.self) { group in
      for index in 0..<5 {
        group.addTask {
          await gate.run {
            await log.append("start \(index)")
            try? await Task.sleep(for: .milliseconds(5))
            await log.append("end \(index)")
          }
        }
        // Each asked before the next, so the order asked is known.
        try? await Task.sleep(for: .milliseconds(1))
      }
    }
    let entries = await log.entries
    for pair in stride(from: 0, to: entries.count, by: 2) {
      #expect(entries[pair].dropFirst(6) == entries[pair + 1].dropFirst(4))
    }
  }

  actor Log {
    private(set) var entries: [String] = []
    func append(_ entry: String) { entries.append(entry) }
  }
}
