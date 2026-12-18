import Foundation
import Speech

/// This app's speech-locale reservations (`AssetInventory`), changed one request at a time
/// for the whole process: file transcription and dictation both make room before their
/// modules ask for assets, and two of them at once, for different new languages at the limit,
/// would otherwise both read the same reservations and both release the same oldest one.
///
/// Each request reads the reservations, releases what `localesToRelease` names and reserves
/// its locale, behind the one before it. A reservation refused for the limit anyway (another
/// part of the app reserved one in between, outside this gate) is tried once more after
/// reading the reservations again. Any other refusal is left to the module's own asset
/// request, which reports it in its own words.
final class LocaleReservations: Sendable {
  /// `AssetInventory`, or a test's stand-in for it.
  struct Inventory: Sendable {
    var reserved: @Sendable () async -> [Locale]
    var maximum: @Sendable () -> Int
    var release: @Sendable (Locale) async -> Void
    var reserve: @Sendable (Locale) async throws -> Void

    static let system = Inventory(
      reserved: { await AssetInventory.reservedLocales },
      maximum: { AssetInventory.maximumReservedLocales },
      release: { _ = await AssetInventory.release(reservedLocale: $0) },
      reserve: { _ = try await AssetInventory.reserve(locale: $0) })
  }

  static let shared = LocaleReservations(inventory: .system)

  private let inventory: Inventory
  private let gate = SerialGate()

  init(inventory: Inventory) {
    self.inventory = inventory
  }

  /// Room made for `locale` and `locale` reserved, after every request made before this one.
  func makeRoom(for locale: Locale) async {
    await gate.run { [inventory] in
      for attempt in 1...2 {
        for held in AppleSpeechEngine.localesToRelease(
          reserved: await inventory.reserved(), for: locale, maximum: inventory.maximum())
        {
          await inventory.release(held)
        }
        do {
          try await inventory.reserve(locale)
          return
        } catch {
          guard attempt == 1, Self.isReservationLimit(error) else { return }
        }
      }
    }
  }

  /// Speech's "Too many allocated locales".
  static func isReservationLimit(_ error: any Error) -> Bool {
    let error = error as NSError
    return error.domain == SFSpeechError.errorDomain
      && error.code == SFSpeechError.Code.tooManyAssetLocalesAllocated.rawValue
  }
}

/// Runs async work one piece at a time, in the order it was asked, each piece waiting for the
/// one before it to end. An actor alone does not: its methods interleave at every `await`.
actor SerialGate {
  private var tail: Task<Void, Never>?

  func run(_ body: @escaping @Sendable () async -> Void) async {
    let previous = tail
    let current = Task.detached {
      await previous?.value
      await body()
    }
    tail = current
    await current.value
  }
}
