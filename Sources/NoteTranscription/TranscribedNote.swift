/// A note heard in audio: when it starts and ends, in seconds from the start of the audio,
/// which key, and how strongly the model heard it.
public struct TranscribedNote: Sendable, Equatable {
  public let start: Double
  public let end: Double
  /// The MIDI note number, 21 (A0) to 108 (C8).
  public let pitch: UInt8
  /// 0 to 1: the mean of the model's activation over the note.
  public let amplitude: Float

  public init(start: Double, end: Double, pitch: UInt8, amplitude: Float) {
    self.start = start
    self.end = end
    self.pitch = pitch
    self.amplitude = amplitude
  }

  public var duration: Double { end - start }

  /// As Basic Pitch writes it into MIDI: 127 × amplitude, rounded half to even, kept at 1 or
  /// more because a velocity of 0 is a note off.
  public var velocity: UInt8 {
    UInt8(min(127, max(1, (127 * Double(amplitude)).rounded(.toNearestOrEven))))
  }
}

/// basic-pitch's own defaults, as the spec keeps them. Doubles, as Python compares them: a
/// Float 0.3 is not Python's 0.3.
public struct BasicPitchOptions: Sendable, Equatable {
  /// How sure the model must be that a key starts, for a note to start there.
  public var onsetThreshold: Double
  /// How sure it must be that a key still sounds, for the note to go on.
  public var frameThreshold: Double
  /// Notes shorter than this, in seconds, are dropped.
  public var minimumNoteLength: Double

  /// Off by default, as in basic-pitch. When set, in dBFS: frames where the audio around them
  /// is quieter than this give no notes. The model scales each 2 s window to its own loudness,
  /// so it hears notes in near silence, such as the rests in a separated stem; -50 keeps them
  /// out and leaves anything played.
  public var levelFloor: Double?

  /// Off by default, as in basic-pitch. When set, in dB: an onset on a key that is already
  /// sounding starts a new note only if the key's pitch is at least this much louder after it
  /// than before; otherwise the note goes on through it. On a separated stem the model hears
  /// onsets inside held notes and Basic Pitch chops each into pieces; 3 joins most of those
  /// and keeps most keys struck again.
  public var restrikeRise: Double?

  public init(
    onsetThreshold: Double = 0.5, frameThreshold: Double = 0.3, minimumNoteLength: Double = 0.080,
    levelFloor: Double? = nil, restrikeRise: Double? = nil
  ) {
    self.onsetThreshold = onsetThreshold
    self.frameThreshold = frameThreshold
    self.minimumNoteLength = minimumNoteLength
    self.levelFloor = levelFloor
    self.restrikeRise = restrikeRise
  }

  public static let `default` = BasicPitchOptions()
}
