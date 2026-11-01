/// The jobs a model does. Each has its own models and, in an app's store, its own active
/// choice; the user-facing names live in the app.
public enum ModelStep: String, CaseIterable, Sendable {
  case separate
  case beats
  case notes
  case chords
  /// Text to speech in a voice taken from a reference clip.
  case speak
  /// Speech to text.
  case transcribe
  /// Who spoke when.
  case diarize
  /// Where speech starts and stops, so a live stream can be cut at its pauses.
  case detectSpeech
}
