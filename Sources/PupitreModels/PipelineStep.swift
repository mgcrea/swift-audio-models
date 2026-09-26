/// The stages a song goes through on its way to something you can play along to. Each has its
/// own models and its own active choice; the user-facing names live in the app.
public enum PipelineStep: String, CaseIterable, Sendable {
  case separate
  case beats
  case notes
  case chords
}
