import Foundation

/// What ships beside the code: `NOTICE.txt`, the licences of the vendored code and the
/// model's attribution, which an app shows in its About pane.
public enum SpeechSynthesisResources {
  public static let notice: URL = {
    guard let url = Bundle.module.url(forResource: "NOTICE", withExtension: "txt") else {
      preconditionFailure("SpeechSynthesis's bundle has no NOTICE.txt")
    }
    return url
  }()
}
