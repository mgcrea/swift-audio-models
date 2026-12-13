import MLX

/// MLX's buffer cache limit is one number for the whole process. An app may set it at launch
/// (`MLXRuntime.limitMemory`), and each product lowers it to its own figure at the start of
/// each run, never raising it: the app's cap holds, and a product that runs after another with
/// a higher figure still works under its own.
package enum MLXCacheLimit {
  package static func lower(to limit: Int) {
    if Memory.cacheLimit > limit { Memory.cacheLimit = limit }
  }
}
