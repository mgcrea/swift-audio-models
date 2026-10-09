// swift-tools-version: 6.3
import PackageDescription

// The machine-learning models Pochette, Pupitre and Cadence run on the device: which exist,
// which are on disk, and the code that runs them. One product per job, so an app links only
// what it uses.
//
// `AudioModels` is the model entry, the installer (pinned Hugging Face commits, every file's
// size and SHA-256 checked before an install is kept), the store an app's Models pane
// observes, and the audio the models take. Foundation, CryptoKit, Core ML and AVFoundation.
//
// `StemSeparation` is HTDemucs on MLX, a network written in Swift, and the entry pinning its
// weights. mlx-swift is pinned exactly: the separator relies on MLX_ENABLE_TF32, an
// environment variable internal to MLX (see MLXRuntime.swift).
//
// SwiftPM resolves every dependency of a package, so an app that links only AudioModels
// still fetches mlx-swift once. Nothing it does not link is built into it.
let package = Package(
  name: "swift-audio-models",
  platforms: [.macOS(.v26), .iOS(.v26)],
  products: [
    .library(name: "AudioModels", targets: ["AudioModels"]),
    .library(name: "StemSeparation", targets: ["StemSeparation"]),
  ],
  dependencies: [
    .package(url: "https://github.com/ml-explore/mlx-swift", exact: "0.31.6")
  ],
  targets: [
    .target(name: "AudioModels"),
    .target(
      name: "StemSeparation",
      dependencies: ["AudioModels", .product(name: "MLX", package: "mlx-swift")]),
    .testTarget(name: "AudioModelsTests", dependencies: ["AudioModels"]),
    .testTarget(
      name: "StemSeparationTests", dependencies: ["AudioModels", "StemSeparation"],
      resources: [.copy("Fixtures")]),
  ]
)
