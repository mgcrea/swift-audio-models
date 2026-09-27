// swift-tools-version: 6.3
import PackageDescription

// PupitreModels holds the machine-learning models the song tools run: which exist (the
// registry), which are on disk (the store), and how to run them (the separators).
//
// It imports Foundation, CoreML, CryptoKit, Accelerate and MLX, and depends on one package:
// mlx-swift, for the models whose network is written in Swift. It is pinned exactly: the
// separator relies on MLX_ENABLE_TF32, an environment variable internal to MLX (see
// MLXRuntime.swift). The network and the Core ML compiler sit behind protocols, so
// `swift test --package-path apps/apple/Packages/PupitreModels` runs offline in seconds. The
// live suite downloads real models and runs only with PUPITRE_LIVE=1
// (`make test-models-live`).
let package = Package(
  name: "PupitreModels",
  platforms: [.macOS(.v26), .iOS(.v26)],
  products: [
    .library(name: "PupitreModels", targets: ["PupitreModels"])
  ],
  dependencies: [
    .package(url: "https://github.com/ml-explore/mlx-swift", exact: "0.31.6")
  ],
  targets: [
    .target(
      name: "PupitreModels",
      dependencies: [.product(name: "MLX", package: "mlx-swift")]),
    .testTarget(
      name: "PupitreModelsTests", dependencies: ["PupitreModels"],
      resources: [.copy("Fixtures")]),
  ]
)
