// swift-tools-version: 6.3
import PackageDescription

// PupitreModels holds the machine-learning models the song tools run: which exist (the
// registry), which are on disk (the store), and how to run them (the separators).
//
// It imports Foundation, CoreML, CryptoKit and Accelerate and nothing else, and depends on no
// other package. The network and the Core ML compiler sit behind protocols, so
// `swift test --package-path apps/apple/Packages/PupitreModels` runs offline in seconds. The
// live suite downloads a real model and runs only with PUPITRE_LIVE=1
// (`make test-models-live`).
let package = Package(
  name: "PupitreModels",
  platforms: [.macOS(.v26), .iOS(.v26)],
  products: [
    .library(name: "PupitreModels", targets: ["PupitreModels"])
  ],
  targets: [
    .target(name: "PupitreModels"),
    .testTarget(
      name: "PupitreModelsTests", dependencies: ["PupitreModels"],
      resources: [.copy("Fixtures")]),
  ]
)
