// swift-format-ignore-file
// Vendored from mlx-audio-swift 244458d (MIT, Copyright (c) 2025 Prince Canuma; see
// Resources/NOTICE.txt): Sources/MLXAudioCodecs/Mimi/Seanet.swift, lines 1-255.

import Foundation
@preconcurrency import MLX
import MLXNN

// MARK: - Config

struct MimiSeanetConfig {
    let dimension: Int
    let channels: Int
    let causal: Bool
    let nfilters: Int
    let nresidualLayers: Int
    let ratios: [Int]
    let ksize: Int
    let residualKsize: Int
    let lastKsize: Int
    let dilationBase: Int
    let padMode: PadMode
    let trueSkip: Bool
    let compress: Int

    init(
        dimension: Int,
        channels: Int,
        causal: Bool,
        nfilters: Int,
        nresidualLayers: Int,
        ratios: [Int],
        ksize: Int,
        residualKsize: Int,
        lastKsize: Int,
        dilationBase: Int,
        padMode: PadMode,
        trueSkip: Bool,
        compress: Int
    ) {
        self.dimension = dimension
        self.channels = channels
        self.causal = causal
        self.nfilters = nfilters
        self.nresidualLayers = nresidualLayers
        self.ratios = ratios
        self.ksize = ksize
        self.residualKsize = residualKsize
        self.lastKsize = lastKsize
        self.dilationBase = dilationBase
        self.padMode = padMode
        self.trueSkip = trueSkip
        self.compress = compress
    }
}

// MARK: - MimiSeanetResnetBlock

final class MimiSeanetResnetBlock: Module {
    @ModuleInfo var block: [MimiStreamableConv1d]
    @ModuleInfo var shortcut: MimiStreamableConv1d?

    init(cfg: MimiSeanetConfig, dim: Int, ksizesAndDilations: [(Int, Int)]) {
        var layers: [MimiStreamableConv1d] = []
        let hidden = dim / cfg.compress
        for (i, kd) in ksizesAndDilations.enumerated() {
            let (ksize, dilation) = kd
            let inC = (i == 0) ? dim : hidden
            let outC = (i == ksizesAndDilations.count - 1) ? dim : hidden
            layers.append(MimiStreamableConv1d(
                inChannels: inC, outChannels: outC, ksize: ksize,
                stride: 1, dilation: dilation, groups: 1, bias: true,
                causal: cfg.causal, padMode: cfg.padMode
            ))
        }
        self._block = ModuleInfo(wrappedValue: layers)

        if cfg.trueSkip {
            self._shortcut = ModuleInfo(wrappedValue: nil)
        } else {
            self._shortcut = ModuleInfo(wrappedValue: MimiStreamableConv1d(
                inChannels: dim, outChannels: dim, ksize: 1,
                stride: 1, dilation: 1, groups: 1, bias: true,
                causal: cfg.causal, padMode: cfg.padMode
            ))
        }
    }

    func callAsFunction(_ xs: MLXArray) -> MLXArray {
        var x = xs
        for b in block {
            x = b(elu(x, alpha: 1.0))
        }
        if let sc = shortcut {
            x = x + sc(xs)
        } else {
            x = x + xs
        }
        return x
    }
}

// MARK: - MimiEncoderLayer

final class MimiEncoderLayer: Module {
    @ModuleInfo var residuals: [MimiSeanetResnetBlock]
    @ModuleInfo var downsample: MimiStreamableConv1d

    init(cfg: MimiSeanetConfig, ratio: Int, mult: Int) {
        var res: [MimiSeanetResnetBlock] = []
        var dilation = 1
        for _ in 0..<cfg.nresidualLayers {
            res.append(MimiSeanetResnetBlock(
                cfg: cfg,
                dim: mult * cfg.nfilters,
                ksizesAndDilations: [(cfg.residualKsize, dilation), (1, 1)]
            ))
            dilation *= cfg.dilationBase
        }
        self._residuals = ModuleInfo(wrappedValue: res)

        // NOTE: causal = true here (matches python)
        self._downsample = ModuleInfo(wrappedValue: MimiStreamableConv1d(
            inChannels: mult * cfg.nfilters,
            outChannels: mult * cfg.nfilters * 2,
            ksize: ratio * 2,
            stride: ratio,
            dilation: 1,
            groups: 1,
            bias: true,
            causal: true,
            padMode: cfg.padMode
        ))
    }

    func callAsFunction(_ xs: MLXArray) -> MLXArray {
        var x = xs
        for r in residuals { x = r(x) }
        return downsample(elu(x, alpha: 1.0))
    }
}

// MARK: - MimiSeanetEncoder

final class MimiSeanetEncoder: Module {
    @ModuleInfo var init_conv1d: MimiStreamableConv1d
    @ModuleInfo var layers: [MimiEncoderLayer]
    @ModuleInfo var final_conv1d: MimiStreamableConv1d

    init(cfg: MimiSeanetConfig) {
        var mult = 1

        self._init_conv1d = ModuleInfo(wrappedValue: MimiStreamableConv1d(
            inChannels: cfg.channels, outChannels: mult * cfg.nfilters,
            ksize: cfg.ksize, stride: 1, dilation: 1, groups: 1, bias: true,
            causal: cfg.causal, padMode: cfg.padMode
        ))

        var encLayers: [MimiEncoderLayer] = []
        for ratio in cfg.ratios.reversed() {
            encLayers.append(MimiEncoderLayer(cfg: cfg, ratio: ratio, mult: mult))
            mult *= 2
        }
        self._layers = ModuleInfo(wrappedValue: encLayers)

        self._final_conv1d = ModuleInfo(wrappedValue: MimiStreamableConv1d(
            inChannels: mult * cfg.nfilters, outChannels: cfg.dimension,
            ksize: cfg.lastKsize, stride: 1, dilation: 1, groups: 1, bias: true,
            causal: cfg.causal, padMode: cfg.padMode
        ))
    }

    func callAsFunction(_ xs: MLXArray) -> MLXArray {
        var x = init_conv1d(xs)
        for l in layers { x = l(x) }
        x = elu(x, alpha: 1.0)
        return final_conv1d(x)
    }
}
