// swift-format-ignore-file
// Vendored from mlx-audio-swift 244458d (MIT, Copyright (c) 2025 Prince Canuma; see
// Resources/NOTICE.txt): Sources/MLXAudioCodecs/Mimi/Conv.swift, the encoder's half.

import Foundation
@preconcurrency import MLX
import MLXNN

// MARK: - MimiConv1d (NCL adapter over MLXNN.Conv1d)

final class MimiConv1d: MLXNN.Conv1d {

    init(
        inChannels: Int,
        outChannels: Int,
        ksize: Int,
        stride: Int = 1,
        padding: Int = 0,
        groups: Int = 1,
        dilation: Int = 1,
        bias: Bool = true
    ) {
        super.init(
            inputChannels: inChannels,
            outputChannels: outChannels,
            kernelSize: ksize,
            stride: stride,
            padding: padding,
            dilation: dilation,
            groups: groups,
            bias: bias
        )
    }

    // NCL -> NLC -> conv1d -> NCL
    override func callAsFunction(_ xsNCL: MLXArray) -> MLXArray {
        let xsNLC = swappedAxes(xsNCL, 1, 2)
        let y = super.callAsFunction(xsNLC)
        return swappedAxes(y, 1, 2)
    }
}

// MARK: - Normalized wrappers (kept as simple pass-through like Python)

final class MimiNormConv1d: Module {
    @ModuleInfo var conv: MimiConv1d

    init(
        inChannels: Int, outChannels: Int, ksize: Int,
        stride: Int = 1, padding: Int = 0,
        groups: Int = 1, dilation: Int = 1, bias: Bool = true
    ) {
        self._conv = ModuleInfo(wrappedValue: MimiConv1d(
            inChannels: inChannels, outChannels: outChannels, ksize: ksize,
            stride: stride, padding: padding, groups: groups, dilation: dilation, bias: bias
        ))
    }

    func callAsFunction(_ xs: MLXArray) -> MLXArray { conv(xs) }
}

// MARK: - Helpers

@inline(__always)
func getExtraPaddingForConv1d(xs: MLXArray, ksize: Int, stride: Int, paddingTotal: Int) -> Int {
    let len = xs.shape[2]
    let nframes = max(len + paddingTotal - ksize, 0)
    let nf = Double(nframes) / Double(stride) + 1.0
    let idealLen = (Int(ceil(nf)) - 1) * stride + ksize - paddingTotal
    return max(0, idealLen - len)
}

// MARK: - MimiStreamableConv1d

final class MimiStreamableConv1d: Module {
    private let causal: Bool
    private let padMode: PadMode
    private let ksizeBase: Int
    @ModuleInfo var conv: MimiNormConv1d

    init(
        inChannels: Int,
        outChannels: Int,
        ksize: Int,
        stride: Int,
        dilation: Int,
        groups: Int,
        bias: Bool,
        causal: Bool,
        padMode: PadMode
    ) {
        self.causal = causal
        self.padMode = padMode
        self.ksizeBase = ksize
        self._conv = ModuleInfo(wrappedValue: MimiNormConv1d(
            inChannels: inChannels, outChannels: outChannels, ksize: ksize,
            stride: stride, padding: 0, groups: groups, dilation: dilation, bias: bias
        ))
    }

    func callAsFunction(_ xsNCL: MLXArray) -> MLXArray {
        // Effective kernel size with dilation
        let dil = conv.conv.dilation
        let kEff = (ksizeBase - 1) * dil + 1
        let paddingTotal = kEff - conv.conv.stride
        let extra = getExtraPaddingForConv1d(
            xs: xsNCL, ksize: kEff, stride: conv.conv.stride, paddingTotal: paddingTotal
        )
        let z = IntOrPair(0)
        let pad: (Int, Int) = {
            if causal { return (paddingTotal, 0) }
            let pr = paddingTotal / 2
            return (paddingTotal - pr, pr)
        }()
        let (padL, padR) = pad
        let widths: [IntOrPair] = [z, z, IntOrPair((padL, padR + extra))]
        let xPad = padded(xsNCL, widths: widths, mode: padMode)
        return conv(xPad)
    }
}

// MARK: - Upsample/Downsample wrappers

final class MimiConvDownsample1d: Module {
    @ModuleInfo var conv: MimiStreamableConv1d

    init(stride: Int, dim: Int, causal: Bool) {
        self._conv = ModuleInfo(wrappedValue: MimiStreamableConv1d(
            inChannels: dim, outChannels: dim, ksize: 2*stride,
            stride: stride, dilation: 1, groups: 1, bias: false,
            causal: causal, padMode: .edge
        ))
    }

    func callAsFunction(_ xs: MLXArray) -> MLXArray { conv(xs) }
}
