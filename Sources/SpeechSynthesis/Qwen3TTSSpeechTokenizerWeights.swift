// swift-format-ignore-file
// Vendored from mlx-audio-swift 244458d (MIT, Copyright (c) 2025 Prince Canuma; see
// Resources/NOTICE.txt): Sources/MLXAudioTTS/Models/Qwen3TTS/Qwen3TTSSpeechTokenizer.swift, lines 1102-1464.

import Foundation
@preconcurrency import MLX
import MLXNN

extension Qwen3TTSSpeechTokenizer {
    static func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var sanitized: [String: MLXArray] = [:]
        var codebookData = [String: [String: MLXArray]]()
        var encoderTransformerQKV = [Int: [String: MLXArray]]()
        var encoderCodebookData = [String: [String: MLXArray]]()

        let encoderLayerConvMap: [Int: String] = [
            0: "encoder_model.encoder.init_conv1d",
            3: "encoder_model.encoder.layers.0.downsample",
            6: "encoder_model.encoder.layers.1.downsample",
            9: "encoder_model.encoder.layers.2.downsample",
            12: "encoder_model.encoder.layers.3.downsample",
            14: "encoder_model.encoder.final_conv1d",
        ]
        let encoderResidualLayerMap: [Int: Int] = [1: 0, 4: 1, 7: 2, 10: 3]
        let encoderResidualBlockMap: [Int: Int] = [1: 0, 3: 1]

        func setEncoderQKV(layerIdx: Int, key: String, value: MLXArray) {
            var entry = encoderTransformerQKV[layerIdx] ?? [:]
            entry[key] = value
            encoderTransformerQKV[layerIdx] = entry
        }

        func stripKnownPrefixes(_ key: String) -> String {
            var normalized = key
            let prefixes = ["speech_tokenizer.", "encoder_model.", "decoder_model."]
            var didStrip = true
            while didStrip {
                didStrip = false
                for prefix in prefixes {
                    if normalized.hasPrefix(prefix) {
                        normalized = String(normalized.dropFirst(prefix.count))
                        didStrip = true
                        break
                    }
                }
            }
            return normalized
        }

        func splitBeforeLastCodebookPath(_ key: String) -> String {
            let marker = "._codebook."
            if let idx = key.range(of: marker, options: .backwards) {
                return String(key[..<idx.lowerBound])
            }
            return key
        }

        func splitBeforeCodebookPath(_ key: String) -> String {
            let marker = ".codebook."
            if let idx = key.range(of: marker, options: .backwards) {
                return String(key[..<idx.lowerBound])
            }
            return key
        }

        func mapEncoderQuantizerLayers(_ rest: String) -> String? {
            if rest.contains("codebook.") { return nil }
            if rest.hasPrefix("layers.") || rest.contains(".layers.") {
                if rest.hasPrefix("rvq_first.") {
                    let tail = String(rest.dropFirst("rvq_first.".count))
                    return "encoder_model.quantizer.rvq_first.vq.\(tail)"
                }
                if rest.hasPrefix("rvq_rest.") {
                    let tail = String(rest.dropFirst("rvq_rest.".count))
                    return "encoder_model.quantizer.rvq_rest.vq.\(tail)"
                }
                if rest.hasPrefix("semantic_residual_vector_quantizer.") {
                    let tail = String(rest.dropFirst("semantic_residual_vector_quantizer.".count))
                    return "encoder_model.quantizer.rvq_first.vq.\(tail)"
                }
                if rest.hasPrefix("acoustic_residual_vector_quantizer.") {
                    let tail = String(rest.dropFirst("acoustic_residual_vector_quantizer.".count))
                    return "encoder_model.quantizer.rvq_rest.vq.\(tail)"
                }
                if rest.hasPrefix("codebook.") {
                    return nil
                }
                if rest.hasPrefix("layers.") {
                    return "encoder_model.quantizer.rvq_rest.vq.\(rest)"
                }
            }
            return nil
        }

        func mapEncoderQuantizerPrefix(_ rest: String) -> String {
            if rest.hasPrefix("semantic_residual_vector_quantizer.") {
                return "encoder_model.quantizer.rvq_first"
            }
            if rest.hasPrefix("acoustic_residual_vector_quantizer.") {
                return "encoder_model.quantizer.rvq_rest"
            }
            if rest.hasPrefix("rvq_first.") {
                return "encoder_model.quantizer.rvq_first"
            }
            if rest.hasPrefix("rvq_rest.") {
                return "encoder_model.quantizer.rvq_rest"
            }
            return "encoder_model.quantizer.rvq_rest"
        }

        func encoderCodebookLayerIndex(from path: String) -> Int? {
            let parts = path.split(separator: ".")
            guard let layersIndex = parts.firstIndex(of: "layers"),
                  layersIndex + 1 < parts.count else { return nil }
            return Int(parts[layersIndex + 1])
        }

        func encoderCodebookPrefix(from basePath: String) -> String {
            if basePath.contains("rvq_first.") {
                return "encoder_model.quantizer.rvq_first"
            }
            if basePath.contains("rvq_rest.") {
                return "encoder_model.quantizer.rvq_rest"
            }
            if basePath.contains("semantic_residual_vector_quantizer") {
                return "encoder_model.quantizer.rvq_first"
            }
            return "encoder_model.quantizer.rvq_rest"
        }

        for (rawKey, var v) in weights {
            let k = stripKnownPrefixes(rawKey)
            if k.isEmpty || k == "encoder_model" || k == "decoder_model" || k == "speech_tokenizer" {
                continue
            }

            // Skip speaker encoder weights now handled separately
            if Qwen3TTSSpeakerEncoder.stripSpeakerEncoderPrefix(from: k) != nil {
                continue
            }

            // Collect decoder codebook cluster_usage and embedding_sum
            if k.contains("_codebook.cluster_usage") || k.contains("_codebook.embedding_sum") {
                let basePath = splitBeforeLastCodebookPath(k)
                if codebookData[basePath] == nil { codebookData[basePath] = [:] }
                if k.contains("cluster_usage") {
                    codebookData[basePath]!["cluster_usage"] = v
                } else {
                    codebookData[basePath]!["embedding_sum"] = v
                }
                continue
            }
            if k.contains("_codebook.initialized") || k.contains(".codebook.initialized") {
                continue
            }

            if k.hasPrefix("encoder.") {
                if k.hasPrefix("encoder.encoder.layers.") {
                    let parts = k.split(separator: ".")
                    guard parts.count >= 4, let layerIdx = Int(parts[3]) else { continue }
                    let n = layerIdx

                    if k.contains(".block.") {
                        guard let residualLayerIdx = encoderResidualLayerMap[n],
                              parts.count > 5,
                              let blockIdx = Int(parts[5]),
                              let convIdx = encoderResidualBlockMap[blockIdx] else {
                            continue
                        }
                        let basePath = "encoder_model.encoder.layers.\(residualLayerIdx).residuals.0.block.\(convIdx)"
                        let suffix = String(parts.dropFirst(6).joined(separator: "."))
                        let newKey = "\(basePath).conv.\(suffix)"
                        if suffix.hasSuffix("weight"), v.ndim == 3 {
                            v = v.transposed(0, 2, 1)
                        }
                        sanitized[newKey] = v
                    } else if let convMapPath = encoderLayerConvMap[n] {
                        let suffix = String(parts.dropFirst(4).joined(separator: "."))
                        let newKey = "\(convMapPath).conv.\(suffix)"
                        if suffix.hasSuffix("weight"), v.ndim == 3 {
                            v = v.transposed(0, 2, 1)
                        }
                        sanitized[newKey] = v
                    }
                    continue
                }

                if k.hasPrefix("encoder.encoder_transformer.layers.")
                    || k.hasPrefix("encoder.encoder_transformer.transformer.layers.") {
                    let parts = k.split(separator: ".")
                    let isNestedTransformer = parts.count >= 5 && parts[2] == "transformer" && parts[3] == "layers"
                    let layerIdxOffset = isNestedTransformer ? 4 : 3
                    guard parts.count > layerIdxOffset,
                          let layerIdx = Int(parts[layerIdxOffset]) else { continue }
                    let suffix = String(parts.dropFirst(layerIdxOffset + 1).joined(separator: "."))

                    if suffix.contains("self_attn.q_proj.weight") {
                        setEncoderQKV(layerIdx: layerIdx, key: "q", value: v)
                    } else if suffix.contains("self_attn.k_proj.weight") {
                        setEncoderQKV(layerIdx: layerIdx, key: "k", value: v)
                    } else if suffix.contains("self_attn.v_proj.weight") {
                        setEncoderQKV(layerIdx: layerIdx, key: "v", value: v)
                    } else if suffix.contains("self_attn.qkv.weight") && v.ndim == 2 {
                        let totalDim = v.dim(0)
                        let headDim = totalDim / 3
                        guard totalDim % 3 == 0, headDim > 0 else { continue }

                        setEncoderQKV(layerIdx: layerIdx, key: "q", value: v[0 ..< headDim])
                        setEncoderQKV(layerIdx: layerIdx, key: "k", value: v[headDim ..< headDim * 2])
                        setEncoderQKV(layerIdx: layerIdx, key: "v", value: v[headDim * 2 ..< totalDim])
                    } else if suffix.contains("self_attn.out_proj.weight")
                        || suffix.contains("self_attn.o_proj.weight") {
                        sanitized["encoder_model.encoder_transformer.transformer.layers.\(layerIdx).self_attn.out_proj.weight"] = v
                    } else if suffix.contains("mlp.fc1.weight") {
                        sanitized["encoder_model.encoder_transformer.transformer.layers.\(layerIdx).gating.linear1.weight"] = v
                    } else if suffix.contains("mlp.fc2.weight") {
                        sanitized["encoder_model.encoder_transformer.transformer.layers.\(layerIdx).gating.linear2.weight"] = v
                    } else if suffix.contains("input_layernorm.weight") {
                        sanitized["encoder_model.encoder_transformer.transformer.layers.\(layerIdx).norm1.weight"] = v
                    } else if suffix.contains("input_layernorm.bias") {
                        sanitized["encoder_model.encoder_transformer.transformer.layers.\(layerIdx).norm1.bias"] = v
                    } else if suffix.contains("post_attention_layernorm.weight") {
                        sanitized["encoder_model.encoder_transformer.transformer.layers.\(layerIdx).norm2.weight"] = v
                    } else if suffix.contains("post_attention_layernorm.bias") {
                        sanitized["encoder_model.encoder_transformer.transformer.layers.\(layerIdx).norm2.bias"] = v
                    } else if suffix.contains("self_attn_layer_scale.scale") {
                        sanitized["encoder_model.encoder_transformer.transformer.layers.\(layerIdx).layer_scale_1.scale"] = v
                    } else if suffix.contains("mlp_layer_scale.scale") {
                        sanitized["encoder_model.encoder_transformer.transformer.layers.\(layerIdx).layer_scale_2.scale"] = v
                    }
                    continue
                }

                if k.hasPrefix("encoder.downsample.") {
                    let suffix = k.replacingOccurrences(of: "encoder.downsample.", with: "")
                    let newKey = "encoder_model.downsample.conv.conv.\(suffix)"
                    if suffix.hasSuffix("weight"), v.ndim == 3 {
                        v = v.transposed(0, 2, 1)
                    }
                    sanitized[newKey] = v
                    continue
                }

                if k.hasPrefix("encoder.quantizer.") {
                    let rest = k.replacingOccurrences(of: "encoder.quantizer.", with: "")

                    let isExplicitEmbedTensor =
                        rest.contains(".codebook.embed.weight")
                        || rest.hasSuffix(".codebook.embed")
                        || rest.hasSuffix("codebook.embed")
                    if isExplicitEmbedTensor {
                        continue
                    }

                    if rest.contains("codebook.cluster_usage") ||
                        rest.contains("codebook.embed_sum") ||
                        rest.contains("codebook.embedding_sum") {
                        let basePath = splitBeforeCodebookPath(rest)
                        if encoderCodebookData[basePath] == nil { encoderCodebookData[basePath] = [:] }
                        if rest.contains("cluster_usage") {
                            encoderCodebookData[basePath]!["cluster_usage"] = v
                        } else {
                            encoderCodebookData[basePath]!["embedding_sum"] = v
                        }
                        continue
                    }
                    if rest.contains("codebook.initialized") {
                        continue
                    }

                    if rest.contains("input_proj.weight") || rest.contains("output_proj.weight") {
                        let projType = rest.contains("input_proj") ? "input_proj" : "output_proj"
                        let basePath = mapEncoderQuantizerPrefix(rest)
                        let newKey = "\(basePath).\(projType).weight"
                        if rest.hasSuffix("weight"), v.ndim == 3 {
                            v = v.transposed(0, 2, 1)
                        }
                        sanitized[newKey] = v
                    }
                    if let mappedLayers = mapEncoderQuantizerLayers(rest) {
                        sanitized[mappedLayers] = v
                        continue
                    }
                    continue
                }

                continue
            }

            // Existing decoder weight handling
            if k.contains("_codebook.cluster_usage") || k.contains("_codebook.embedding_sum") {
                // handled above
                continue
            }

            // Transpose conv weights: PyTorch [out, in, kernel] → MLX format
            let isTransposeConv = (k.contains("upsample") && k.contains(".0.conv.weight"))
                || (k.contains("decoder.decoder") && k.contains("block.1.conv.weight"))

            if isTransposeConv, v.ndim == 3 {
                if !checkArrayShapeQwen3(v) {
                    v = v.transposed(1, 2, 0)
                }
            } else if k.contains("conv.weight"), v.ndim == 3 {
                if !checkArrayShapeQwen3(v) {
                    v = v.transposed(0, 2, 1)
                }
            } else if k.contains("_proj.weight"), v.ndim == 3 {
                if !checkArrayShapeQwen3(v) {
                    v = v.transposed(0, 2, 1)
                }
            }

            // Remap: upsample.X.Y.rest → upsample.X.layers.Y.rest
            // MLXNN unflattened() creates .array for numeric keys, but UpsampleLayer
            // exposes children via named "layers" property, so we insert "layers."
            var key = k
            if key.contains("upsample.") {
                key = key.replacingOccurrences(
                    of: #"upsample\.(\d+)\.(\d+)"#,
                    with: "upsample.$1.layers.$2",
                    options: .regularExpression
                )
            }
            sanitized[key] = v
        }

        for (layerIdx, qkv) in encoderTransformerQKV {
            guard let q = qkv["q"], let k = qkv["k"], let v = qkv["v"] else { continue }
            let inProj = concatenated([q, k, v], axis: 0)
            sanitized["encoder_model.encoder_transformer.transformer.layers.\(layerIdx).self_attn.in_proj.weight"] = inProj
        }

        for (basePath, data) in encoderCodebookData {
            guard let clusterUsage = data["cluster_usage"],
                  let embeddingSum = data["embedding_sum"],
                  let layerIdx = encoderCodebookLayerIndex(from: basePath) else {
                continue
            }
            let groupPrefix = encoderCodebookPrefix(from: basePath)
            let prefix = "\(groupPrefix).vq.layers.\(layerIdx).codebook"
            sanitized["\(prefix).initialized"] = MLXArray.zeros([1], dtype: .float32)
            sanitized["\(prefix).cluster_usage"] = clusterUsage
            sanitized["\(prefix).embedding_sum"] = embeddingSum
        }

        // Keep decoder codebook statistics to derive embeddings via updateInPlace().
        for (basePath, data) in codebookData {
            guard let clusterUsage = data["cluster_usage"],
                  let embeddingSum = data["embedding_sum"] else { continue }
            sanitized["\(basePath).codebook.initialized"] = MLXArray.zeros([1], dtype: .float32)
            sanitized["\(basePath).codebook.cluster_usage"] = clusterUsage
            sanitized["\(basePath).codebook.embedding_sum"] = embeddingSum
        }

        return sanitized
    }
}

// MARK: - Conv weight shape heuristic

func checkArrayShapeQwen3(_ arr: MLXArray) -> Bool {
    guard arr.ndim == 3 else { return false }
    let (_, dim2, dim3) = (arr.dim(0), arr.dim(1), arr.dim(2))

    if dim2 == 1 {
        return dim3 > 64 // dim3 large → likely in_channels → MLX format
    } else if dim3 == 1 {
        return dim2 <= 64 // dim2 small → likely kernel → MLX format
    }
    return dim2 < dim3
}
