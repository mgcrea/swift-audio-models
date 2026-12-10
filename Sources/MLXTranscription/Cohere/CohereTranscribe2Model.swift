// Vendored from mlx-audio-swift at ea001a1 (Sources/MLXAudioSTT/Models/CohereTranscribe2/,
// MIT, see NOTICE.txt). Changed here: no Hugging Face download, swift-transformers tokenizer or
// STT protocol; greedy decoding only; 16 kHz mono in; progress per chunk, and a checkpoint
// (cancellation, waiting for the GPU) before every chunk and token; typed results.
import Foundation
import MLX
import MLXNN
import MLXSupport

/// One timed word: its text as the transcript writes it, and seconds from the start of the
/// recording.
struct CohereWord: Sendable, Equatable {
    let text: String
    let start: Double
    let end: Double
}

/// A transcription: the joined text, and each chunk the recording was cut into.
struct CohereTranscript: Sendable {
    struct Chunk: Sendable {
        let start: Double
        let end: Double
        let text: String
        let words: [CohereWord]
    }

    let text: String
    let chunks: [Chunk]
}

struct CohereTranscribe2Options: Sendable {
    enum TranscriptMode: String, Sendable { case verbatim, clean }
    var transcriptMode: TranscriptMode
    var wordTimestamps: Bool
    /// Most tokens decoded per chunk.
    var maxTokens: Int

    init(transcriptMode: TranscriptMode = .verbatim, wordTimestamps: Bool = false, maxTokens: Int = 1024) {
        self.transcriptMode = transcriptMode
        self.wordTimestamps = wordTimestamps
        self.maxTokens = maxTokens
    }
}

/// Cohere Transcribe 2 (`cohere_asr_v2`): `CohereLabs/cohere-transcribe-2.0` and its Nano
/// variant, from MLX checkpoints such as `mlx-community/cohere-transcribe-2.0-8bit`.
///
/// Audio longer than 35 s is cut at the quietest point of the last 5 s before each 35 s mark
/// and the pieces are transcribed in turn, as the reference does. `generationParameters.language`
/// is one of `ar de el en es fr it ja ko nl pl pt vi zh`, or `auto` (the default) to detect it.
final class CohereTranscribe2Model: Module {
    static let languages = ["ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"]

    let config: CohereTranscribe2Config

    @ModuleInfo(key: "model") var model: CohereTranscribe2Backbone
    @ModuleInfo(key: "proj_out") var projOut: Linear?
    @ModuleInfo(key: "word_timestamp_head") var wordTimestampHead: [Conv1d?]
    @ModuleInfo(key: "word_boundary_head") var wordBoundaryHead: CohereTranscribe2BoundaryHead?

    var tokenizer: CohereTokenizer?
    var wordAligner: CohereTranscribe2WordAligner?
    var supportsWordTimestamps: Bool { wordBoundaryHead != nil && wordAligner != nil }
    /// Noise the feature extractor adds before pre-emphasis (`processor_config.json`).
    var dither: Float = 1e-5

    init(_ config: CohereTranscribe2Config) {
        self.config = config
        _model.wrappedValue = CohereTranscribe2Backbone(config)
        if let layer = config.alignment?.timestampLayer, let vocabSize = config.alignment?.vocabSize {
            _wordTimestampHead.wrappedValue = Array(repeating: nil, count: layer) + [Conv1d(
                inputChannels: config.encoder.hiddenSize, outputChannels: vocabSize, kernelSize: 1)]
        } else {
            _wordTimestampHead.wrappedValue = []
        }
        if let alignment = config.alignment, alignment.boundaryLayer != nil {
            _wordBoundaryHead.wrappedValue = CohereTranscribe2BoundaryHead(config, alignment: alignment)
        }
        if !config.tieWordEmbeddings {
            _projOut.wrappedValue = Linear(config.decoder.hiddenSize, config.vocabSize, bias: false)
        }
    }

    // MARK: Generation

    /// The decoder prompt: the start token, then context, transcript, punctuation, mode and language.
    func promptTokens(language: String = "auto", transcriptMode: String = "verbatim") throws -> [Int] {
        guard let tokenizer else { throw CohereError.modelNotInitialized("Cohere Transcribe 2 tokenizer is not loaded") }
        let language = language.lowercased()
        guard language == "auto" || Self.languages.contains(language) else {
            throw CohereError.invalidInput("Cohere Transcribe 2 doesn't support language \"\(language)\"")
        }
        guard ["verbatim", "clean"].contains(transcriptMode) else {
            throw CohereError.invalidInput("transcriptMode must be verbatim or clean")
        }
        let tags = ["startofcontext", "startoftranscript", "pnc", transcriptMode, language == "auto" ? "unklang" : language]
        return try [config.decoderStartTokenId] + tags.map { tag in
            guard let id = tokenizer.tokenToId("<|\(tag)|>") else {
                throw CohereError.modelNotInitialized("The tokenizer has no <|\(tag)|> token")
            }
            return id
        }
    }

    /// Transcribes 16 kHz mono `waveform`: `language` one of `languages`, or nil to detect it.
    /// Cut into chunks of at most 35 s at quiet points; `progress` hears the fraction done
    /// after each one. `checkpoint` runs before each piece of GPU work (a chunk, a token, the
    /// timing heads): it throws to stop, and may wait.
    func transcribe(
        _ waveform: MLXArray, language: String?, options: CohereTranscribe2Options = .init(),
        checkpoint: () throws -> Void = { try Task.checkCancellation() },
        progress: (Double) -> Void = { _ in }
    ) throws -> CohereTranscript {
        try checkpoint()
        guard let tokenizer else { throw CohereError.modelNotInitialized("Cohere Transcribe 2 tokenizer is not loaded") }
        if options.wordTimestamps && !supportsWordTimestamps {
            throw CohereError.invalidInput("This checkpoint does not contain word timestamp heads")
        }
        guard waveform.ndim == 1, waveform.size >= CohereTranscribe2Audio.hopLength else {
            return CohereTranscript(text: "", chunks: [])
        }
        let waveform = waveform.asType(.float32)
        let language = (language ?? "auto").lowercased()
        let prompt = try promptTokens(language: language, transcriptMode: options.transcriptMode.rawValue)
        let budget = min(options.maxTokens, config.decoder.maxPositionEmbeddings - prompt.count)
        guard budget > 0 else { throw CohereError.invalidInput("Decoder context is too short for the prompt") }

        var transcript = ""
        var joiner = ChunkJoiner(language: language)
        var chunks: [CohereTranscript.Chunk] = []
        let total = waveform.dim(0)
        let sampleRate = Double(CohereTranscribe2Audio.sampleRate)
        var position = 0
        while position < total {
            try checkpoint()
            let end = Self.chunkEnd(waveform, from: position)
            var tokens: [Int] = []
            let alignment = try decode(waveform[position ..< end], prompt: prompt, budget: budget,
                                       timestamps: options.wordTimestamps, checkpoint: checkpoint) { tokens.append($0) }
            let text = tokenizer.decode(tokens, skipSpecialTokens: true)
                .trimmingCharacters(in: .whitespacesAndNewlines)
            transcript += joiner.append(text, isLast: end == total)
            var words: [CohereWord] = []
            if let alignment, let wordAligner {
                try checkpoint()
                let alignmentLanguage = language == "auto" && Self.scriptBalance(text) > 0 ? "zh" : language
                // A chunk that cannot be aligned loses its timings, not the recording's text.
                do {
                    words = try wordAligner.align(
                        text: text, language: alignmentLanguage, logits: alignment.ctc,
                        boundaries: alignment.boundaries, length: alignment.length,
                        offset: Double(position) / sampleRate, subsamplingFactor: config.encoder.subsamplingFactor)
                } catch is CohereError {
                    words = CohereTranscribe2WordAligner.evenlySpaced(
                        text: text, language: alignmentLanguage,
                        start: Double(position) / sampleRate, end: Double(end) / sampleRate)
                }
            }
            chunks.append(CohereTranscript.Chunk(
                start: Double(position) / sampleRate, end: Double(end) / sampleRate, text: text, words: words))
            position = end
            progress(Double(position) / Double(total))
        }
        try checkpoint()
        return CohereTranscript(text: transcript, chunks: chunks)
    }

    /// Greedy decoding of one chunk; `onToken` gets each token before the end token.
    private func decode(
        _ chunk: MLXArray, prompt: [Int], budget: Int,
        timestamps: Bool, checkpoint: () throws -> Void, onToken: (Int) -> Void
    ) throws -> (ctc: MLXArray, boundaries: MLXArray, length: Int)? {
        let filters = CohereTranscribe2Audio.melFilterbank(numMels: config.encoder.numMelBins)
        let (rawFeatures, valid) = CohereTranscribe2Audio.features(chunk, filters: filters, dither: dither)
        // The encoder runs in its convolutions' dtype, which quantization leaves alone.
        let dtype = (model.encoder.subsampler.layers[0] as? Conv2d)?.weight.dtype ?? .float32
        let features = rawFeatures.asType(dtype)
        let alignment = timestamps ? config.alignment : nil
        let capture = Set([alignment?.timestampLayer, alignment?.boundaryLayer].compactMap { $0 })
        let (encoded, mask, states) = model.encoder.encode(features, lengths: MLXArray([Int32(valid)]), capture: capture)
        let memory = model.decoder.proj(encoded)
        let memoryMask = mask[0..., .newAxis, .newAxis, 0...]
        let cache: [KVCache] = model.decoder.layers.map { _ in KVCache() }
        let crossCache = model.decoder.layers.map { _ in CohereTranscribe2CrossCache() }
        var ids = MLXArray(prompt.map(Int32.init)).expandedDimensions(axis: 0)
        for _ in 0 ..< budget {
            try checkpoint()
            let hidden = model.decoder(ids, memory: memory, memoryMask: memoryMask, cache: cache, crossCache: crossCache)
            let logits = decoderLogits(hidden)
            let next = argMax(logits.asType(.float32), axis: -1)
            let token = next.item(Int.self)
            if token == config.eosTokenId { break }
            onToken(token)
            ids = MLXArray([Int32(token)]).reshaped(1, 1)
        }
        if let timestampLayer = alignment?.timestampLayer, let boundaryLayer = alignment?.boundaryLayer,
           let timestampHead = wordTimestampHead[timestampLayer], let wordBoundaryHead,
           let timestampState = states[timestampLayer], let boundaryState = states[boundaryLayer] {
            let frames = (valid + config.encoder.subsamplingFactor - 1) / config.encoder.subsamplingFactor
            let ctc = timestampHead(timestampState.asType(.float32))[0]
            let boundary = wordBoundaryHead(boundaryState[0..., ..<frames, 0...].asType(.float32),
                                            features: features[0..., ..<valid, 0...].asType(.float32))[0]
            return (ctc, boundary, valid)
        }
        return nil
    }

    func decoderLogits(_ hidden: MLXArray) -> MLXArray {
        // Match Python's prefill GEMM shape before selecting the last position.
        let projected = projOut.map { $0(hidden) } ?? model.decoder.embedTokens.asLinear(hidden)
        return projected[0..., -1, 0...]
    }

    // MARK: Long audio

    static let chunkSamples = 35 * 16000
    static let searchSamples = 5 * 16000
    static let energyWindow = 1600

    /// Where the chunk starting at `start` ends: 35 s on, or earlier at the quietest 0.1 s of the
    /// last 5 s before that.
    static func chunkEnd(_ waveform: MLXArray, from start: Int) -> Int {
        let total = waveform.dim(0)
        let end = min(start + chunkSamples, total)
        guard end < total else { return end }
        let searchStart = end - searchSamples
        // Every window's energy in one evaluation, rather than one GPU round trip each.
        let windows = (searchSamples - 1) / energyWindow
        let energies = CohereTranscribe2AudioMath.powerOfTwo(
            waveform[searchStart ..< searchStart + windows * energyWindow].reshaped(windows, energyWindow)
        ).mean(axis: 1).asArray(Float.self)
        let quietest = energies.indices.min { energies[$0] < energies[$1] } ?? 0
        return searchStart + quietest * energyWindow
    }

    struct ChunkJoiner {
        private let language: String
        private var first = true
        private var totalBalance = 0
        private var deferredChunks: [String] = []

        init(language: String) { self.language = language }

        var knownSeparator: String? {
            if first || language == "zh" || language == "ja" { return "" }
            return language == "auto" ? nil : " "
        }

        mutating func append(_ text: String, isLast: Bool) -> String {
            if language == "auto" { totalBalance += CohereTranscribe2Model.scriptBalance(text) }
            if let separator = knownSeparator {
                first = false
                return separator + text
            }
            deferredChunks.append(text)
            guard isLast else { return "" }
            let separator = totalBalance > 0 ? "" : " "
            return separator + deferredChunks.joined(separator: separator)
        }
    }

    /// Positive when Chinese ideographs and Japanese kana outnumber other letters.
    static func scriptBalance(_ text: String) -> Int {
        text.unicodeScalars.reduce(0) { balance, scalar in
            switch scalar.properties.generalCategory {
            case .uppercaseLetter, .lowercaseLetter, .titlecaseLetter, .modifierLetter, .otherLetter:
                return balance + (isChineseOrJapanese(scalar) ? 1 : -1)
            default:
                return balance
            }
        }
    }

    private static func isChineseOrJapanese(_ scalar: Unicode.Scalar) -> Bool {
        let ranges: [ClosedRange<UInt32>] = [
            0x4E00 ... 0x9FFF, 0x3400 ... 0x4DBF, 0x20000 ... 0x2A6DF, 0x2A700 ... 0x2B73F, 0x2B740 ... 0x2B81F,
            0x2B820 ... 0x2CEAF, 0xF900 ... 0xFAFF, 0x2F800 ... 0x2FA1F,
            0x3040 ... 0x309F, 0x30A0 ... 0x30FF, 0x31F0 ... 0x31FF, 0xFF66 ... 0xFF9F,
        ]
        return ranges.contains { $0.contains(scalar.value) }
    }

    // MARK: Loading

    /// Accept both original Cohere and converted MLX keys and convolution layouts.
    static func sanitize(_ weights: [String: MLXArray], tieWordEmbeddings: Bool,
                         expectedShapes: [String: [Int]] = [:]) -> [String: MLXArray] {
        var result: [String: MLXArray] = [:]
        for (original, array) in weights {
            if original.hasPrefix("preprocessor.") || original.hasSuffix("num_batches_tracked")
                || (tieWordEmbeddings && original.hasPrefix("proj_out.")) { continue }
            var key = original
            if key.hasPrefix("encoder.") {
                key = key.replacingOccurrences(of: "encoder.pre_encode.conv.", with: "encoder.subsampler.layers.")
                    .replacingOccurrences(of: "encoder.pre_encode.out.", with: "encoder.subsampler.linear.")
                    .replacingOccurrences(of: "encoder.final_norm.", with: "encoder.out_norm.")
                for (source, target) in [("linear_q", "q_proj"), ("linear_k", "k_proj"), ("linear_v", "v_proj"), ("linear_out", "o_proj")] {
                    key = key.replacingOccurrences(of: ".self_attn.\(source).", with: ".self_attn.\(target).")
                }
                key = "model." + key.replacingOccurrences(of: ".conv.batch_norm.", with: ".conv.norm.")
            } else if key.hasPrefix("transf_decoder._decoder.") {
                key = key.replacingOccurrences(of: "transf_decoder._decoder.", with: "model.decoder.")
                for (source, target) in [("embedding.token_embedding", "embed_tokens"), ("encoder_bridge", "proj"),
                                         ("final_norm", "norm"), ("self_norm", "input_layernorm"), ("self_attention", "self_attn"),
                                         ("cross_norm", "post_attention_layernorm"), ("cross_attention", "encoder_attn"),
                                         ("ffn_norm", "final_layernorm"), ("ffn", "mlp")] {
                    key = key.replacingOccurrences(of: ".\(source).", with: ".\(target).")
                }
            } else if key.hasPrefix("aux_ctc.heads.") {
                key = key.replacingOccurrences(of: #"aux_ctc\.heads\.(\d+)\.net\.1\."#,
                                               with: "word_timestamp_head.$1.", options: .regularExpression)
            } else if key.hasPrefix("aux_ctc.boundary_head.") {
                key = key.replacingOccurrences(of: "aux_ctc.boundary_head.", with: "word_boundary_head.")
                for (source, target) in [("enc_proj", "encoder_projection"), ("mel_proj", "mel_projection"),
                                         ("pw", "pointwise_conv"), ("out", "classifier")] {
                    key = key.replacingOccurrences(of: ".\(source).", with: ".\(target).")
                }
                if key == "word_boundary_head.sub" { key = "word_boundary_head.subframe_embeddings" }
            }
            var value = array
            if let shape = expectedShapes[key], shape != value.shape {
                if value.ndim == 3 { value = value.transposed(0, 2, 1) }
                else if value.ndim == 4 { value = value.transposed(0, 2, 3, 1) }
            }
            if key.hasPrefix("word_boundary_head.") || key.hasPrefix("word_timestamp_head.") { value = value.asType(.float32) }
            result[key] = value
        }
        return result
    }

    /// Loads a checkpoint folder: `config.json`, the safetensors, `tokenizer.json` and
    /// `processor_config.json`.
    static func fromModelDirectory(_ directory: URL) throws -> CohereTranscribe2Model {
        let config = try JSONDecoder().decode(
            CohereTranscribe2Config.self, from: Data(contentsOf: directory.appendingPathComponent("config.json")))
        if let alignment = config.alignment {
            let indices = [alignment.timestampLayer, alignment.boundaryLayer].compactMap { $0 }
            guard indices.allSatisfy((0..<config.encoder.numHiddenLayers).contains) else {
                throw CohereError.invalidInput("Alignment layer index is outside the encoder")
            }
        }
        let model = CohereTranscribe2Model(config)
        let files = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
            .filter { $0.lastPathComponent.hasPrefix("model") && $0.pathExtension == "safetensors" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        guard !files.isEmpty else {
            throw CohereError.modelNotInitialized("No Cohere Transcribe 2 safetensors in \(directory.path)")
        }
        var weights: [String: MLXArray] = [:]
        for file in files { weights.merge(try MLX.loadArrays(url: file)) { _, new in new } }
        let shapes = Dictionary(uniqueKeysWithValues: model.parameters().flattened().map { ($0.0, $0.1.shape) })
        weights = sanitize(weights, tieWordEmbeddings: config.tieWordEmbeddings, expectedShapes: shapes)
        if let quantization = config.quantization {
            guard let mode = QuantizationMode(rawValue: quantization.mode) else {
                throw CohereError.modelNotInitialized("Unknown quantization mode \(quantization.mode)")
            }
            quantize(model: model) { path, _ in
                path.hasPrefix("word_boundary_head") || path.hasPrefix("word_timestamp_head")
                    || weights["\(path).scales"] == nil ? nil : (quantization.groupSize, quantization.bits, mode)
            }
        }
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: .all)
        let tokenizerJSON = try Data(contentsOf: directory.appendingPathComponent("tokenizer.json"))
        let tokenizer = try CohereTokenizer(data: tokenizerJSON)
        model.tokenizer = tokenizer
        if !model.wordTimestampHead.isEmpty, model.wordBoundaryHead != nil {
            model.wordAligner = try CohereTranscribe2WordAligner(tokenizer: tokenizer, tokenizerJSON: tokenizerJSON)
        }
        if let data = try? Data(contentsOf: directory.appendingPathComponent("processor_config.json")),
           let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let extractor = json["feature_extractor"] as? [String: Any],
           let dither = extractor["dither"] as? NSNumber
        {
            model.dither = dither.floatValue
        }
        model.train(false)
        eval(model)
        return model
    }
}
