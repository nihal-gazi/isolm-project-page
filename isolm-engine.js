/**
 * IsoLM Browser On-Device Inference Engine (ONNX Runtime Web)
 * Fetches NihalGazi/IsoLM-DailyDialog-4L-Narrow directly from Hugging Face Hub,
 * caches assets locally via Cache API, runs 4L causal Transformer + ZCA whitening
 * + word_adapter.onnx completely client-side with zero-shot OOV vocabulary expansion.
 */

const HF_REPO_ID = "NihalGazi/IsoLM-DailyDialog-4L-Narrow";
const HF_BASE_URL = `https://huggingface.co/${HF_REPO_ID}/resolve/main`;
const CACHE_NAME = "isolm-dd-4l-narrow-v1";
const TOKEN_REGEX = /(?:'[A-Za-z]+|[A-Za-z]+(?:'[A-Za-z]+)*)|[0-9]+|\n|[^\w\s]/g;

export const USER_TOK = "<USER>";
export const ASST_TOK = "<ASSISTANT>";
export const EOT_TOK = "<EOT>";
export const UNK_TOK = "<UNK>";

export function tokenizeWords(text) {
  if (!text) return [];
  return text.match(TOKEN_REGEX) || [];
}

export function detokenizeWords(tokens, eotToken = EOT_TOK) {
  const out = [];
  const noSpaceBefore = new Set([",", ".", ":", ";", "!", "?", ")", "]", "'", "\n", eotToken]);
  const noSpaceAfter = new Set(["(", "[", "\n", "$", eotToken]);
  let inQuote = false;

  for (let i = 0; i < tokens.length; i++) {
    const tok = tokens[i];
    if (tok === eotToken) {
      out.push("\n\n");
      inQuote = false;
      continue;
    }
    if (tok === '"') {
      if (!inQuote) {
        const prefix = i === 0 || noSpaceAfter.has(tokens[i - 1]) ? "" : " ";
        out.push(prefix + '"');
        inQuote = true;
      } else {
        out.push('"');
        inQuote = false;
      }
      continue;
    }
    if (i === 0) {
      out.push(tok);
    } else if (tokens[i - 1] === '"' && inQuote) {
      out.push(tok);
    } else if (
      noSpaceBefore.has(tok) ||
      noSpaceAfter.has(tokens[i - 1]) ||
      tok === "-" ||
      tokens[i - 1] === "-"
    ) {
      out.push(tok);
    } else {
      out.push(" " + tok);
    }
  }
  return out.join("");
}

function l2NormalizeInPlace(vec) {
  let sumSq = 0;
  for (let i = 0; i < vec.length; i++) sumSq += vec[i] * vec[i];
  const inv = 1.0 / (Math.sqrt(sumSq) || 1e-12);
  for (let i = 0; i < vec.length; i++) vec[i] *= inv;
  return vec;
}

function dotFloat32(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

async function fetchWithCacheAndProgress(url, onChunk, cache) {
  if (cache) {
    try {
      const cached = await cache.match(url);
      if (cached) {
        const buf = await cached.arrayBuffer();
        if (onChunk) onChunk(buf.byteLength, true);
        return { buffer: buf, fromCache: true };
      }
    } catch (_) {
      // Cache unavailable; fall back to network
    }
  }

  const resp = await fetch(url, { mode: "cors", credentials: "omit" });
  if (!resp.ok) {
    throw new Error(`Failed to fetch ${url} (HTTP ${resp.status})`);
  }

  let buf;
  if (resp.body && resp.body.getReader) {
    const reader = resp.body.getReader();
    const chunks = [];
    let total = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      total += value.byteLength;
      if (onChunk) onChunk(value.byteLength, false);
    }
    const merged = new Uint8Array(total);
    let offset = 0;
    for (const c of chunks) {
      merged.set(c, offset);
      offset += c.byteLength;
    }
    buf = merged.buffer;
  } else {
    buf = await resp.arrayBuffer();
    if (onChunk) onChunk(buf.byteLength, false);
  }

  if (cache) {
    try {
      const contentType = url.endsWith(".json") ? "application/json" : "application/octet-stream";
      await cache.put(url, new Response(buf.slice(0), { headers: { "Content-Type": contentType } }));
    } catch (_) {
      // Ignore quota errors
    }
  }
  return { buffer: buf, fromCache: false };
}

export class IsoLMWebEngine {
  constructor() {
    this.ready = false;
    this.loading = false;
    this.fromCacheCount = 0;

    this.baseVocab = [];
    this.vocab = [];
    this.stoi = new Map();
    this.baseVocabSize = 0;
    this.embDim = 768;
    this.maxSeqLen = 272;
    this.logitScale = 42.365;

    // Quantized base concept banks
    this.vocabEg2Q8 = null;
    this.vocabEg2Scale = null;
    this.adaptedBankQ8 = null;
    this.adaptedBankScale = null;
    this.biasBase = null;
    this.zcaMean = null;
    this.zcaMat = null;

    // Dynamically zero-shot inserted OOV words
    this.extraInputEmbs = [];   // Float32Array(768) ZCA unit vecs
    this.extraAdaptedEmbs = []; // Float32Array(768) adapted unit vecs
    this.extraBiases = [];      // number
    this.extraMeta = [];        // { word, source, bias, neighbors }

    // Pre-encoded 299 genuine EG2 OOV pack
    this.oovPackWords = [];
    this.oovPackMap = new Map(); // lowercase -> { word, index }
    this.oovPackQ8 = null;
    this.oovPackScale = null;

    // ONNX sessions
    this.backboneSession = null;
    this.adapterSession = null;

    // Optional full on-device EmbeddingGemma-2 ONNX encoder
    this.eg2Tokenizer = null;
    this.eg2Model = null;
    this.eg2Ready = false;

    // Reusable logits buffer
    this._logitsBuf = null;

    // Multi-turn dialogue memory: array of { role: "user" | "assistant", ids: number[] }
    this.messages = [];
  }

  async clearCache() {
    if ("caches" in window) {
      await caches.delete(CACHE_NAME);
    }
  }

  async load(onProgress = () => {}) {
    if (this.ready || this.loading) return;
    this.loading = true;
    this.fromCacheCount = 0;

    try {
      if (typeof window.ort === "undefined") {
        throw new Error("ONNX Runtime Web failed to load from CDN.");
      }

      // Safe GitHub Pages configuration (no SharedArrayBuffer / COOP required)
      window.ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
      window.ort.env.wasm.numThreads = 1;
      window.ort.env.wasm.simd = true;
      window.ort.env.wasm.proxy = false;

      let cache = null;
      if ("caches" in window) {
        try {
          cache = await caches.open(CACHE_NAME);
        } catch (_) {
          cache = null;
        }
      }

      const files = [
        { key: "vocab", path: "vocab.json", est: 230_000, label: "Vocabulary (21,264 words)" },
        { key: "meta", path: "web/bank_meta.json", est: 2_000, label: "Manifold metadata" },
        { key: "oovMeta", path: "web/oov_words.json", est: 5_000, label: "EG2 OOV index (299 concepts)" },
        { key: "oovBin", path: "web/oov_eg2_pack.bin", est: 231_000, label: "EG2 OOV raw vectors" },
        { key: "adapter", path: "web/word_adapter.onnx", est: 1_970_000, label: "Word Adapter ONNX" },
        { key: "backbone", path: "web/isolm_backbone_q8.onnx", est: 14_440_000, label: "IsoLM 4L Backbone ONNX (INT8)" },
        { key: "bank", path: "web/bank_pack.bin", est: 35_280_000, label: "ZCA Concept Bank (INT8)" },
      ];

      const totalEst = files.reduce((a, f) => a + f.est, 0);
      let loadedBytes = 0;
      const buffers = {};

      for (const f of files) {
        onProgress({
          stage: `Fetching ${f.label}...`,
          loadedBytes,
          totalBytes: totalEst,
          pct: Math.min(92, Math.round((loadedBytes / totalEst) * 92)),
        });

        const { buffer, fromCache } = await fetchWithCacheAndProgress(
          `${HF_BASE_URL}/${f.path}`,
          (delta, isCached) => {
            loadedBytes += delta;
            onProgress({
              stage: `${isCached ? "Cached" : "Downloading"} ${f.label}...`,
              loadedBytes,
              totalBytes: Math.max(totalEst, loadedBytes),
              pct: Math.min(92, Math.round((loadedBytes / Math.max(totalEst, loadedBytes)) * 92)),
            });
          },
          cache
        );
        if (fromCache) this.fromCacheCount++;
        buffers[f.key] = buffer;
      }

      onProgress({ stage: "Parsing ZCA manifold & initializing ONNX WASM sessions...", loadedBytes, totalBytes: loadedBytes, pct: 95 });

      const dec = new TextDecoder("utf-8");
      this.baseVocab = JSON.parse(dec.decode(buffers.vocab));
      const meta = JSON.parse(dec.decode(buffers.meta));
      const oovMeta = JSON.parse(dec.decode(buffers.oovMeta));

      this.baseVocabSize = meta.vocab_size;
      this.embDim = meta.emb_dim;
      this.maxSeqLen = meta.max_seq_len;
      this.logitScale = meta.logit_scale;

      // Zero-copy typed array views directly over bank_pack.bin
      const bankBuf = buffers.bank;
      const sec = meta.sections;
      this.vocabEg2Q8 = new Int8Array(bankBuf, sec.vocab_eg2_q8.offset, sec.vocab_eg2_q8.byte_length);
      this.vocabEg2Scale = new Float32Array(bankBuf, sec.vocab_eg2_scale.offset, sec.vocab_eg2_scale.byte_length / 4);
      this.adaptedBankQ8 = new Int8Array(bankBuf, sec.adapted_bank_q8.offset, sec.adapted_bank_q8.byte_length);
      this.adaptedBankScale = new Float32Array(bankBuf, sec.adapted_bank_scale.offset, sec.adapted_bank_scale.byte_length / 4);
      this.biasBase = new Float32Array(bankBuf, sec.bias_base.offset, sec.bias_base.byte_length / 4);
      this.zcaMean = new Float32Array(bankBuf, sec.zca_mean.offset, sec.zca_mean.byte_length / 4);
      this.zcaMat = new Float32Array(bankBuf, sec.zca_mat.offset, sec.zca_mat.byte_length / 4);

      // Parse 299 pre-encoded real EG2 OOV concept pack
      this.oovPackWords = oovMeta.words;
      this.oovPackMap.clear();
      this.oovPackWords.forEach((w, idx) => {
        this.oovPackMap.set(w.toLowerCase(), { word: w, index: idx });
      });
      this.oovPackQ8 = new Int8Array(buffers.oovBin, oovMeta.q8_offset, oovMeta.q8_bytes);
      this.oovPackScale = new Float32Array(buffers.oovBin, oovMeta.scale_offset, oovMeta.scale_bytes / 4);

      this.resetVocabulary();

      // Compile ONNX Runtime Web WASM sessions
      const sessionOpts = {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      };
      this.adapterSession = await window.ort.InferenceSession.create(new Uint8Array(buffers.adapter), sessionOpts);
      this.backboneSession = await window.ort.InferenceSession.create(new Uint8Array(buffers.backbone), sessionOpts);

      this.ready = true;
      onProgress({
        stage: `Ready (${this.fromCacheCount === files.length ? "loaded from browser cache" : "cached locally"})`,
        loadedBytes,
        totalBytes: loadedBytes,
        pct: 100,
      });
    } finally {
      this.loading = false;
    }
  }

  resetVocabulary() {
    this.vocab = this.baseVocab.slice();
    this.stoi = new Map();
    for (let i = 0; i < this.vocab.length; i++) {
      this.stoi.set(this.vocab[i], i);
    }
    this.extraInputEmbs = [];
    this.extraAdaptedEmbs = [];
    this.extraBiases = [];
    this.extraMeta = [];
    this._logitsBuf = new Float32Array(this.vocab.length);
  }

  resetConversation() {
    this.messages = [];
  }

  getSpecialId(tok) {
    return this.stoi.has(tok) ? this.stoi.get(tok) : 0;
  }

  /** Apply saved (zca_mean, zca_mat) whitening + L2 normalization onto S^767. */
  whitenAndNormalize(rawVec768) {
    const E = this.embDim;
    const centered = new Float32Array(E);
    const mean = this.zcaMean;
    for (let i = 0; i < E; i++) centered[i] = rawVec768[i] - mean[i];

    const out = new Float32Array(E);
    const mat = this.zcaMat;
    for (let i = 0; i < E; i++) {
      const ci = centered[i];
      const rowOff = i * E;
      for (let j = 0; j < E; j++) {
        out[j] += ci * mat[rowOff + j];
      }
    }
    return l2NormalizeInPlace(out);
  }

  /** Retrieve dequantized ZCA unit vector for any existing word id. */
  getZcaVector(id) {
    const E = this.embDim;
    if (id >= this.baseVocabSize) {
      return new Float32Array(this.extraInputEmbs[id - this.baseVocabSize]);
    }
    const out = new Float32Array(E);
    const sc = this.vocabEg2Scale[id];
    const off = id * E;
    const q8 = this.vocabEg2Q8;
    for (let k = 0; k < E; k++) out[k] = q8[off + k] * sc;
    return out;
  }

  /** Find nearest lexical neighbors in the base 21,264-word ZCA manifold. */
  findNearestNeighbors(zcaVec768, topK = 8) {
    const V = this.baseVocabSize;
    const E = this.embDim;
    const q8 = this.vocabEg2Q8;
    const sc = this.vocabEg2Scale;

    const topScores = new Float32Array(topK).fill(-2);
    const topIds = new Int32Array(topK).fill(-1);

    for (let v = 1; v < V; v++) {
      const w = this.baseVocab[v];
      if (!w || w.startsWith("<") || w.length <= 1 || !/[A-Za-z]/.test(w)) continue;
      let dot = 0;
      const off = v * E;
      for (let k = 0; k < E; k += 8) {
        dot +=
          q8[off + k] * zcaVec768[k] +
          q8[off + k + 1] * zcaVec768[k + 1] +
          q8[off + k + 2] * zcaVec768[k + 2] +
          q8[off + k + 3] * zcaVec768[k + 3] +
          q8[off + k + 4] * zcaVec768[k + 4] +
          q8[off + k + 5] * zcaVec768[k + 5] +
          q8[off + k + 6] * zcaVec768[k + 6] +
          q8[off + k + 7] * zcaVec768[k + 7];
      }
      const sim = dot * sc[v];
      if (sim > topScores[topK - 1]) {
        let pos = topK - 1;
        while (pos > 0 && sim > topScores[pos - 1]) {
          topScores[pos] = topScores[pos - 1];
          topIds[pos] = topIds[pos - 1];
          pos--;
        }
        topScores[pos] = sim;
        topIds[pos] = v;
      }
    }

    const res = [];
    for (let i = 0; i < topK; i++) {
      if (topIds[i] >= 0) {
        res.push({ word: this.baseVocab[topIds[i]], sim: topScores[i] });
      }
    }
    return res;
  }

  /** Run word_adapter.onnx on a ZCA unit vector and append word to live runtime bank. */
  async insertFromZcaVector(word, zcaVec, source = "eg2-pack") {
    const clean = word.trim();
    if (!clean) throw new Error("Word cannot be empty.");
    if (this.stoi.has(clean)) {
      const existingId = this.stoi.get(clean);
      return { id: existingId, word: clean, alreadyExisted: true, meta: this.extraMeta[existingId - this.baseVocabSize] || null };
    }

    const tensor = new window.ort.Tensor("float32", zcaVec, [1, this.embDim]);
    const outputs = await this.adapterSession.run({ raw_zca: tensor });
    const adapted = new Float32Array(outputs.adapted_unit.data);
    const bias = Number(outputs.bias.data[0]);

    const id = this.vocab.length;
    this.vocab.push(clean);
    this.stoi.set(clean, id);
    this.extraInputEmbs.push(zcaVec);
    this.extraAdaptedEmbs.push(adapted);
    this.extraBiases.push(bias);

    const neighbors = this.findNearestNeighbors(zcaVec, 6);
    const meta = { word: clean, id, source, bias, neighbors };
    this.extraMeta.push(meta);
    this._logitsBuf = new Float32Array(this.vocab.length);

    return { id, word: clean, alreadyExisted: false, meta };
  }

  /** Insert an unseen word using its genuine EmbeddingGemma-2 vector from the 299-word pack. */
  async insertFromOovPack(wordQuery) {
    const entry = this.oovPackMap.get(wordQuery.trim().toLowerCase());
    if (!entry) return null;
    const { word, index } = entry;
    // Preserve exact typed casing if user typed lowercase/capitalized variant, or canonical pack word
    const targetWord = wordQuery.trim();
    if (this.stoi.has(targetWord)) {
      return { id: this.stoi.get(targetWord), word: targetWord, alreadyExisted: true };
    }

    const E = this.embDim;
    const raw = new Float32Array(E);
    const sc = this.oovPackScale[index];
    const off = index * E;
    for (let k = 0; k < E; k++) raw[k] = this.oovPackQ8[off + k] * sc;
    const zcaVec = this.whitenAndNormalize(raw);
    return await this.insertFromZcaVector(targetWord, zcaVec, `EmbeddingGemma-2 (${word})`);
  }

  /** Compose a brand-new custom word by blending ZCA directions of 1+ anchor concepts. */
  async insertFromAnchors(newWord, anchorList) {
    const E = this.embDim;
    const blend = new Float32Array(E);
    const used = [];

    for (const rawAnchor of anchorList) {
      const a = rawAnchor.trim();
      if (!a) continue;
      let vec = null;
      if (this.stoi.has(a)) {
        vec = this.getZcaVector(this.stoi.get(a));
        used.push(a);
      } else if (this.stoi.has(a.toLowerCase())) {
        vec = this.getZcaVector(this.stoi.get(a.toLowerCase()));
        used.push(a.toLowerCase());
      } else if (this.oovPackMap.has(a.toLowerCase())) {
        const entry = this.oovPackMap.get(a.toLowerCase());
        const raw = new Float32Array(E);
        const sc = this.oovPackScale[entry.index];
        const off = entry.index * E;
        for (let k = 0; k < E; k++) raw[k] = this.oovPackQ8[off + k] * sc;
        vec = this.whitenAndNormalize(raw);
        used.push(entry.word);
      }
      if (vec) {
        for (let k = 0; k < E; k++) blend[k] += vec[k];
      }
    }

    if (used.length === 0) {
      throw new Error("None of those anchor words were found in the 21,264-word vocabulary or EG2 OOV pack.");
    }
    l2NormalizeInPlace(blend);
    return await this.insertFromZcaVector(newWord, blend, `Concept blend (${used.join(" + ")})`);
  }

  /** Optional 1-click upgrade: load full text-only EmbeddingGemma-2 ONNX (q4, ~175 MB) via Transformers.js v4 */
  async loadFullEG2Encoder(onProgress = () => {}) {
    if (this.eg2Ready) return;
    onProgress("Importing @huggingface/transformers@4.4.0...");
    const tfjs = await import("https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.4.0/dist/transformers.min.js");
    tfjs.env.allowLocalModels = false;
    if (tfjs.env.backends?.onnx?.wasm) {
      tfjs.env.backends.onnx.wasm.numThreads = 1;
    }

    const repo = "onnx-community/embeddinggemma-2-ONNX";
    onProgress("Loading EmbeddingGemma-2 config (text-only)...");
    const config = await tfjs.AutoConfig.from_pretrained(repo);
    config.vision_config = null;
    config.audio_config = null;

    onProgress("Loading EmbeddingGemma-2 tokenizer...");
    this.eg2Tokenizer = await tfjs.AutoTokenizer.from_pretrained(repo);

    // Prefer WebGPU when available, cleanly fall back to WASM
    let device = "wasm";
    if (typeof navigator !== "undefined" && navigator.gpu) {
      try {
        const adapter = await navigator.gpu.requestAdapter();
        if (adapter) device = "webgpu";
      } catch (_) {
        device = "wasm";
      }
    }

    const loadWithDevice = async (dev) => {
      onProgress(`Downloading EmbeddingGemma-2 text encoder (q4, ~175 MB, ${dev})...`);
      return await tfjs.AutoModel.from_pretrained(repo, {
        config,
        device: dev,
        dtype: "q4",
        progress_callback: (info) => {
          if (info && typeof info.progress === "number") {
            const fname = info.file ? info.file.split("/").pop() : "EmbeddingGemma-2";
            onProgress(`Downloading ${fname}: ${info.progress.toFixed(0)}%`);
          }
        },
      });
    };

    try {
      this.eg2Model = await loadWithDevice(device);
    } catch (firstErr) {
      if (device !== "wasm") {
        console.warn("WebGPU EG2 load failed, retrying with WASM:", firstErr);
        device = "wasm";
        this.eg2Model = await loadWithDevice("wasm");
      } else {
        throw firstErr;
      }
    }

    this.eg2Device = device;
    this.eg2Ready = true;
    onProgress(`Full on-device EmbeddingGemma-2 ready (${device})!`);
  }

  /** Encode any arbitrary unseen word using the full on-device EmbeddingGemma-2 ONNX encoder. */
  async insertWithFullEG2(word) {
    if (!this.eg2Ready) throw new Error("Full EmbeddingGemma-2 ONNX encoder is not loaded yet.");
    const clean = word.trim();
    if (!clean) throw new Error("Word cannot be empty.");
    if (this.stoi.has(clean)) {
      return { id: this.stoi.get(clean), word: clean, alreadyExisted: true };
    }

    const inputs = await this.eg2Tokenizer([clean], { padding: true, truncation: true, max_length: 16 });
    const outputs = await this.eg2Model(inputs);

    let raw;
    if (outputs.sentence_embedding && outputs.sentence_embedding.data.length >= this.embDim) {
      raw = new Float32Array(outputs.sentence_embedding.data.slice(0, this.embDim));
    } else {
      const hs = outputs.last_hidden_state;
      const seqLen = hs.dims[1];
      const dim = hs.dims[2];
      const mask = inputs.attention_mask ? inputs.attention_mask.data : null;
      raw = new Float32Array(this.embDim);
      let count = 0;
      for (let t = 0; t < seqLen; t++) {
        const m = mask ? Number(mask[t]) : 1;
        if (m > 0) {
          const off = t * dim;
          for (let d = 0; d < this.embDim; d++) raw[d] += hs.data[off + d];
          count += m;
        }
      }
      if (count > 0) {
        for (let d = 0; d < this.embDim; d++) raw[d] /= count;
      }
    }
    l2NormalizeInPlace(raw);
    const zcaVec = this.whitenAndNormalize(raw);
    return await this.insertFromZcaVector(clean, zcaVec, `Live EmbeddingGemma-2 (${this.eg2Device || "wasm"})`);
  }

  /** Automatically adapt any unseen words in a user message via EG2 pack (or live EG2 if loaded). */
  async absorbUnseenWords(tokens) {
    const added = [];
    const seen = new Set();
    for (const tok of tokens) {
      if (seen.has(tok) || this.stoi.has(tok)) continue;
      if (tok === USER_TOK || tok === ASST_TOK || tok === EOT_TOK || tok.length < 2 || !/[A-Za-z]/.test(tok)) continue;
      seen.add(tok);

      if (this.oovPackMap.has(tok.toLowerCase())) {
        const res = await this.insertFromOovPack(tok);
        if (res && !res.alreadyExisted) added.push(res.word);
      } else if (this.eg2Ready) {
        const res = await this.insertWithFullEG2(tok);
        if (res && !res.alreadyExisted) added.push(res.word);
      }
    }
    return added;
  }

  /** Forward pass through 4L ONNX backbone -> unit direction predDir [768]. */
  async predictDirection(tokenIds) {
    const ctx = tokenIds.length > this.maxSeqLen ? tokenIds.slice(-this.maxSeqLen) : tokenIds;
    const T = ctx.length;
    const E = this.embDim;
    const embData = new Float32Array(T * E);
    const q8 = this.vocabEg2Q8;
    const sc = this.vocabEg2Scale;

    for (let t = 0; t < T; t++) {
      const id = ctx[t];
      const dstOff = t * E;
      if (id < this.baseVocabSize) {
        const s = sc[id];
        const srcOff = id * E;
        for (let k = 0; k < E; k++) {
          embData[dstOff + k] = q8[srcOff + k] * s;
        }
      } else {
        embData.set(this.extraInputEmbs[id - this.baseVocabSize], dstOff);
      }
    }

    const inputTensor = new window.ort.Tensor("float32", embData, [1, T, E]);
    const out = await this.backboneSession.run({ input_embs: inputTensor });
    return new Float32Array(out.pred_dir.data);
  }

  /** Fast 8x-unrolled INT8 cosine dot product + bias across all 21,264+ tokens. */
  computeLogits(predDir, oovBoost = 0.0) {
    const Vbase = this.baseVocabSize;
    const E = this.embDim;
    const q8 = this.adaptedBankQ8;
    const sc = this.adaptedBankScale;
    const bias = this.biasBase;
    const scale = this.logitScale;

    if (!this._logitsBuf || this._logitsBuf.length !== this.vocab.length) {
      this._logitsBuf = new Float32Array(this.vocab.length);
    }
    const logits = this._logitsBuf;

    for (let v = 0; v < Vbase; v++) {
      let dot = 0;
      const off = v * E;
      for (let k = 0; k < E; k += 8) {
        dot +=
          q8[off + k] * predDir[k] +
          q8[off + k + 1] * predDir[k + 1] +
          q8[off + k + 2] * predDir[k + 2] +
          q8[off + k + 3] * predDir[k + 3] +
          q8[off + k + 4] * predDir[k + 4] +
          q8[off + k + 5] * predDir[k + 5] +
          q8[off + k + 6] * predDir[k + 6] +
          q8[off + k + 7] * predDir[k + 7];
      }
      logits[v] = dot * sc[v] * scale + bias[v];
    }

    for (let j = 0; j < this.extraAdaptedEmbs.length; j++) {
      const v = Vbase + j;
      logits[v] = dotFloat32(this.extraAdaptedEmbs[j], predDir) * scale + this.extraBiases[j] + oovBoost;
    }

    return logits;
  }

  /** Sample next token and return Top-5 probability distribution for live UI visualization. */
  sampleNext(logits, recentIds, { temperature = 0.7, topP = 0.9, repetitionPenalty = 1.15 } = {}) {
    const V = logits.length;
    const work = new Float32Array(logits);

    // Mask non-content control tokens during assistant generation
    work[0] = -1e9;
    const uId = this.getSpecialId(USER_TOK);
    const aId = this.getSpecialId(ASST_TOK);
    if (uId > 0) work[uId] = -1e9;
    if (aId > 0) work[aId] = -1e9;

    // Repetition penalty on recent context/generated words
    if (repetitionPenalty !== 1.0 && recentIds.length > 0) {
      const seen = new Set(recentIds);
      for (const id of seen) {
        if (id > 0 && id < V) {
          work[id] = work[id] > 0 ? work[id] / repetitionPenalty : work[id] * repetitionPenalty;
        }
      }
    }

    const invTemp = temperature <= 0.05 ? 1.0 : 1.0 / temperature;
    let maxVal = -Infinity;
    for (let i = 0; i < V; i++) {
      const val = work[i] * invTemp;
      work[i] = val;
      if (val > maxVal) maxVal = val;
    }

    // Track Top-64 candidates for fast exact nucleus sampling & Top-5 visualization
    const K = 64;
    const topIds = new Int32Array(K).fill(-1);
    const topVals = new Float32Array(K).fill(-Infinity);
    let expSum = 0;

    for (let i = 0; i < V; i++) {
      const v = work[i];
      if (v > -1e8) {
        expSum += Math.exp(v - maxVal);
      }
      if (v > topVals[K - 1]) {
        let p = K - 1;
        while (p > 0 && v > topVals[p - 1]) {
          topVals[p] = topVals[p - 1];
          topIds[p] = topIds[p - 1];
          p--;
        }
        topVals[p] = v;
        topIds[p] = i;
      }
    }

    const topProbs = [];
    for (let i = 0; i < K; i++) {
      if (topIds[i] < 0) break;
      topProbs.push({
        id: topIds[i],
        word: this.vocab[topIds[i]],
        prob: Math.exp(topVals[i] - maxVal) / (expSum || 1e-12),
        isOov: topIds[i] >= this.baseVocabSize,
      });
    }

    const top5 = topProbs.slice(0, 5);
    if (temperature <= 0.05) {
      return { tokenId: topProbs[0].id, top5 };
    }

    // Nucleus top-p cut over top-64 candidates
    let cum = 0;
    const pool = [];
    for (const item of topProbs) {
      pool.push(item);
      cum += item.prob;
      if (cum >= topP) break;
    }
    let r = Math.random() * cum;
    let chosen = pool[0].id;
    for (const item of pool) {
      r -= item.prob;
      if (r <= 0) {
        chosen = item.id;
        break;
      }
    }
    return { tokenId: chosen, top5 };
  }

  /** Short real on-device micro-benchmark to pick a smooth memory cap (1..12 msgs) for this device. */
  async calibrateMemoryCap(onStep = () => {}) {
    if (!this.ready) throw new Error("Model is not loaded yet.");
    const userId = this.getSpecialId(USER_TOK);
    const asstId = this.getSpecialId(ASST_TOK);
    const fallbackWord = this.baseVocabSize > 20 ? 15 : 1;

    const makeDummySeq = (len) => {
      const arr = new Array(len);
      for (let i = 0; i < len; i++) {
        arr[i] = i === 0 ? userId : i === len - 1 ? asstId : fallbackWord + (i % 32);
      }
      return arr;
    };

    // 1 quick warmup pass so WASM JIT caches are primed
    onStep("Warming up WASM runtime...");
    await this.predictDirection(makeDummySeq(16));

    // Measure exact per-token latency (backbone + logits) at 4 representative context lengths
    const probeLens = [20, 72, 136, 200];
    const points = [];
    for (const T of probeLens) {
      onStep(`Benchmarking context length ${T} tokens...`);
      const seq = makeDummySeq(T);
      const t0 = performance.now();
      const predDir = await this.predictDirection(seq);
      this.computeLogits(predDir, 0.0);
      const ms = performance.now() - t0;
      points.push({ T, ms });
      await new Promise((r) => setTimeout(r, 0));
    }

    // Piecewise linear interpolation of step latency (ms/tok) for any sequence length T
    const estimateMs = (T) => {
      if (T <= points[0].T) return points[0].ms;
      for (let i = 1; i < points.length; i++) {
        if (T <= points[i].T) {
          const a = points[i - 1];
          const b = points[i];
          const frac = (T - a.T) / Math.max(1, b.T - a.T);
          return a.ms + frac * (b.ms - a.ms);
        }
      }
      return points[points.length - 1].ms;
    };

    // Estimate ~18 tokens per chat message (+8 prompt overhead); target smooth streaming (>= 13.3 tok/s -> <= 75 ms/tok)
    const TOKENS_PER_MSG = 18;
    const TARGET_SMOOTH_MS = 75;
    const FALLBACK_MS = 115;

    let recommendedCap = 1;
    for (let k = 12; k >= 1; k--) {
      const tEst = Math.min(200, k * TOKENS_PER_MSG + 8);
      if (estimateMs(tEst) <= TARGET_SMOOTH_MS) {
        recommendedCap = k;
        break;
      }
    }
    if (recommendedCap === 1 && estimateMs(2 * TOKENS_PER_MSG + 8) <= FALLBACK_MS) {
      for (let k = 6; k >= 2; k--) {
        if (estimateMs(k * TOKENS_PER_MSG + 8) <= FALLBACK_MS) {
          recommendedCap = k;
          break;
        }
      }
    }

    const estMs = estimateMs(Math.min(200, recommendedCap * TOKENS_PER_MSG + 8));
    const estTokS = estMs > 0 ? 1000 / estMs : 0;
    return {
      recommendedCap,
      estimatedMs: Number(estMs.toFixed(1)),
      estimatedTokS: Number(estTokS.toFixed(1)),
      points,
    };
  }

  /** Stream a multi-turn reply token-by-token with optional last-K message memory cap. */
  async generateReply(userText, options = {}, callbacks = {}) {
    const {
      maxNewTokens = 48,
      temperature = 0.7,
      topP = 0.9,
      repetitionPenalty = 1.15,
      oovBoost = 0.0,
      autoAdapt = true,
      capMemory = true,
      memoryCap = 6,
      signal = null,
    } = options;
    const { onAdapted = () => {}, onToken = () => {} } = callbacks;

    const rawToks = tokenizeWords(userText);
    let adapted = [];
    if (autoAdapt) {
      adapted = await this.absorbUnseenWords(rawToks);
      if (adapted.length > 0) onAdapted(adapted);
    }

    const userId = this.getSpecialId(USER_TOK);
    const asstId = this.getSpecialId(ASST_TOK);
    const eotId = this.getSpecialId(EOT_TOK);

    const userMsgIds = [userId, ...rawToks.map((t) => (this.stoi.has(t) ? this.stoi.get(t) : 0))];
    const curUserMsg = { role: "user", ids: userMsgIds };

    // Apply last-K messages cap (including the current user message) when enabled
    const candidateMsgs = this.messages.concat([curUserMsg]);
    const cappedMsgs = capMemory
      ? candidateMsgs.slice(-Math.max(1, Math.floor(memoryCap)))
      : candidateMsgs;

    // Pack selected messages from newest to oldest within safe backbone context budget
    const ctxLimit = Math.min(this.maxSeqLen - 16, 256);
    const curLen = userMsgIds.length + 1; // +1 for trailing <ASSISTANT>
    const trimmedCur = curLen > ctxLimit
      ? [userId, ...userMsgIds.slice(-(ctxLimit - 2))]
      : userMsgIds;

    let histIds = [];
    let messagesSent = 1; // current user message
    const histBudget = Math.max(0, ctxLimit - (trimmedCur.length + 1));

    for (let i = cappedMsgs.length - 2; i >= 0; i--) {
      const mIds = cappedMsgs[i].ids;
      if (mIds.length + histIds.length <= histBudget) {
        histIds = mIds.concat(histIds);
        messagesSent++;
      } else {
        break;
      }
    }

    const seq = histIds.concat(trimmedCur, [asstId]);
    const contextTokens = seq.length;
    const generatedIds = [];
    const t0 = performance.now();

    for (let step = 0; step < maxNewTokens; step++) {
      if (signal && signal.aborted) break;
      const predDir = await this.predictDirection(seq);
      const logits = this.computeLogits(predDir, oovBoost);
      const recent = seq.slice(-48);
      const { tokenId, top5 } = this.sampleNext(logits, recent, { temperature, topP, repetitionPenalty });

      if (tokenId === eotId) {
        onToken({
          done: true,
          text: detokenizeWords(generatedIds.map((id) => this.vocab[id])).trim(),
          top5,
          tokensGenerated: generatedIds.length,
          elapsedMs: performance.now() - t0,
        });
        break;
      }

      seq.push(tokenId);
      generatedIds.push(tokenId);
      const partialText = detokenizeWords(generatedIds.map((id) => this.vocab[id])).trim();

      onToken({
        done: false,
        tokenWord: this.vocab[tokenId],
        text: partialText,
        top5,
        tokensGenerated: generatedIds.length,
        elapsedMs: performance.now() - t0,
      });

      // Yield to browser paint loop for smooth live streaming
      await new Promise((r) => setTimeout(r, 0));
    }

    this.messages.push(curUserMsg);
    this.messages.push({ role: "assistant", ids: [asstId, ...generatedIds, eotId] });
    const finalText = detokenizeWords(generatedIds.map((id) => this.vocab[id])).trim();
    return {
      text: finalText || "(empty reply)",
      tokensGenerated: generatedIds.length,
      elapsedMs: performance.now() - t0,
      adapted,
      messagesSent,
      totalMessages: this.messages.length,
      contextTokens,
    };
  }

  /** Run exact scientific zero-shot rank probe on a prompt + target OOV word. */
  async runRankProbe(promptText, targetWord, oovBoost = 0.0) {
    const cleanWord = targetWord.trim();
    const existedBefore = this.stoi.has(cleanWord);
    const rawToks = tokenizeWords(promptText);
    // Auto-adapt any OOV words appearing in the prompt context (excluding targetWord itself)
    const ctxCandidates = rawToks.filter((t) => t.toLowerCase() !== cleanWord.toLowerCase());
    await this.absorbUnseenWords(ctxCandidates);
    const promptIds = rawToks.map((t) => (this.stoi.has(t) ? this.stoi.get(t) : 0));
    if (promptIds.length === 0) throw new Error("Please enter a non-empty prompt.");

    // Predict next-word unit direction BEFORE inserting target word (model weights don't change!)
    const predDir = await this.predictDirection(promptIds);

    // Insert target word zero-shot if not already in vocab
    let insertInfo = null;
    if (!existedBefore) {
      if (this.oovPackMap.has(cleanWord.toLowerCase())) {
        insertInfo = await this.insertFromOovPack(cleanWord);
      } else if (this.eg2Ready) {
        insertInfo = await this.insertWithFullEG2(cleanWord);
      } else {
        throw new Error(
          `"${cleanWord}" is not in the 299-word EG2 OOV pack. Pick one from the EG2 OOV list, compose it in the Vocabulary Manager tab, or load the optional Full EmbeddingGemma-2 ONNX encoder.`
        );
      }
    }

    const targetId = this.stoi.get(cleanWord);
    const zcaVec = this.getZcaVector(targetId);
    const neighbors = this.findNearestNeighbors(zcaVec, 8);

    // Score with boost = 0 (strictly unboosted) AND with user oovBoost
    const scoreAtBoost = (boostVal) => {
      const logits = this.computeLogits(predDir, boostVal);
      logits[0] = -1e9;
      const uId = this.getSpecialId(USER_TOK);
      const aId = this.getSpecialId(ASST_TOK);
      const eId = this.getSpecialId(EOT_TOK);
      if (uId > 0) logits[uId] = -1e9;
      if (aId > 0) logits[aId] = -1e9;
      if (eId > 0) logits[eId] = -1e9;

      const targetLogit = logits[targetId];
      let rank = 1;
      let maxVal = -Infinity;
      for (let i = 0; i < logits.length; i++) {
        if (logits[i] > maxVal) maxVal = logits[i];
        if (i !== targetId && logits[i] > targetLogit) rank++;
      }
      let expSum = 0;
      for (let i = 0; i < logits.length; i++) {
        if (logits[i] > -1e8) expSum += Math.exp(logits[i] - maxVal);
      }
      const prob = Math.exp(targetLogit - maxVal) / (expSum || 1e-12);

      // Top-10 predictions
      const K = 10;
      const topIds = new Int32Array(K).fill(-1);
      const topVals = new Float32Array(K).fill(-Infinity);
      for (let i = 0; i < logits.length; i++) {
        const v = logits[i];
        if (v > topVals[K - 1]) {
          let p = K - 1;
          while (p > 0 && v > topVals[p - 1]) {
            topVals[p] = topVals[p - 1];
            topIds[p] = topIds[p - 1];
            p--;
          }
          topVals[p] = v;
          topIds[p] = i;
        }
      }
      const top10 = [];
      for (let i = 0; i < K; i++) {
        if (topIds[i] < 0) break;
        top10.push({
          word: this.vocab[topIds[i]],
          prob: Math.exp(topVals[i] - maxVal) / (expSum || 1e-12),
          isTarget: topIds[i] === targetId,
          isOov: topIds[i] >= this.baseVocabSize,
        });
      }
      return { rank, prob, targetLogit, top10 };
    };

    const unboosted = scoreAtBoost(0.0);
    const boosted = oovBoost > 0 ? scoreAtBoost(oovBoost) : unboosted;

    // Cosine similarity between predicted direction and adapted target embedding
    let adaptedTarget;
    if (targetId >= this.baseVocabSize) {
      adaptedTarget = this.extraAdaptedEmbs[targetId - this.baseVocabSize];
    } else {
      adaptedTarget = new Float32Array(this.embDim);
      const sc = this.adaptedBankScale[targetId];
      const off = targetId * this.embDim;
      for (let k = 0; k < this.embDim; k++) adaptedTarget[k] = this.adaptedBankQ8[off + k] * sc;
    }
    const cosSim = dotFloat32(predDir, adaptedTarget);
    const priorBias = targetId >= this.baseVocabSize ? this.extraBiases[targetId - this.baseVocabSize] : this.biasBase[targetId];

    return {
      word: cleanWord,
      existedBefore,
      source: insertInfo?.meta?.source || (targetId < this.baseVocabSize ? "Base DailyDialog Vocab" : this.extraMeta[targetId - this.baseVocabSize]?.source || "Inserted OOV"),
      vocabSize: this.vocab.length,
      cosSim,
      priorBias,
      neighbors,
      unboosted,
      boosted,
      oovBoost,
    };
  }
}
