# IsoLM Project Page

Research project page and live on-device browser demo for **IsoLM: From Contrastive Embeddings to Generative Manifolds: Vocabulary-Free Output Heads for Small Language Models**.

- **Live Project Page:** https://nihal-gazi.github.io/isolm-project-page/
- **Paper:** https://arxiv.org/abs/2612.17062
- **Codebase:** https://github.com/nihal-gazi/IsoLM
- **Live Demo Model (Hugging Face):** https://huggingface.co/NihalGazi/IsoLM-DailyDialog-4L-Narrow

## Running Locally

Serve the static directory with any HTTP server (no build step required):

```bash
python -m http.server 8765
```

Then open `http://localhost:8765` in a modern browser. Clicking **Load IsoLM from Hugging Face** fetches the ONNX INT8 4-layer Transformer (`isolm_backbone_q8.onnx`), `word_adapter.onnx`, quantized ZCA concept bank, and 299 pre-encoded `EmbeddingGemma-2` unseen concepts directly from Hugging Face Hub (~49.7 MB, cached locally in the browser) and runs inference 100% on-device.

## Author & License

**Nihal Gazi** — Independent Researcher. Released under the MIT License.
