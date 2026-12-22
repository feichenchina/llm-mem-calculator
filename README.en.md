# KV Cache Calculator

[简体中文](README.md) | [English](README.en.md)

**Default language: Simplified Chinese**

A web-based tool for estimating KV cache memory consumption during large language model (LLM) inference. It supports GQA, MLA, linear attention, and hybrid attention architectures, and helps with model selection, context-length planning, concurrency analysis, and pre-deployment capacity estimation.

**Live Demo:** https://feichenchina.github.io/llm-mem-calculator/

> **Disclaimer:** Results are planning estimates based on model configurations and the calculator's assumptions. They do not guarantee actual memory allocation for a particular inference backend, hardware platform, or deployment topology. Validate estimates against your target serving stack.

## Features

### Single-model Calculator

Estimate KV cache memory for one model by configuring its architecture and inference parameters, including context length, batch size, and KV cache precision.

Open the live [single-model calculator](https://feichenchina.github.io/llm-mem-calculator/).

### Model Comparison

Compare multiple models side by side and visualize KV cache memory differences across configurations with an interactive chart.

Open the live [model comparison page](https://feichenchina.github.io/llm-mem-calculator/compare.html).

### Key Capabilities

- **Precision options:** BF16/FP16, FP8/INT8, FP4/INT4, and Ascend W8A8/W4A8 weight-format options.
- **Draft KV cache:** Account for MTP/DSpark draft layers separately from backbone cache ratios.
- **Linear-attention states:** Include linear-attention layer state memory in estimates.
- **Multimodal weights:** Include auxiliary vision-tower and aligner parameters for supported multimodal checkpoints.
- **Context presets:** Quick-select context lengths from 1K to 1M tokens.
- **Memory breakdown:** Inspect per-layer KV cache usage.
- **Formula display:** View the formulas and key parameters used for each model.
- **Dark mode:** Switch between light and dark themes.
- **Chart export:** Export comparison charts as PNG or copy them to the clipboard.

## Supported Architectures

| Architecture | Example models |
|---|---|
| Standard GQA | Qwen3, Llama 3.x, Qwen2.5, MiniMax M2.x |
| MLA (Multi-head Latent Attention) | DeepSeek V3, DeepSeek R1, Kimi K2.5/K2.6/K2.7 Code |
| KDA + Gated MLA (Kimi Delta Attention) | Kimi K3 |
| DSA + MLA (DeepSeek V4 Hybrid) | DeepSeek V4 Pro/Pro-0813, V4 Flash/Flash-0731/Vision-Exp, DeepSeek V3.2, GLM-5/5.1/5.2/5.3 |
| CED + shared compressed KV | DeepSeek V4.1 Flash |
| KDA linear attention + sparse MLA | GLM-5.3-Flash |
| Mixed full attention + sliding window | Gemma 4, Cohere Command, MiMo-V2.5 |
| Linear + full hybrid attention | Qwen3.5, Qwen3.6, Qwen3.8, Qwen AgentWorld 35B-A3B |
| GDN linear attention + QSA | Qwen3.8-Flash-Next |

These are the architecture families and example models currently covered. Refer to the actual UI and implementation for precise support and calculation details.

## Usage

1. Open the [live calculator](https://feichenchina.github.io/llm-mem-calculator/).
2. Select a model on the single-model page, or adjust the parameters to match your model configuration.
3. Set inference parameters such as context length, batch size, and KV cache precision.
4. Review the total and per-layer breakdown. Use the comparison page to compare multiple models.

## Estimation Scope and Limitations

- **Parallelism estimates are not deployment guarantees.** Attention KV is generally estimated using effective KV heads for TP partitioning; MLA follows the assumptions in the current implementation. Actual partitioning depends on the inference backend.
- **Linear-attention states have additional constraints.** For GLM-5.3-Flash and Qwen3.8-Flash-Next, linear states are TP-sharded by whole heads only when evenly divisible, and conservatively replicated across CP.
- **Some indexer states are not sharded by query-head TP.** The single-key indexer and DeepSeek V4.1 shared-key indexer follow the calculator's current estimation rules.
- **Some model layouts remain provisional.** Qwen indexer tail layout and GLM/Qwen MTP indexer omission require backend verification. DeepSeek cross-PP source-cache sharing also depends on backend support.
- **Multimodal weight accounting varies.** Some vision-module parameter counts come from official configurations or structural estimates and may not match serialized checkpoint bytes. The UI identifies estimates where applicable.
- **Not all runtime overhead is included.** Results may exclude allocator fragmentation, compressor workspaces, temporary tensors, communication buffers, framework-reserved memory, and other runtime overhead.

## Local Development

This is a static web application and does not require a build step. Clone the repository and open `index.html` directly, or serve the directory with any static file server.

```bash
git clone https://github.com/feichenchina/llm-mem-calculator.git
cd llm-mem-calculator
python3 -m http.server 8765
```

Then open http://localhost:8765.

### Regression Tests

Run the following command to execute cache-calculation regression checks after changing the calculation logic:

```bash
node tests/cache-regression.cjs
```

## Model-specific Notes

### DeepSeek V4.1 Flash

DeepSeek V4.1 Flash global cache is owned by layers 2, 8, 14, and 20. Eight layers perform indexing, but only these four store indexer K; reindexing reuses K.

When both Main KV and Indexer K cache precision selectors are set to FP4, estimated global storage per token is:

```text
(3/2 + 1) × [(512/2 + 512/16) + (128/2 + 128/32)] = 890 bytes
```

The scale groups are 16 channels for Main KV and 32 channels for Indexer K. The total also includes fixed sliding-window storage and optional draft cache, so it is not simply `890 × tokens`.

This is packed-storage accounting, not the BF16 dequantized buffers of the minimal reference runtime. Allocator overhead, compressor workspaces, and transient buffers are excluded. The 1/4 claim is not a universal same-precision total-memory ratio.

References:

- [DeepSeek V4.1 Flash official implementation](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/model.py)
- [DeepSeek V4.1 Flash official model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/README.md)

### Multimodal Models

For multimodal checkpoints, the weight/deployment pages include the auxiliary vision encoder when the official configuration exposes it. DeepSeek V4 Flash Vision Exp follows the parameterization in the official reference implementation; Kimi K2.7 Code uses Moonshot's published 400M Vision Encoder count.

Vision totals for GLM-5.3-Flash and Qwen3.8 are structural estimates derived from official vision configurations. They are marked as estimates in the UI and should be treated as planning figures, not exact serialized-checkpoint byte counts. Qwen AgentWorld is treated as language-model-only because its official model card states that the checkpoint contains only language-model weights, even though the architecture defines visual components.

## License

This project is licensed under the MIT License. See [LICENSE](./LICENSE).
