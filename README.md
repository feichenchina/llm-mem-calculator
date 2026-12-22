# KV Cache 计算器 | KV Cache Calculator

**默认中文，附英文说明。**  
**Chinese is the default language; English documentation is provided below each section.**

一个用于估算大语言模型（LLM）推理过程中 KV Cache 显存占用的交互式 Web 工具，支持标准 GQA、MLA、线性注意力及多种混合注意力架构。可用于模型选型、上下文长度规划、并发容量评估和推理部署前的资源预估。

An interactive web tool for estimating KV cache memory consumption during large language model (LLM) inference. It supports standard GQA, MLA, linear attention, and hybrid attention architectures. Use it for model selection, context-length planning, concurrency analysis, and pre-deployment capacity estimation.

**在线体验 / Live Demo：**  
https://feichenchina.github.io/llm-mem-calculator/

> 说明：计算结果是基于模型配置和当前计算假设得出的规划估算值，不等同于特定推理框架、硬件或部署拓扑下的实际显存分配结果。部署前请结合目标后端进行验证。  
> Note: Results are planning estimates based on model configurations and the calculator's assumptions. They are not a guarantee of actual memory allocation for a particular inference backend, hardware platform, or deployment topology. Validate estimates against your target serving stack.

## 功能介绍 | Features

### 1. 单模型计算 | Single-model Calculator

输入模型结构和推理参数，估算单个模型的 KV Cache 占用。支持调整上下文长度、Batch Size、KV Cache 精度及其他模型参数。

Estimate KV cache memory for one model by configuring its architecture and inference parameters, including context length, batch size, KV cache precision, and other model settings.

![Calculator](./assets/calculator.png)

### 2. 多模型对比 | Model Comparison

支持多个模型并排对比，并通过交互式图表直观查看不同模型配置下的 KV Cache 占用差异。

Compare multiple models side by side and visualize KV cache memory differences across model configurations with an interactive chart.

![Compare](./assets/compare.png)

### 3. 主要能力 | Key Capabilities

- **多种精度选项 / Precision options：** BF16/FP16、FP8/INT8、FP4/INT4，以及昇腾 W8A8/W4A8 权重格式选项。
- **Draft KV Cache：** 单独考虑 MTP/DSpark 等 Draft 层及其与 Backbone Cache 的比例关系。
- **线性注意力状态 / Linear-attention states：** 将线性注意力层的状态占用纳入估算。
- **多模态模型权重 / Multimodal weights：** 对受支持的多模态模型，纳入辅助视觉编码器（Vision Tower）及 Aligner 参数。
- **上下文长度预设 / Context presets：** 支持从 1K 到 1M tokens 的快捷选择。
- **显存构成明细 / Memory breakdown：** 展示逐层 KV Cache 占用明细。
- **计算公式 / Formula display：** 展示各模型对应的计算公式和关键参数。
- **深色模式 / Dark mode：** 支持浅色与深色主题切换。
- **图表导出 / Chart export：** 支持将对比图表导出为 PNG 或复制到剪贴板。

## 支持的模型架构 | Supported Architectures

以下为当前计算器覆盖的架构类型及示例模型。具体模型、配置和计算逻辑以页面实际支持项及代码实现为准。

The following table lists architecture families and example models covered by the calculator. Refer to the actual UI and implementation for the precise model configurations and calculation logic.

| 架构类型 / Architecture | 示例模型 / Example models |
|---|---|
| 标准 GQA / Standard GQA | Qwen3、Llama 3.x、Qwen2.5、MiniMax M2.x |
| MLA（Multi-head Latent Attention） | DeepSeek V3、DeepSeek R1、Kimi K2.5/K2.6/K2.7 Code |
| KDA + Gated MLA（Kimi Delta Attention） | Kimi K3 |
| DSA + MLA（DeepSeek V4 Hybrid） | DeepSeek V4 Pro/Pro-0813、V4 Flash/Flash-0731/Vision-Exp、DeepSeek V3.2、GLM-5/5.1/5.2/5.3 |
| CED + 共享压缩 KV / Shared compressed KV | DeepSeek V4.1 Flash |
| KDA 线性注意力 + 稀疏 MLA / KDA linear + sparse MLA | GLM-5.3-Flash |
| 全注意力 + 滑动窗口混合 / Mixed Full + Sliding Window | Gemma 4、Cohere Command、MiMo-V2.5 |
| 线性注意力 + 全注意力混合 / Linear + Full Hybrid | Qwen3.5、Qwen3.6、Qwen3.8、Qwen AgentWorld 35B-A3B |
| GDN 线性注意力 + QSA | Qwen3.8-Flash-Next |

## 使用方法 | Usage

1. 打开 [在线计算器](https://feichenchina.github.io/llm-mem-calculator/)。
2. 在单模型计算页面选择模型，或根据实际模型配置调整参数。
3. 设置上下文长度、Batch Size、KV Cache 精度等推理参数。
4. 查看总量及逐层占用明细；需要横向比较时，进入多模型对比页面。

1. Open the [live calculator](https://feichenchina.github.io/llm-mem-calculator/).
2. Select a model on the single-model page, or adjust the parameters to match your model configuration.
3. Set inference parameters such as context length, batch size, and KV cache precision.
4. Review the total and per-layer breakdown. Use the comparison page to compare multiple models.

## 估算口径与限制 | Estimation Scope and Limitations

- **并行切分不等于实际部署保证。** 部署估算中，Attention KV 通常按有效 KV Heads 考虑 TP 切分；MLA 的相关缓存按当前实现假设处理。实际切分方式取决于推理后端。
- **线性注意力状态有额外约束。** GLM-5.3-Flash 和 Qwen3.8-Flash-Next 的线性状态仅在可整除时按完整 Head 进行 TP 切分，并按保守口径在 CP 间复制。
- **部分索引器状态不会随 Query Head TP 切分。** 单 Key Indexer 以及 DeepSeek V4.1 的共享 Key Indexer 按当前实现口径估算。
- **部分模型布局仍属于暂定估算。** Qwen Indexer 尾部布局、GLM/Qwen MTP Indexer 是否省略等仍需结合后端实现确认；DeepSeek 跨 PP 的源缓存共享也依赖后端支持。
- **多模态权重口径存在差异。** 部分模型的视觉模块参数量来自官方配置或结构估算，不一定等于序列化 checkpoint 的实际字节数；页面会对估算项作相应提示。
- **不包含所有运行时开销。** 计算结果不一定包含分配器碎片、压缩器工作区、临时张量、通信缓冲区、框架预留显存及其他运行时开销。

- **Parallelism estimates are not deployment guarantees.** Attention KV is generally estimated using effective KV heads for TP partitioning; MLA follows the assumptions in the current implementation. Actual partitioning depends on the inference backend.
- **Linear-attention states have additional constraints.** For GLM-5.3-Flash and Qwen3.8-Flash-Next, linear states are TP-sharded by whole heads only when evenly divisible, and conservatively replicated across CP.
- **Some indexer states are not sharded by query-head TP.** The single-key indexer and DeepSeek V4.1 shared-key indexer follow the calculator's current estimation rules.
- **Some model layouts remain provisional.** Qwen indexer tail layout and GLM/Qwen MTP indexer omission require backend verification. DeepSeek cross-PP source-cache sharing also depends on backend support.
- **Multimodal weight accounting varies.** Some vision-module parameter counts come from official configurations or structural estimates and may not match serialized checkpoint bytes. The UI identifies estimates where applicable.
- **Not all runtime overhead is included.** Results may exclude allocator fragmentation, compressor workspaces, temporary tensors, communication buffers, framework-reserved memory, and other runtime overhead.

## 本地运行与开发 | Local Development

本项目是纯静态 Web 页面，无需构建步骤。克隆仓库后，可直接打开 `index.html`，也可以使用任意静态文件服务器运行。

This is a static web application and does not require a build step. Clone the repository and open `index.html` directly, or serve the directory with any static file server.

```bash
git clone https://github.com/feichenchina/llm-mem-calculator.git
cd llm-mem-calculator

# Start a local HTTP server
python3 -m http.server 8765
```

然后访问：

Then open:

```text
http://localhost:8765
```

### 回归检查 | Regression Tests

修改计算逻辑后，可运行以下命令执行缓存计算回归检查：

Run the following command to execute cache-calculation regression checks after changing the calculation logic:

```bash
node tests/cache-regression.cjs
```

## 特殊模型计算说明 | Model-specific Notes

### DeepSeek V4.1 Flash

DeepSeek V4.1 Flash 的 Global Cache 由第 2、8、14、20 层持有。虽然共有 8 层执行 Indexing，但只有上述 4 层存储 Indexer K；Reindexing 会复用 K。

在 Main KV 和 Indexer K 的 Cache Precision 均选择 FP4 时，Global Storage 的单 Token 估算为：

```text
(3/2 + 1) × [(512/2 + 512/16) + (128/2 + 128/32)] = 890 bytes
```

其中 Main KV 的 Scale Group 为 16 Channels，Indexer K 的 Scale Group 为 32 Channels。总量还包括固定的 Sliding-window Storage 和可选 Draft Cache，因此不能简单按 `890 × tokens` 计算。

以上是 Packed Storage 口径，不是最小参考运行时中的 BF16 Dequantized Buffer；不包含分配器、压缩器工作区和临时缓冲区。文档中的 1/4 说法也不是跨所有精度配置都成立的总量比例。

参考资料 / References：

- [DeepSeek V4.1 Flash 官方实现 / Official implementation](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/model.py)
- [DeepSeek V4.1 Flash 官方模型卡 / Official model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/README.md)

### 多模态模型 | Multimodal Models

对于多模态 Checkpoint，权重/部署页面会在官方配置提供相关定义时，将辅助视觉编码器纳入估算。DeepSeek V4 Flash Vision Exp 使用官方参考实现中的参数化配置；Kimi K2.7 Code 使用 Moonshot 公布的 400M Vision Encoder 参数量。

GLM-5.3-Flash 和 Qwen3.8 的视觉模块总量是根据官方 Vision Config 得出的结构估算，页面会将其标记为估算值，应作为规划参考，而不是序列化 Checkpoint 的精确字节数。Qwen AgentWorld 按纯语言模型权重处理，因为其官方模型卡说明 Checkpoint 仅包含语言模型权重，尽管架构中定义了视觉组件。

For multimodal checkpoints, the weight/deployment pages include the auxiliary vision encoder when the official configuration exposes it. DeepSeek V4 Flash Vision Exp follows the parameterization in the official reference implementation; Kimi K2.7 Code uses Moonshot's published 400M Vision Encoder count.

Vision totals for GLM-5.3-Flash and Qwen3.8 are structural estimates derived from official vision configurations. They are marked as estimates in the UI and should be treated as planning figures, not exact serialized-checkpoint byte counts. Qwen AgentWorld is treated as language-model-only because its official model card states that the checkpoint contains only language-model weights, even though the architecture defines visual components.

## 许可证 | License

本项目采用 MIT License。详见 [LICENSE](./LICENSE)。

This project is licensed under the MIT License. See [LICENSE](./LICENSE).
