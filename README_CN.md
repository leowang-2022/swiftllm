# SwiftLLM

*本项目仍在开发中。一些功能可能尚未实现，文档也可能不完整。*

一个面向研究用途的、体积小但功能强大的 LLM 推理系统。

在仅约 2k 行代码（约为 vLLM 的 2%）的前提下，达到与 vLLM 等价的性能。代码主要使用 Python 和 OpenAI Triton（用于编写 CUDA 内核的 DSL）实现。

## 为什么选择 SwiftLLM

目前有很多开源 LLM 服务框架，包括 [HuggingFace Transformers](https://github.com/huggingface/transformers)、[vLLM](https://github.com/vllm-project/vllm)、[LightLLM](https://github.com/ModelTC/lightllm)、[DistServe](https://github.com/LLMServe/DistServe) 以及 [DeepSpeed-MII](https://github.com/microsoft/DeepSpeed-MII)。为什么还要做 SwiftLLM？

原因在于：上述框架更偏向**生产（production）**，而不是**研究（research）**。它们往往包含大量特性，例如 100+ 模型支持、各种硬件支持、LoRA、量化、多模态、前缀缓存、beam search 等等。作为一个面向生产的一体化方案，它们的代码库非常庞大且复杂（例如 vLLM 有 100k+ 行代码），难以理解、修改和调试；同时它们也承载了大量历史决策成本，使得研究者很难直接拿来用、改到自己想要的方向。

SwiftLLM 的设计目标是：一个面向**研究用途**的“轻量但强大”的 LLM 推理系统。所谓“轻量（Tiny）”，是指只保留对研究至关重要的功能；所谓“强大（Powerful）”，是指不以牺牲性能为代价；最后，“swift”意味着它更容易理解、修改与扩展。它在支持（见下方列表）基础能力的同时，仍能实现接近 vLLM 的性能。并且由于代码量少于**2k 行**（约为 vLLM 的 2%）、用 Python 和 Triton 编写，你可以更轻松地阅读、修改、调试、测试和扩展它，也更容易将你的新想法无缝集成进去。

## 功能列表

目前 SwiftLLM 支持以下功能：

- 迭代式调度与选择性批处理（提出于 [Orca](https://www.usenix.org/conference/osdi22/presentation/yu)）
- PagedAttention（提出于 [vLLM](https://github.com/vllm-project/vllm)、论文见 [2309.06180](https://arxiv.org/abs/2309.06180)）
- LLaMA / LLaMA2 / LLaMA3 模型及其变体（[模型链接](https://llama.meta.com/)）
- 在填充（prefill）与解码（decoding）阶段进行“抢占/搭车式（piggybacking）”计算（提出于 [SARATHI](https://arxiv.org/abs/2308.16369)）
- FlashAttention（提出于 [FlashAttention](https://arxiv.org/abs/2205.14135) 与 [FlashAttention-2](https://arxiv.org/abs/2307.08691)）
- Paged Attention v2（也被称为 Flash-Decoding，提出于 [这里](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)）

我们计划在未来增加以下支持：

- 张量并行（Tensor Parallelism）与流水线并行（Pipeline Parallelism）

为了保持代码库足够小，我们不会支持以下特性。如果你希望在自己的研究项目中使用它们，可能需要自行实现：

- 量化（Quantization）
- LoRA
- 多模态（Multimodal）
- 不遵循 LLaMA 架构的模型
- 除贪心采样（Greedy Sampling）之外的采样方法
- NVIDIA GPU 之外的硬件支持（但只要 OpenAI Triton 支持其他硬件，迁移应该是相对直接的）

请记住：SwiftLLM 并不是一个全功能的生产级一体化解决方案。建议你把它当作一个“研究基础设施（foundation）”，并在你的研究项目中可能需要自行实现一些你想要的功能。我们鼓励你，亲爱的研究者：阅读代码、理解它、修改它、并扩展它以满足你的研究需求。

## 架构

SwiftLLM 的架构可分为两大部分：*控制平面（control plane）* 和 *数据平面（data plane）*。

简而言之，控制平面负责决定“要计算什么”或“如何调度”；数据平面负责决定“如何计算”或“如何实现”，并执行具体的计算。它们采用 master-worker（主从）模式协作：控制平面像 master，负责高层调度与协调，并向数据平面下发任务；数据平面像 worker，负责低层计算。

控制平面的代码位于 `swiftllm/server` 目录下，包括诸如 `Engine`、`Scheduler`、API 服务器以及 `TokenizationEngine` 等组件。

数据平面的代码位于 `swiftllm/worker` 目录下，包括计算图描述（在 `swiftllm/worker/model.py`）、模型各层的实现（在 `swiftllm/layers`）、以及 OpenAI Triton 内核（你可以把这些 kernel 想象成在 GPU 上执行的“函数”）（在 `swiftllm/kernels`）。

以一个简单的 API 服务器示例（位于 `swiftllm/server/api_server.py`）为例：

- 启动时，会使用 `EngineConfig` 创建一个 `Engine`。
- 随后通过 `Engine.initialize` 初始化 engine：创建 `Scheduler`、`TokenizationEngine`，并初始化一组（当前仅一个，因为尚未支持张量并行）worker。接着 engine 会命令 worker 执行 `profile_num_blocks` 来计算 GPU block 的数量，然后 engine 再命令所有 worker 分配 KV cache 和 KV swap。
- 最后，通过 `Engine.start_all_event_loops` 启动事件循环。在循环的每一步中，engine 会向 scheduler 查询下一步要计算的一批请求，命令 worker 执行 swap in/out，然后将这一批请求发送给 worker 进行计算。
- API 服务器会监听用户请求，并与 engine 交互以完成请求。

目前控制平面（`Engine`）和数据平面（`LlamaModel`）运行在同一台节点上。等到实现 Tensor Parallelism / Pipeline Parallelism 后，数据平面可能会分布到多台节点。

## 如何使用

我们提供两种使用方式：同时使用控制平面与数据平面，或者仅使用数据平面。

如果你的想法足够简单，并且可以很自然地集成到现有控制平面中，你可以同时使用控制平面与数据平面。

如果你的想法足够“优雅”且不适合直接融入现有控制平面，你也可以只使用数据平面，并自己实现一个新的控制平面。

## 构建与运行

首先设置环境：

- 你可以从一个干净的 conda 环境开始，要求 Python >= 3.9；或者使用已有环境。不要忘记在使用 conda 环境时先激活它。
- 安装 PyTorch：注意根据你的硬件选择正确的版本。
- 通过 `pip install packaging` 安装 `packaging`。

接着是安装步骤：

- 使用 `git clone https://github.com/interestingLSY/swiftLLM.git` 克隆仓库。
- `cd` 进入仓库目录（`cd swiftLLM`），然后通过 `pip install -r requirements.txt` 安装其它依赖。
- PyTorch 可能会为你安装一个较稳定版本的 OpenAI Triton。若你想使用 nightly 版本以获得更前沿的性能（但也可能遇到问题），你可以卸载稳定版并安装 nightly 版本。
- 执行 `pip install -e .` 将 SwiftLLM 安装到你的 Python 环境中。
- 安装一些 C 语言绑定：`pip install -e csrc`。

下面给出一些示例：

- 当前 SwiftLLM 不支持从 HuggingFace 自动下载权重。你需要先自行克隆或下载模型权重。`.bin` 和 `.safetensors` 两种格式都支持。假设你的模型权重位于 `/data/to/weight/`。
- 对于离线推理示例，你可以尝试 `python3 examples/offline.py --model-path /data/to/weight`。该示例只使用数据平面，是尝试“仅使用数据平面”的一个良好起点。
- 对于在线服务示例（使用 `Engine`），你可以尝试 `python3 examples/online.py --model-path /data/to/weight`。如果你希望同时使用控制平面与数据平面，这是一个很好的示例。
- 如果你想看更复杂的用法，可以参考 `swiftllm/server/api_server.py`。它会启动一个 API 服务器，并提供一个 vLLM 风格的在线服务接口。

## 性能

尽管 SwiftLLM 体积很小，但并没有在性能上做妥协。我们在多个场景下评估了 SwiftLLM，并展示它能够实现与 vLLM 等价的性能，甚至在某些情况下更好。

### 单次前向计算

第一个场景是“单次前向计算（a single forward operation）”：我们把模型输入一批数据，然后只生成一个输出 token（等价于一次 forward 操作）。这也是 LLM 推理的基础操作（无论在线还是离线），因此其性能非常关键。

这里使用的是 LLaMA-3 7B 模型，在 NVIDIA A100 80G PCIE 或 RTX 4090 GPU 上以 FP16 精度进行测试。结果如下（越小越好）：

![offline-llama-3-7b-a100](https://raw.githubusercontent.com/interestingLSY/swiftLLM/master/docs/assets/offline-llama-3-7b-a100.png)

![offline-llama-3-7b-4090](https://raw.githubusercontent.com/interestingLSY/swiftLLM/master/docs/assets/offline-llama-3-7b-4090.png)

可以看出，在相同设置下，SwiftLLM 能够达到与 vLLM 等价的性能，甚至在某些设置上超过 vLLM。

### 在线服务

第二个场景是“在线服务（online serving）”：我们启动一个 API 服务器，从真实世界数据集中采样提示词，并用泊松过程（poisson process）模拟不同的请求到达速率，让模型持续生成补全内容。结果如下（越小越好）：

![online-llama-3-7b-a100](https://raw.githubusercontent.com/interestingLSY/swiftLLM/master/docs/assets/online-llama-3-7b-a100.png)

![online-llama-3-7b-4090](https://raw.githubusercontent.com/interestingLSY/swiftLLM/master/docs/assets/online-llama-3-7b-4090.png)

可以看出：在 A100 80G PCIE 上，SwiftLLM 能够达到与 vLLM 等价的性能；而在 RTX 4090 上，SwiftLLM 显著优于 vLLM（主要原因在于我们的控制平面开销更低）。

