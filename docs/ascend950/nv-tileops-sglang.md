# NV TileOPs 如何接入 SGLang 主仓

本次阅读固定在 [tile-ai/TileOPs 的 ad777db](https://github.com/tile-ai/TileOPs/tree/ad777db3de305bb13f91c7335c902b9cc705d063/integrations/sglang) 和 [sgl-project/sglang v1.0.1](https://github.com/sgl-project/sglang/tree/v1.0.1)。以下描述基于源码，未在 NVIDIA 硬件复跑。范围只覆盖 SGLang 插件。模型库中有其他模型，插件只注册 Qwen3.8-27B 的纯文本路径，HF 架构名为 `Qwen3_5ForConditionalGeneration`。

## 一次请求的调用链

```text
sglang serve / Engine
  ├─ load_plugins → tileops_sglang.register → ModelRegistry + 请求校验
  ├─ SGLang checkpoint iterator → adapter.load_weights → model.load_weights
  └─ scheduler → ForwardBatch → adapter.forward
       ├─ hybrid_step(batch, layer_types, cos_sin) → Step + 每层状态
       ├─ model._hidden_states(input_ids, step, states) → [T, hidden_size]
       └─ SGLang LogitsProcessor.forward
            ├─ 选择需要投影的行 → _compute_lm_head → TileOPs FP32 GEMM
            └─ LogitsProcessorOutput → SGLang sampler → 下一个 token
```

## 1. 安装与注册

[pyproject.toml](https://github.com/tile-ai/TileOPs/blob/ad777db3de305bb13f91c7335c902b9cc705d063/integrations/sglang/pyproject.toml) 把插件作为单独的 Python 包安装。仅把源码放进 PYTHONPATH 不会创建入口元数据。

```toml
[project.entry-points."sglang.srt.plugins"]
tileops = "tileops_sglang:register"
```

[register](https://github.com/tile-ai/TileOPs/blob/ad777db3de305bb13f91c7335c902b9cc705d063/integrations/sglang/src/tileops_sglang/__init__.py) 要求 SGLang 精确为 1.0.1。它调用 `ModelRegistry.register("tileops_sglang.models", overwrite=True, strict=True)`，由 SGLang 发现模块中的 `EntryClass`，覆盖同名架构。注册失败或版本不符时抛出 SystemExit，避免普通异常被插件加载器捕获后继续使用原生模型。TokenizerManager 的 BEFORE 钩子只对目标架构拒绝 input embeddings 和双向前缀。新进程中可用 `SGLANG_PLUGINS=none` 做原生对照。

[模型适配器](https://github.com/tile-ai/TileOPs/blob/ad777db3de305bb13f91c7335c902b9cc705d063/integrations/sglang/src/tileops_sglang/models/qwen3_5.py) 是 nn.Module，检查服务参数，读取原始 HF 配置以避开字段改名，构造 TileOPs 文本模型和 LogitsProcessor 子类。SGLang 读取 checkpoint 并提供具名张量迭代器。模型负责校验、权重名映射、布局和放置。插件只转交这个迭代器。

## 2. 由谁持有缓存

[batch.py](https://github.com/tile-ai/TileOPs/blob/ad777db3de305bb13f91c7335c902b9cc705d063/integrations/sglang/src/tileops_sglang/batch.py) 隔离框架类型。每次 forward 重新构造轻量的索引描述和状态视图。请求和物理槽位的生命周期均由 SGLang 管理。

| 数据来源 | TileOPs 用法 |
|---|---|
| forward_mode、positions、seq_lens | 区分 EXTEND / DECODE，描述位置和含本次输入的有效长度。NV 文本位置按三轴复制 |
| extend_start_loc 或 decode 批大小 | 构造 cu_seqlens，标记每条请求的 token 边界 |
| req_to_token[req_pool_indices] | 从逻辑 token 位置定位物理行。NV 要求 page_size=1 |
| out_cache_loc | 本次新 K/V 的写入槽位，不能假定从 0 开始或物理连续 |
| get_key_buffer / get_value_buffer | 全注意力层直接引用框架池，增加大小为 1 的页内维度 |
| mamba_pool、get_mamba_indices、extend_prefix_lens | 线性注意力层的卷积、递归状态和是否延续前缀。纯 GQA 模型无需这些字段 |

举例，某次请求的物理行依次为 9、3、17，decode 的新槽位是 17。写到 17 后，注意力必须按 9、3、17 读取。直接截取物理行 0 到 2 会拿到错误的上下文。分配、寻址和注意力计算是三个独立职责。

## 3. 独立运行与接入框架的分界

[HybridDecoder](https://github.com/tile-ai/TileOPs/blob/ad777db3de305bb13f91c7335c902b9cc705d063/src/tileops/models/_components/hybrid_decoder.py) 提供同一份 `_hidden_states(ids, step, states)`。独立模式走 [CausalLM](https://github.com/tile-ai/TileOPs/blob/ad777db3de305bb13f91c7335c902b9cc705d063/src/tileops/models/_causal_lm.py) 的位置跟踪和 `_request_states`，按需分配自有缓存。服务模式跳过这套独立请求管理，直接传入框架状态。模型不导入 SGLang。

服务模式返回本步所有 token 经最终归一化的隐藏状态。插件将 LM head 权重交给框架的 [LogitsProcessor](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/layers/logits_processor.py)，仅重写 `_compute_lm_head`，并尊重调用方的 out 缓冲区。提前取最后一行会使框架无法按 ForwardBatch 选行，例如计算输入 logprobs。

## 4. 对 Ascend 的约束与验收

- 保持同一主仓、插件入口、严格注册、请求校验、权重迭代、Step 和每层状态、隐藏状态和 logits 的职责边界。两个安装包同名，分别装在 CUDA 和 NPU 环境中，不能在一个 Python 环境重复安装来实现自动分派。
- NV 的[服务示例](https://github.com/tile-ai/TileOPs/blob/ad777db3de305bb13f91c7335c902b9cc705d063/integrations/sglang/README.md) 限 TP=PP=1、单请求、禁用 radix，示例关闭分块预填充，支持特定 decode CUDA graph。没有提供跨卡执行方案。Ascend 需单独验证双卡放置、NPU 页布局和图限制。
- 纯 GQA 只需要一个位置轴和 K/V。Ascend 可以把页内行展成无复制视图，再按物理行索引读写。算子需要连续张量时仅构造本步临时输入。跨步持久数据只留在框架池中。
- 参照 NV 的 [test_register.py](https://github.com/tile-ai/TileOPs/blob/ad777db3de305bb13f91c7335c902b9cc705d063/integrations/sglang/tests/test_register.py) 和 [test_batch.py](https://github.com/tile-ai/TileOPs/blob/ad777db3de305bb13f91c7335c902b9cc705d063/integrations/sglang/tests/test_batch.py)，检查注册、拒绝条件、非连续槽位、跨步读取和缓冲区别名。实机还需核对插件日志、真实池类型、逐 token 输出和跨卡载荷。
