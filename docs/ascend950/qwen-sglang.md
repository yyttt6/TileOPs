# Ascend Qwen 如何复用 SGLang 主仓的 KV 池及 logits 处理

先读 [NV TileOPs 的对接方式](nv-tileops-sglang.md)。本实现沿用上游 SGLang v1.0.1 的插件入口、ForwardBatch、KV 池和 LogitsProcessor。旧版 `QwenPipeline` 已移除。模型层不再维护当前请求长度，也不再分配或保存跨步 KV 张量。

## 一次 forward 的边界

| 源码 | 负责的操作 |
|---|---|
| [register](../../integrations/sglang/src/tileops_sglang/__init__.py) | 严格注册 Qwen2 和 Qwen3，提前拒绝输入嵌入和双向前缀 |
| [SGLang 模型](../../integrations/sglang/src/tileops_sglang/models/qwen.py) | 检查参数、转交权重迭代器、调用解码器，将全部隐藏状态交给 SGLang 的 LogitsProcessor |
| [dense_step](../../integrations/sglang/src/tileops_sglang/batch.py) | 从本次 ForwardBatch 和框架池构造一个 Step 和每层的 AttentionState |
| [Step 和 AttentionState](../../src/tileops/models/_components/step.py) | 描述当步位置、长度和缓存行。新 K/V 写到 out_cache_loc，再按 req_to_token 的有效前缀取出 |
| [QwenForCausalLM](../../src/tileops/models/qwen.py) | 权重校验和放置、Embedding、解码器各层、最终 RMSNorm，返回形状为 [T, H] 的所有行 |
| [独立示例](../../examples/ascend/qwen/generate.py) | 自建顺序槽位和 KV，调用相同的 _hidden_states，自己取最后一行做贪心采样。服务进程不走此入口 |

### KV 的生命周期

每次 forward 读取本次请求的 `seq_lens`、`positions` 和 `req_pool_indices`。在实测的 NPU 池里，每层 K/V 分别是四维的 `[页数, 128, KV 头数, 128]`。用 view 展成物理 token 行，不复制存储。SGLang 的索引已经按 token 编号，无需再乘页大小。KV 行 0 可以留给框架作填充。

每层把投影后的 K/V 用 index_copy_ 写回池，再用 index_select 按逻辑次序读出临时张量供 GQADenseFwdOp。临时张量随本层计算结束释放。K 在缓存中未旋转，因果 GQA 按有效前缀长度和本步输入行数推导位置并融合 RoPE，模型会校验位置连续。这样可以读取非连续的物理槽位。当前仍需按步聚集整个有效前缀，尚未实现直接按页访问的 NPU 注意力 kernel。

[非连续槽位测试](../../integrations/sglang/tests/test_batch.py) 让一条请求依次使用 9、3、12 行。预填充后测试主动改写框架池中的第 9 行，下一次 decode 必须读到改写值。测试还比较底层地址，排除把 KV 复制到私有区的情况。

### 投影和采样

Qwen2.5 以 FP32 加 QKV 偏置后转 BF16，Qwen3 对 Q/K 单独归一化。解码器使用 TileOPs 的 Embedding、RMSNorm、Add、GQA、SiLUAndMul 和 [L1 NT 线性投影](../../src/tileops/_kernels/ascend/gemm/linear.py)。本卡索引、拼接、类型转换及 RoPE 表构造使用 PyTorch。

服务路径返回所有 token 的最终归一化结果。SGLang 根据请求选择投影行，插件只替换 `_compute_lm_head` 为 TileOPs FP32 GEMM。输入 logprobs 和采样仍由框架计算。生成请求和要求输入 logprobs 的请求可以共用同一个模型实例。

## 为什么将部分 MLP 放到第二张卡

NV 示例只使用单卡。这里也只启动一个 SGLang worker，TP、PP、DP 均为 1。这个 worker 的 KV 池位于主卡。为了保持所有注意力直接读写该池，同时容纳单卡放不下的 72B 权重，指定最后 R 层的 MLP 在第二张卡执行。R 来自 `TILEOPS_REMOTE_MLP_LAYERS`，默认 0。这个开关只影响模型放置，单卡与双卡复用同一个 SGLang 适配器。

```text
NPU 0    RMSNorm → QKV → 更新及读出 SGLang KV → GQA → 投影 + 残差 → RMSNorm
                                                                      │
                                           后 R 层的 [T,H] BF16 激活 ↓
NPU 1                                      gate / up → SwiGLU → down
                                                                      │
NPU 0    进入下一层 ← 残差相加 ←────────────────────── [T,H] BF16 返回
```

72B 有 80 层。R=50 时，主卡保留所有注意力、归一化、前 30 层 MLP、词嵌入和词表投影。第二张卡仅持有第 30–79 层的 gate、up 和 down 投影。编号从 0 开始。SGLang 提供 CPU BF16 权重迭代器，模型按名称把权重直接放到对应卡。主卡和第二张卡分别占用 72,746,090,496 和 72,666,316,800 字节，合计 145,412,407,296 字节。这里仅统计权重。

[PeerChannel](../../src/tileops/_kernels/ascend/peer.py) 使用 ACL VMM 映射源卡 HBM。源卡 TileLang kernel 将数据写入映射区，目标卡 TileLang kernel 用 T.copy 从映射区读出。映射决定远端位置，T.copy 自身没有 rank 参数。每个方向在映射的生命周期内复用源、目的视图。主机负责流同步，激活不经过 CPU、HCCL 或 PyTorch 跨卡复制。

每个远端 MLP 同步往返一次。设输入长度 P、输出 token 数 G、隐藏宽度 H。一次请求需要 `2 × R × G` 次单向消息，BF16 载荷合计 `4 × R × H × (P + G − 1)` 字节。72B 的 43 输入、13 输出会产生 1,300 次消息、90,112,000 字节。旧版按两段切层只需 26 次、1,114,112 字节。代价显著，当前方案优先验证框架缓存所有权和多卡可行性，无吞吐优化结论。

## 2026-12-28 实机记录

同一个 `sglang serve` 实例顺序处理两次相同的中文请求，第二次启用 `return_logprob`，从位置 0 开始。使用本地 72B Instruct 的聊天模板和贪心采样。两次 `POST /generate` 都返回 HTTP 200。

> 请用一句中文回答，法国和日本的首都分别是什么？
>
> 法国的首都是巴黎，日本的首都是东京。

| 检查项 | 实测结果 |
|---|---|
| 注册模型和缓存 | Qwen2ForCausalLM，NPUMHATokenToKVPool，80 层，每页 128 行 |
| 每次 EXTEND | 43 个输入 token，返回 [43, 8192] |
| 每次后续 DECODE | 12 步，每步 [1, 8192]，有效长度由 44 增至 55 |
| 每次生成结果 | 与改造前已保存的双卡直接推理和 SGLang 基线逐个一致，13/13，含 EOS |
| 第二次 logprobs | 43 条输入记录，首项为空，其余 42 个值及 13 个输出值均有限，输出 ID 逐项一致 |
| 两次合计 | 2,600 次 TileLang 单向传输，180,224,000 字节 |
| 运行回执 | 观察到设备 0、1，推理退出码 0，未检测到冲突。部分进程句柄观测中断，guard 返回 78，仅作功能验证 |

首轮小模型复测中，反复用 set_ 为映射地址创建临时视图时发生过进程崩溃。改为按通道保存固定视图后完成上述 72B 两轮。这里的数值对照使用先前记录的 token，没有重新运行 72B Transformers 参考，也没有在 NVIDIA 卡上执行。

### 补测范围

- 0.6B 首次请求与旧基线 8/8 一致。上述视图修复后的 0.6B 重放、1,500 次额外通信往返、独立示例及单卡 Engine 补测因设备监控无法完整读取进程句柄，未获预约。该次失败发生在补测程序启动前。
- 注册及模拟缓存池的 8 项 pytest 已通过。新增的 11 种服务参数拒绝条件单独检查通过，扩展后的整套 pytest 尚未重跑。CPU 侧还对 1、5、43、127、128、129、256、511 个 token 的随机非连续槽位做了写入和追加读取检查，未发现跨页次序错误。这些检查只覆盖索引逻辑。

### 用 HTTP 复核 72B

按 [README](../../integrations/sglang/README.md) 启动 72B 服务，然后在同一主机运行以下客户端。模板来自本地模型目录。生成结果含 EOS，文本中不显示这个 token。

```python
import math
import os

import requests
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(os.environ["QWEN72"], local_files_only=True)
prompt = tok.apply_chat_template(
    [{"role": "user", "content": "请用一句中文回答，法国和日本的首都分别是什么？"}],
    tokenize=False, add_generation_prompt=True,
)
expected = [104328, 9370, 59975, 100132, 106004, 3837, 101059, 9370, 59975, 100132, 107513, 1773, 151645]
body = {"text": prompt, "sampling_params": {"temperature": 0, "max_new_tokens": 32}}
with requests.Session() as session:
    session.trust_env = False
    for extra in [{}, {"return_logprob": True, "logprob_start_len": 0}]:
        r = session.post("http://127.0.0.1:30000/generate", json=body | extra, timeout=600)
        r.raise_for_status()
        result = r.json()
        assert result["output_ids"] == expected
        print(result["text"])
meta = result["meta_info"]
inputs, outputs = meta["input_token_logprobs"], meta["output_token_logprobs"]
assert len(inputs) == 43 and [item[1] for item in outputs] == expected
assert all(math.isfinite(item[0]) for item in inputs[1:] + outputs)
```

## 安装与独立对照

实测环境为两张 Ascend 950DT、Python 3.12、torch 2.13.0、torch_npu 2.13.0rc1、
TileLang 0.1.15 的 `tilelang.ascend.language`、Transformers 5.19.0、
[SGLang 主仓 v1.0.1](https://github.com/sgl-project/sglang/tree/v1.0.1)
和 [sgl-kernel-npu](https://github.com/sgl-project/sgl-kernel-npu/tree/8c33bc104e1e668074ff2cb22a135cb1cd85a032)。
环境还需可用的 CANN、Triton Ascend 及 SGLang 依赖。这里沿用仓库的 TileLang 版本锁定，没有使用独立的 tilelang-ascend 包。

在安装了该版本主仓 NPU 运行环境和 Ascend TileOPs 的独立环境中，从仓库根目录安装[插件](../../integrations/sglang/README.md)。主仓已提供 torch_npu profiler 兼容逻辑。使用 Python 包安装才能发现插件入口。

```bash
python -m pip install --no-deps -e integrations/sglang
unset SGLANG_EXTERNAL_MODEL_PACKAGE SGLANG_PLUGINS
```

### 双卡执行

按所在机器的预约规则取得两张卡，进程内设备编号为 0 和 1。先设置 `QWEN72` 指向包含配置、分词器和全部 safetensors 的本地目录。以下命令使用 Bash。

```bash
export TILEOPS_REMOTE_MLP_LAYERS=50
python tests/ascend/communication/peer_roundtrip.py
python tests/ascend/gemm/linear_check.py

out=$(mktemp -d)
echo "$out"
args=("$QWEN72" --chat --prompt '请用一句中文回答，法国和日本的首都分别是什么？' --tokens 32)
python -u integrations/sglang/generate.py "${args[@]}" > "$out/engine.log" 2>&1
python -u examples/ascend/qwen/generate.py "${args[@]}" --logits "$out/logits.pt" > "$out/direct.log" 2>&1
```

在 `engine.log` 中检查 `TileOPs Qwen2ForCausalLM loaded`、一次 `TileOPs EXTEND` 和 12 次 `TileOPs DECODE`。若只看到了文本，没有看到插件日志，应先检查外部模型注册和 Python 搜索路径。以下检查逐项比较 token ID，包含解码文本中看不到的结束符。

```bash
python - "$out" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
engine = (out / "engine.log").read_text().splitlines()
direct = (out / "direct.log").read_text().splitlines()
response = json.loads(next(line[7:] for line in engine if line.startswith("RESULT ")))
run = json.loads(next(line for line in direct if line.startswith('{"prompt":')))
assert response["output_ids"] == run["ids"]
assert any("TileOPs Qwen2ForCausalLM loaded" in line for line in engine)
assert sum("TileOPs EXTEND " in line for line in engine) == 1
assert sum("TileOPs DECODE " in line for line in engine) == len(run["ids"]) - 1
print(response["text"], run["ids"], run["stats"])
PY
```

### 独立数值对照

两个入口共用 `QwenForCausalLM`，两者一致只能验证接入前后的行为。为了检查模型计算本身，[参考脚本](../../examples/ascend/qwen/check_reference.py)在 CPU 上使用 Transformers 的 eager 注意力和相同的生成前缀，逐位置比较 logits。运行 72B 参考需要足够的主机内存，仅 BF16 权重就占约 135.43 GiB。

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 \
  python examples/ascend/qwen/check_reference.py "$QWEN72" "$out/logits.pt" \
  --chat --prompt '请用一句中文回答，法国和日本的首都分别是什么？' --dtype bfloat16
```

迁移前的独立数值基线使用 Transformers 5.3.0 和同一套 TileOPs 模型权重。原始 72B 输出为“法国的首都是巴黎，日本的首都是东京。”，最后一个 ID 为 151645。下表按相同前缀比较首选 token。脚本同时要求所有首选 token 相同且逐位置余弦相似度均高于 0.99。

| 模型与输入 | HF 精度 | 首选 token 一致 | 最低余弦相似度 |
|---|---|---:|---:|
| Qwen2.5-72B-Instruct，上述中文对话 | BF16 | 13/13 | 0.998867 |
| Qwen3-0.6B，`1, 2, 3, 4, 5,`，8 个输出 token | FP32 | 8/8 | 0.999852 |
| Qwen3-0.6B，`The capital of France is`，8 个输出 token | FP32 | 7/8 | 0.999726 |

最后一例的严格断言失败。第 6 个位置 HF 选择 15344，双卡模型选择 9625，两者的前两名互换。小模型两例都没有使用聊天模板。这些样例用于检查执行路径和数值差异，尚未覆盖长上下文、多请求并发、吞吐或完整精度评测。
