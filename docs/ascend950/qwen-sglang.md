# 从 SGLang 到两张 Ascend 950DT 上的 Qwen 推理

这次验证要回答两个问题。SGLang 能否把预填充和解码交给同一个 TileOPs 模型？当 BF16 权重超过单卡显存时，能否在两张卡之间只传隐藏状态，仍然生成相同的 token？

在 Qwen2.5-72B-Instruct 的一次中文请求中，SGLang 和直接调用 TileOPs 得到相同的 13 个 token，包含结束符。独立的 Transformers BF16 参考在相同前缀下也选中了这 13 个 token。本文沿着这次请求解释代码。

## 建议的阅读顺序

| 先看这里 | 要核对的问题 |
|---|---|
| [SGLang 启动入口](../../integrations/sglang/generate.py) 和 [模型注册](../../integrations/sglang/src/tileops_sglang/__init__.py) | 谁决定使用 TileOPs？哪些请求会被拒绝？ |
| [QwenPipeline.step](../../src/tileops/models/qwen.py#L165) | 哪些数据跨卡？下一步 logits 在哪张卡产生？ |
| [load_weights 和单层计算](../../src/tileops/models/qwen.py#L78) | 每份权重、每层 KV 缓存归哪张卡所有？ |
| [PeerChannel](../../src/tileops/_kernels/ascend/peer.py#L68) 和 [peer_copy](../../src/tileops/_kernels/ascend/peer.py#L13) | 哪一次读触发跨卡访问？缓存何时可以复用？ |
| [linear](../../src/tileops/_kernels/ascend/gemm/linear.py) 和 [L1 调度模板](../../src/tileops/_kernels/ascend/gemm/persistent/l1_direct_tail.py) | 预填充与单 token 投影如何共用一个模板？在哪里舍入到 BF16？ |

## 1. 为什么只启动一个推理 worker

SGLang 管理请求、分词、权重迭代、采样和解码文本。一个 worker 持有两张可互访的 NPU，`QwenPipeline` 在这个进程中依次执行两段网络。SGLang 的 `tp_size` 和 `pp_size` 都设为 1。把任一参数改成 2 会触发插件的参数检查。

安装插件时，Python 包在 `sglang.srt.plugins` 组中声明入口 `tileops = tileops_sglang:register`。
SGLang 在启动时调用 [register()](../../integrations/sglang/src/tileops_sglang/__init__.py)，严格导入外部模型并覆盖同名架构。
[EntryClass](../../integrations/sglang/src/tileops_sglang/models/qwen.py) 包含 `Qwen2ForCausalLM` 和 `Qwen3ForCausalLM`。
两者共用 `_Qwen`。请求检查通过 `HookRegistry` 在进入调度器前执行。这个包会影响该环境中两个同名架构的所有实例。
使用专用环境，或在启动新进程前设置 `SGLANG_PLUGINS=none` 以禁用插件。不要另外设置 `SGLANG_EXTERNAL_MODEL_PACKAGE`。

```text
Engine.generate
  └─ SGLang scheduler
      └─ _Qwen.forward(input_ids, positions, forward_batch)
          └─ QwenPipeline.step(ids, prefill=...)
              NPU 0   Embedding → 层 0–39
                         │ BF16 [N, 8192]
                         ▼
              NPU 1   层 40–79 → 取最后一行 → RMSNorm
                         │ BF16 [1, 8192]
                         ▼
              NPU 0   LM Head → FP32 [1, 152064]
          └─ LogitsProcessorOutput(next_token_logits=...)
      └─ SGLang 贪心采样 → 下一个 token 或结束
```

上图尺寸来自 72B 模型。预填充时 N 是整个提示词长度，解码时 N 为 1。最后一层只需返回最后一个位置的向量，因为当前接口只请求下一 token 的分布。这里没有实现全序列 logprobs。

## 2. 模型状态怎么更新

### 加载与分层

`load_weights` 逐个接收 CPU 上的 BF16 张量，按权重名直接送到对应卡。它校验缺失、重复和意外的权重名。模型按层数中点切开，Qwen3-0.6B 为 14 + 14 层，Qwen2.5-72B 为 40 + 40 层。

| 72B 实测放置 | 内容 | 权重字节数 |
|---|---|---:|
| NPU 0 | Embedding、前 40 层、LM Head | 75,197,612,032 |
| NPU 1 | 后 40 层、最终 RMSNorm | 70,214,795,264 |
| 合计 | 37 个分片、963 个张量 | 145,412,407,296 |

若配置要求共享词嵌入且 checkpoint 没有独立的 `lm_head.weight`，模型直接复用嵌入权重。两者都放在第一张卡上。表中只统计权重，不包含 KV、通信缓冲区、编译缓存或框架开销。

### 预填充与解码

模型按层在所属卡上分配连续的私有 KV 缓存，形状为
`[2, max_length, num_key_value_heads, head_dim]`。SGLang 仍执行自己的调度和内存池管理，当前注意力 kernel 直接读取模型自己的缓存。

| SGLang 模式 | 本次输入 | KV 写入区间 | 注意力可读区间 |
|---|---|---|---|
| `EXTEND` | 完整提示词 P 个 token | `[0, P)` | `[0, P)`，带因果掩码 |
| 首次 `DECODE` | 预填充采样出的一个 token | `[P, P+1)` | `[0, P+1)` |
| 下一次 `DECODE` | 新采样的一个 token | `[P+1, P+2)` | `[0, P+2)` |

插件核对批大小、模式、位置数量和首个位置。模型以 `end - N : end` 写入 K/V，只读取前 `end` 个位置。新请求从 0 覆盖旧内容。整个模型只有一个有效长度，因此示例限制为单序列、单并发、连续解码，关闭前缀复用、分块预填充、图捕获和重叠调度。提示词加请求输出长度最多 512 个 token。

### 一层里用了哪些算子

1. RMSNorm 后做 Q、K、V 投影。Qwen2.5 的偏置在 FP32 下相加后转 BF16。Qwen3 对 Q、K 另外做 RMSNorm。
2. 将 K、V 写入本层缓存。`GQADenseFwdOp` 接收当前 Q、有效前缀的 K/V 和本卡的 RoPE 表，执行带旋转位置编码的因果注意力。
3. 输出投影和残差加法后，再做 RMSNorm。将 gate 与 up 投影结果拼接，交给 `SiLUAndMulFwdOp`，最后做 down 投影和第二次残差加法。

投影复用 TileOPs 的 L1 NT 模板，计算 `X[M,K] @ W[N,K].T`。编译缓存以 M、N、K 和输出精度为键。输入要求连续 BF16，K 是 128 的倍数，N 是 16 的倍数。新增的 `output_fp32` 默认关闭，偏置相加前和 LM Head 启用它。公共 GEMM 的调度表保持原样。PyTorch 负责本卡 KV 写入、张量形状与类型转换、拼接和 RoPE 表构造。

## 3. 跨卡传输发生在哪一行

先读 [PeerChannel.__call__](../../src/tileops/_kernels/ascend/peer.py#L107)。一次逻辑发送会在两张卡上各启动一次同一个 TileLang kernel。

```text
源卡输入 → 源卡 UB → 源卡映射 HBM ──远端读──→ 目标卡 UB → 目标卡输出
         └─ 第一次 kernel ─┘             └─ 第二次 kernel ─┘
```

- 建立通道时，ACL 检查目标卡能否访问源卡，启用 peer access，并把源卡物理 HBM 映射到进程虚拟地址空间。`aclrtMemSetAccess` 授予目标卡访问权限。
- 第一次调用把输入写进这块 HBM。源卡流同步完成后，目标卡才开始读取。
- 第二次调用的源参数是 `self._view(self.dst, n)`。这个非拥有视图仍指向源卡的物理 HBM。目标卡执行 `T.copy(src[…], buf)` 时产生跨卡读取。`T.copy` 描述内存搬运，远端位置由映射决定。
- 目标卡流同步完成后才允许复用该缓冲区。Host 负责发起和等待，激活值始终在设备上。两个方向各自拥有通道。没有调用 HCCL 集合通信、CPU 中转或 PyTorch 跨卡复制。

这条路径要求同一进程内的两张卡支持 P2P，消息为连续 BF16 且元素数是 1024 的正整数倍。映射失败会报错。实现依赖 CANN 的 ctypes 结构布局和 PyTorch 的内部存储接口，升级运行时时应先重跑往返测试。独立入口在 `finally` 中调用 `close()`。插件当前依赖 worker 退出回收资源，长期驻留进程内的反复卸载和重载尚未验证。

### 如何核对传输计数

设 P 为提示词长度，G 为生成 token 数，H 为隐藏维度。预填充已经产出第一个 token，因此解码次数为 G − 1。预填充传 P 行并返回 1 行，每步解码各传 1 行。每个 BF16 元素占 2 字节。

```text
peer_calls = 2 × G
peer_bytes = 2 × H × (P + 2 × G − 1)
```

本次 P = 43、G = 13、H = 8192，得到 26 次消息、1,114,112 字节。每卡执行 40 × 13 = 520 个解码器层。计数只包含逻辑消息载荷，未计入卡内搬运或链路协议开销。

## 4. 如何复现与判读结果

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

两个入口共用 `QwenPipeline`，两者一致只能验证接入前后的行为。为了检查模型计算本身，[参考脚本](../../examples/ascend/qwen/check_reference.py)在 CPU 上使用 Transformers 的 eager 注意力和相同的生成前缀，逐位置比较 logits。运行 72B 参考需要足够的主机内存，仅 BF16 权重就占约 135.43 GiB。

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
