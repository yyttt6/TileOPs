# Ascend SGLang with TileOPs

[中文代码讲解与双卡复现步骤](../../docs/ascend950/qwen-sglang.md)

This example targets dense, local BF16 Qwen3-0.6B and Qwen2.5-72B-Instruct checkpoints on a peer-accessible pair of Ascend 950DT NPUs. The full 72B checkpoint exceeds the memory of one 96 GiB card.

## Entry point

Use the [upstream SGLang v1.0.1 NPU installation](https://github.com/sgl-project/sglang/blob/v1.0.1/docs/docs/hardware-platforms/ascend-npus/getting-started/installation.mdx)
with the Ascend version of TileOPs installed. Use separate Python environments for CUDA and Ascend. The plugins share their entry point and package names.

Install this directory from the repository root. Setting PYTHONPATH alone does not create entry point metadata.

```bash
python -m pip install --no-deps -e integrations/sglang
unset SGLANG_EXTERNAL_MODEL_PACKAGE SGLANG_PLUGINS
```

The `sglang.srt.plugins` entry point invokes `tileops_sglang:register`. It replaces the two Qwen architectures and rejects incompatible requests via a tokenizer hook. Set `SGLANG_PLUGINS=none` before starting a fresh process to disable plugins.

Run in a process with two reserved devices visible as 0 and 1. Follow the machine's reservation protocol. Set QWEN3 and QWEN72 to local checkpoint directories.

```bash
python -m pytest -q integrations/sglang/tests/test_register.py
python tests/ascend/communication/peer_roundtrip.py
python tests/ascend/gemm/linear_check.py
python examples/ascend/qwen/generate.py "$QWEN3" --logits /tmp/qwen3.pt
python integrations/sglang/generate.py "$QWEN3"
```

Start a local HTTP server for the 72B checkpoint.

```bash
sglang serve --model-path "$QWEN72" --host 127.0.0.1 --port 30000 \
  --device npu --dtype bfloat16 --load-format safetensors \
  --context-length 512 --max-total-tokens 1024 --max-running-requests 1 \
  --chunked-prefill-size -1 --max-prefill-tokens 512 --disable-radix-cache \
  --disable-prefill-cuda-graph --disable-decode-cuda-graph \
  --disable-overlap-schedule --sampling-backend pytorch --skip-server-warmup
```

Check the scheduler log for `TileOPs ... loaded`, `TileOPs EXTEND` and `TileOPs DECODE`. An HTTP response alone does not establish which model class ran.

SGLang handles tokenization, scheduling, checkpoint iteration, greedy sampling and detokenization. Its external model consumes a ForwardBatch and returns LogitsProcessorOutput. One worker owns both devices. SGLang's TP and PP sizes stay at 1. The model splits layers into two serial stages and maintains a private contiguous KV cache on each device. Batches, prefix reuse, chunking, quantization, sliding windows, graph capture and overlapping requests are outside this example. A new prefill starts at position zero. Limit the sum of prompt and requested tokens to 512. This implementation does not overlap the stages.

## Device path

* NPU 0 embeds the token IDs and runs the first half of the decoder. NPU 1 runs the remaining layers and final RMSNorm. Only the last hidden vector returns to NPU 0 for the vocabulary projection.
* Each transfer uses a source-side TileLang copy into mapped HBM followed by a receiver-side TileLang copy from the peer mapping. ACL peer access and VMM allocate and map memory. Stream synchronizations enforce producer and buffer lifetimes. Payloads are contiguous BF16 with element counts divisible by 1024. Missing peer access and failed launches raise errors. No CPU payload, PyTorch collective or baseline copy path is available.
* The projection kernel reuses the TileOPs L1 NT schedule for variable M. It stores FP32 for the vocabulary and before QKV bias addition. Other model kernels include embedding, RMSNorm, causal GQA with RoPE, SiLU-and-multiply, and Add. PyTorch handles local cache writes, shape and dtype operations, concatenation, and construction of the RoPE tables.
* Each generated token incurs two directed messages. For a prompt of P tokens and G outputs the total is `2 * hidden_size * (P + 2 * G - 1)` bytes. Counts measure the inter-device payload once. A host round trip in the unit test reads the results only after both kernels finish.

## Numerical checks

The standalone example optionally saves logits for the emitted tokens. Run the independent Transformers check on CPU with matching arguments after inference. It teacher-forces exactly the same prefixes and asserts both top-1 agreement and cosine above 0.99. Close scores may swap after BF16 rounding. Inspect the printed scores on a strict top-1 failure.

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python examples/ascend/qwen/check_reference.py "$QWEN3" /tmp/qwen3.pt --dtype float32
```

Use `--prompt` and `--chat` consistently between generation and validation. The comparison is separate from the inference code. On the default Qwen3-0.6B prompt, the FP32 reference and the pipeline agreed at 7 of 8 positions, so the strict check above raises. See the walkthrough for a passing prompt and the exact discrepancy.
