# TileOPs for upstream SGLang on Ascend

[How NVIDIA TileOPs integrates with SGLang](../../docs/ascend950/nv-tileops-sglang.md) · [Ascend code and validation](../../docs/ascend950/qwen-sglang.md)

This plugin replaces the dense BF16 Qwen2 and Qwen3 architectures. We exercise Qwen3-0.6B and Qwen2.5-72B-Instruct on Ascend 950DT. SGLang provides the scheduler, checkpoint iterator, KV pools, logits processing and sampler. TileOPs maps weights, computes hidden states over the supplied KV slots and runs the LM head GEMM.

## Install

Start with [upstream SGLang v1.0.1 for NPU](https://github.com/sgl-project/sglang/blob/v1.0.1/docs/docs/hardware-platforms/ascend-npus/getting-started/installation.mdx) and Ascend TileOPs. Install from the repository root in a dedicated environment. The CUDA and Ascend distributions use the same package and entry point names. Install one backend per environment.

```bash
python -m pip install --no-deps -e integrations/sglang
unset SGLANG_EXTERNAL_MODEL_PACKAGE SGLANG_PLUGINS
python -m pytest -q integrations/sglang/tests
```

The `sglang.srt.plugins` entry point calls `tileops_sglang:register`. Import paths alone do not create entry point metadata. Registration checks the SGLang version and replaces both architecture names. Set `SGLANG_PLUGINS=none` before starting a fresh process to disable plugins.

## Serve

By default the model runs on the current NPU. For two devices reserve logical 0 and 1 with peer access and set `TILEOPS_REMOTE_MLP_LAYERS` to the number of trailing feed-forward networks to run on device 1. All attention and cache buffers stay on device 0. SGLang runs one worker. The 72B weights exceed one 96 GiB card, so set the variable **before** starting the server. Follow the host's device reservation rules.

```bash
export TILEOPS_REMOTE_MLP_LAYERS=50
sglang serve --model-path "$QWEN72" --host 127.0.0.1 --port 30000 \
  --device npu --dtype bfloat16 --load-format safetensors \
  --context-length 512 --max-total-tokens 1024 --max-running-requests 1 \
  --chunked-prefill-size -1 --max-prefill-tokens 512 --disable-radix-cache \
  --disable-prefill-cuda-graph --disable-decode-cuda-graph \
  --disable-overlap-schedule --sampling-backend pytorch --skip-server-warmup
```

Look for `TileOPs Qwen2ForCausalLM loaded`, `TileOPs pool=NPUMHATokenToKVPool`, `TileOPs EXTEND` and `TileOPs DECODE`. The first request of a new length may compile kernels. For Qwen3-0.6B, use 14 remote MLPs for a two-device check or 0 for a single device.

```bash
TILEOPS_REMOTE_MLP_LAYERS=0 python integrations/sglang/generate.py "$QWEN3"
TILEOPS_REMOTE_MLP_LAYERS=14 python examples/ascend/qwen/generate.py "$QWEN3" --logits /tmp/qwen3.pt
python tests/ascend/communication/peer_roundtrip.py
python tests/ascend/gemm/linear_check.py
```

Only the standalone example allocates its own KV storage. Both callers use the same decoder. See the Chinese walkthrough for comparison to the Transformers reference and the known near-tie on the small prompt.

## Limits

One text request at a time, context up to 512 tokens, dense causal GQA with default RoPE, BF16 weights and KV, TP=PP=DP=1. Keep radix caching, chunked prefill, speculative decoding, overlap, unified memory, quantization and graphs disabled. Input embeddings and bidirectional prefixes are rejected. The peer path is synchronous and uses TileLang copies over ACL-mapped HBM. It trades more messages for a single SGLang-owned KV pool. There is no collective or host fallback.
