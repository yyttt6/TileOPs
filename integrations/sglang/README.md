# Ascend SGLang with TileOPs

[中文代码讲解与双卡复现步骤](../../docs/ascend950/qwen-sglang.md) · [Optional profiler compatibility patch for torch_npu 2.13](patches/torch-npu-2.13.patch)

This example targets dense, local BF16 Qwen3-0.6B and Qwen2.5-72B-Instruct checkpoints on a peer-accessible pair of Ascend 950DT NPUs. The full 72B checkpoint exceeds the memory of one 96 GiB card.

## Entry point

Use an Ascend TileOPs environment with the Ascend fork of SGLang, its NPU kernel package, and a working Triton Ascend installation. Tested sources include Ascend/ascend-sglang at `f30df72`, sgl-project/sgl-kernel-npu at `8c33bc1`, and TileLang 0.1.15. With torch_npu 2.13 the SGLang profiler import must use the new location of `_apply_patches` if the old export is absent.

Run the following from the repository root in a process with two reserved devices visible as 0 and 1. Follow the machine's reservation protocol.

```bash
export PYTHONPATH="$PWD/src:$PWD/integrations/sglang/src:$PYTHONPATH"
python tests/ascend/communication/peer_roundtrip.py
python tests/ascend/gemm/linear_check.py
python examples/ascend/qwen/generate.py "$QWEN3" --logits /tmp/qwen3.pt
python integrations/sglang/generate.py "$QWEN3"
python integrations/sglang/generate.py "$QWEN72" --chat --prompt '请只回答法国的首都。' --tokens 16
```

The launcher sets `SGLANG_EXTERNAL_MODEL_PACKAGE=tileops_sglang.models` before importing SGLang. Alternatively install this directory as an editable Python package and set the variable in the worker environment. Use this registration only for the two supported architectures in the dedicated process. Check the scheduler log for `TileOPs ... loaded`, `TileOPs EXTEND` and `TileOPs DECODE`.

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
