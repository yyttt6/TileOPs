# Dense Qwen on two Ascend 950 NPUs

One vLLM worker serves a single BF16 text request in eager mode. Use two
peer-accessible devices numbered 0 and 1 in the worker. The example keeps
attention, KV, embeddings, normalization and the output head on device 0.
The last `--remote-mlp-layers` feed-forward blocks run on device 1. Use zero
for a single-device run with a model that fits.

## Install

Start with a working Ascend stack for vLLM 0.35.0, vLLM-Ascend 0.35.0rc2
and TileLang with `tilelang.ascend.language`. Install the external
[TileOPs-Ascend backend](https://github.com/tile-ai/TileOPs-Ascend/tree/88c598be1f089794560f539fa5a48003a9380b1f)
in the same environment. From the host repository root, install both plugins
with the device dependencies already present.

```bash
python -m pip install --no-deps . ./integrations/vllm ./integrations/vllm/examples/ascend
export VLLM_PLUGINS=ascend,tileops
export VLLM_ENABLE_V1_MULTIPROCESSING=0
```

The backend supplies the device detector and operators. This example adds
lazy decoder registrations under `tileops.backends` and adapter registrations
under `tileops_vllm.adapters`. The host resolves both for the selected architecture and target,
`qwen2.ascend950` or `qwen3.ascend950`. No change to vLLM is required.

## Generate

```bash
python integrations/vllm/examples/ascend/generate.py /models/Qwen3-0.6B --remote-mlp-layers 14
python integrations/vllm/examples/ascend/generate.py /models/Qwen2.5-72B-Instruct \
    --remote-mlp-layers 50 --chat --max-tokens 13 \
    --prompt '请用一句中文回答，法国和日本的首都分别是什么？'
```

The script selects `TileOpsQwen2ForCausalLM` or `TileOpsQwen3ForCausalLM`
through `hf_overrides`. It submits the same prompt twice and checks greedy
token IDs and the second response's logprob count. Omit the architecture
override to select the checkpoint's native model on a suitable deployment.

## Execution limits

- Use TP, PP and DP of one, a context up to 512 tokens and one dense attention group.
  Disable prefix caching, quantization, speculation, LoRA and graphs.
- vLLM owns scheduling, checkpoint iteration, KV allocation and sampling.
  The adapter expands physical block numbers into token rows and writes to
  the bound BF16 NHD cache using the current slot mapping. Each attention
  layer gathers the prefix and applies RoPE inside TileOPs GQA.
- The decoder places weights during loading. Each remote MLP uses two
  blocking TileLang transfers through ACL peer mappings. This split makes
  room for the weights and provides no pipeline overlap.
- The decoder, linear projections and peer transport adapt the
  [Ascend Qwen implementation](https://github.com/yyttt6/TileOPs/tree/11d1a3af287aac998a946f4897175da7374b9df8/src/tileops).
  Keep the example wheel separate from the host and NVIDIA dependencies.
