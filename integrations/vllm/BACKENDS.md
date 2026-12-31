# Serving a backend model in vLLM

The example uses the dense Qwen3.8-27B text decoder. The two packages agree on
the TileOPs key `("qwen3_8", "ascend950")`. vLLM sees only the existing
`TileOpsQwen3_8ForCausalLM` architecture. Its platform plugin and worker still
manage scheduling and allocate the caches.

The Ascend class names below are examples for a backend author to supply.
Install the host and plugin from the same checkout in an environment with
vLLM 0.35.0 and compatible device packages. With dependencies already present,
run these commands from the TileOPs repository root.

```bash
python -m pip install --no-deps -e . -e integrations/vllm
```

## 1. Register the decoder in the backend

The existing `tileops.backends` entry point imports `tileops_ascend`. After its
device detector is registered, add a lazy model registration.

```python
from tileops.models import register_model

register_model(
    architecture="qwen3_8",
    target="ascend950",
    model_cls="tileops_ascend.models.qwen3_8:AscendQwen3_8ForCausalLM",
)
```

To exercise discovery before writing a specialized decoder, use
`model_cls="tileops.models.qwen3_8:Qwen3_8ForCausalLM"` instead. Pick one
registration per key. This step has no dependency on vLLM. For an independent
model, the adapter below decides how to construct it and load its weights.
See the [model factory](../../docs/design/layer-boundaries.md#selecting-a-model-from-a-backend)
for direct use.

## 2. Publish the engine adapter separately

In the backend's vLLM integration wheel, declare the adapter class as an
entry point. The quoted name is `<architecture>.<target>`. Each worker loads
only the selected class, including when vLLM asks for state specs before
construction.

```toml
[project.entry-points."tileops_vllm.adapters"]
"qwen3_8.ascend950" = "tileops_ascend_vllm.qwen3_8:AscendQwenAdapter"
```

For a single-process experiment the equivalent call is
`register_model_adapter("qwen3_8", "ascend950", AscendQwenAdapter)` from
`tileops_vllm`. Use either the installed entry point or the direct call.
Install both backend wheels on each worker for multiprocessing.

The adapter subclasses `torch.nn.Module`. The [NVIDIA adapter](src/tileops_vllm/models/nvidia.py)
shows the complete interface. Its FlashAttention layout, KV writer and CUDA
graph checks are specific to that implementation.

| Method                                                                                                                  | Responsibility                                                                                                                         |
| ----------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| `get_mamba_state_shape_from_config(config)`, `get_mamba_state_dtype_from_config(config)`, `get_mamba_state_copy_func()` | Class methods for the state layout and slot copy functions. The last one uses the active vLLM platform for dispatch.                   |
| `__init__(*, model_cls, vllm_config, device, prefix)`                                                                   | Construct the selected decoder and declare cache layers. vLLM binds their storage later.                                               |
| `load_weights(weights)`                                                                                                 | Consume vLLM's checkpoint iterator and prepare model weights.                                                                          |
| `get_mrope_input_positions(input_tokens, mm_features)`, `embed_input_ids(input_ids)`                                    | Supply text positions and embeddings.                                                                                                  |
| `forward(input_ids, positions, intermediate_tensors=None, inputs_embeds=None)`                                          | Map the current batch and bound cache views to decoder inputs, then return hidden states. Handle warmup without writing request state. |
| `compute_logits(hidden_states)`                                                                                         | Apply the output head. vLLM samples the next token.                                                                                    |

## 3. Check discovery before loading weights

Start a fresh interpreter with the Ascend PyTorch extension and both backend
packages installed. This checks automatic detection and both imports without a
checkpoint.

```python
import torch
import torch_npu

from tileops.backend import load_failures, select_target
from tileops.models import resolve_model_cls
from tileops_vllm import resolve_adapter_cls

device = torch.device("npu:0")
assert select_target(None, device) == "ascend950", load_failures()
print(resolve_model_cls("qwen3_8", device=device))
print(resolve_adapter_cls("qwen3_8", device=device))
```

For an engine run, select `hf_overrides={"architectures": ["TileOpsQwen3_8ForCausalLM"]}`
and use the backend's own launch settings. Validate prefill and decode against
the native backend, including a request that reuses a slot. Resolving both
classes alone does not establish kernel support or cache compatibility.

The [CPU test](tests/test_registry.py) exercises discovery, pre-construction
cache queries and a forward call in a fresh worker with a small stand-in backend.
