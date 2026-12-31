"""Single-request BF16 Qwen2.5 and Qwen3 inference over caller-provided layer states."""

import math
from collections import Counter
from contextlib import ExitStack

import torch
import torch_npu  # noqa: F401

from tileops.attention import GQADenseFwdOp
from tileops.elementwise import AddFwdOp, SiLUAndMulFwdOp
from tileops.indexing import EmbeddingFwdOp
from tileops.norm import RMSNormFwdOp
from tileops_ascend_vllm.linear import linear
from tileops_ascend_vllm.peer import PeerChannel
from tileops_ascend_vllm.step import AttentionState, Step


class QwenForCausalLM:
    """Dense decoder with optional placement of the last MLPs on a peer NPU."""

    def __init__(self, config, *, device, max_seq_len=512, remote_mlp_layers=0):
        if config.model_type not in ("qwen2", "qwen3") or config.hidden_act != "silu":
            raise ValueError("Expected dense Qwen2/3 with SwiGLU")
        rope = (
            getattr(config, "rope_parameters", None) or getattr(config, "rope_scaling", None) or {}
        )
        if (
            getattr(config, "use_sliding_window", False)
            or rope.get("rope_type", rope.get("type", "default")) != "default"
        ):
            raise ValueError("Sliding windows and scaled RoPE are unsupported")
        self.config = c = config
        self.dim = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
        if not 0 <= remote_mlp_layers <= c.num_hidden_layers:
            raise ValueError("Invalid number of peer MLPs")
        self.local_layers = c.num_hidden_layers - remote_mlp_layers
        self.device = torch.device("npu", torch.npu.current_device())
        device = torch.device(device)
        if device.type != "npu" or device.index not in (None, self.device.index):
            raise ValueError("Expected the worker's current NPU")
        if remote_mlp_layers and (self.device.index != 0 or torch.npu.device_count() < 2):
            raise ValueError("Two-device mode requires logical NPUs 0 and 1")
        if not 1 <= max_seq_len <= min(512, c.max_position_embeddings):
            raise ValueError("Expected a context length of at most 512")
        if c.hidden_size % 1024 or self.dim != 128:
            raise ValueError("Need D=128 and hidden size divisible by 1024")
        self.max_seq_len = max_seq_len
        self.weights = {}
        self.stats = Counter()
        self.norm = RMSNormFwdOp((c.hidden_size,), eps=c.rms_norm_eps)
        self.qk_norm = RMSNormFwdOp((self.dim,), eps=c.rms_norm_eps)
        self.embedding = EmbeddingFwdOp()
        self.add = AddFwdOp()
        self.swiglu = SiLUAndMulFwdOp()
        self.gqa = GQADenseFwdOp(is_causal=True, pos_encoding_mode="rope", rotary_dim=self.dim)
        theta = getattr(c, "rope_theta", None) or rope["rope_theta"]
        idx = torch.arange(0, self.dim, 2, device=self.device, dtype=torch.float32)
        freq = torch.exp(idx * (-math.log(theta) / self.dim))
        angles = torch.arange(max_seq_len, device=self.device, dtype=torch.float32)[:, None] * freq
        self._cos_sin = (angles.cos().bfloat16(), angles.sin().bfloat16())
        with ExitStack() as stack:
            if remote_mlp_layers:
                capacity = max_seq_len * c.hidden_size
                self.send = PeerChannel(0, 1, capacity)
                stack.callback(self.send.close)
                self.back = PeerChannel(1, 0, capacity)
                stack.callback(self.back.close)
            self.resources = stack.pop_all()

    def close(self):
        self.resources.close()

    def load_weights(self, weights):
        """Stream CPU checkpoint tensors directly to the device running each projection."""
        c = self.config
        required = {"model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"}
        for i in range(c.num_hidden_layers):
            prefix = f"model.layers.{i}."
            required.update(
                prefix + name + ".weight"
                for name in (
                    "input_layernorm",
                    "post_attention_layernorm",
                    "mlp.gate_proj",
                    "mlp.up_proj",
                    "mlp.down_proj",
                    "self_attn.o_proj",
                    "self_attn.q_proj",
                    "self_attn.k_proj",
                    "self_attn.v_proj",
                )
            )
            if c.model_type == "qwen3":
                required.update(prefix + f"self_attn.{qk}_norm.weight" for qk in "qk")
            if getattr(c, "attention_bias", c.model_type == "qwen2"):
                required.update(prefix + f"self_attn.{qkv}_proj.bias" for qkv in "qkv")
        for key, value in weights:
            if key.endswith("rotary_emb.inv_freq"):
                continue
            if value.device.type != "cpu" or value.dtype != torch.bfloat16:
                raise ValueError(f"Expected BF16 CPU checkpoint tensor for {key}")
            layer = int(key.split(".")[2]) if key.startswith("model.layers.") else -1
            device = 1 if layer >= self.local_layers and ".mlp." in key else self.device.index
            if key not in required:
                raise ValueError(f"Unexpected weight {key}")
            if key in self.weights:
                raise ValueError(f"Duplicate weight {key}")
            with torch.npu.device(device):
                self.weights[key] = value.to(f"npu:{device}")
        if self.config.tie_word_embeddings and "lm_head.weight" not in self.weights:
            self.weights["lm_head.weight"] = self.weights["model.embed_tokens.weight"]
        missing = required.difference(self.weights)
        if missing:
            raise ValueError(f"Missing {len(missing)} weights, including {min(missing)}")
        self._lm_head = self.weights["lm_head.weight"]
        for device in {w.device.index for w in self.weights.values()}:
            self.stats[f"weight_bytes_npu{device}"] = sum(
                w.nbytes for w in set(self.weights.values()) if w.device.index == device
            )

    def _layer(self, x, i, step, state):
        c = self.config
        n = x.shape[0]
        w = self.weights
        prefix = f"model.layers.{i}."
        attn = prefix + "self_attn."
        h = self.norm(x, w[prefix + "input_layernorm.weight"])

        def project(name, heads):
            key = attn + name + "_proj"
            bias = w.get(key + ".bias")
            y = linear(h, w[key + ".weight"], fp32=bias is not None)
            if bias is not None:
                y = self.add(y, bias.float()).bfloat16()
            y = y.view(n, heads, self.dim)
            if c.model_type == "qwen3" and name != "v":
                y = self.qk_norm(y, w[attn + name + "_norm.weight"])
            return y

        q = project("q", c.num_attention_heads)
        k = project("k", c.num_key_value_heads)
        v = project("v", c.num_key_value_heads)
        keys, values = state.update(k, v)
        cos, sin = step.cos_sin
        a = self.gqa(q[None], keys[None], values[None], rope_cos=cos, rope_sin=sin)
        x = self.add(x, linear(a.reshape(n, -1), w[attn + "o_proj.weight"]))
        h = self.norm(x, w[prefix + "post_attention_layernorm.weight"])
        if i >= self.local_layers:
            h = self.send(h)
            with torch.npu.device(1):
                y = self.back(self._mlp(h, prefix))
        else:
            y = self._mlp(h, prefix)
        return self.add(x, y)

    def _mlp(self, h, prefix):
        w = self.weights
        mlp = prefix + "mlp."
        gate = linear(h, w[mlp + "gate_proj.weight"])
        up = linear(h, w[mlp + "up_proj.weight"])
        y = self.swiglu(torch.cat((gate, up), dim=-1))
        self.stats[f"mlp_npu{h.device.index}"] += 1
        return linear(y, w[mlp + "down_proj.weight"])

    @staticmethod
    def gemm_f32(x, weight):
        return linear(x, weight, fp32=True)

    @torch.no_grad()
    def _hidden_states(self, ids, step: Step, states: list[AttentionState]):
        """Return all final-norm rows. The caller selects rows for the LM head."""
        n, end = ids.numel(), step.cache_length
        if ids.ndim != 1 or ids.device != self.device or not 0 < n <= end <= self.max_seq_len:
            raise ValueError("Expected one request within the configured context")
        if step.decode and n != 1:
            raise ValueError("Decode requires one token")
        # Fused RoPE derives query positions from the length of the dense KV prefix.
        if not torch.equal(step.positions, torch.arange(end - n, end, device=self.device)):
            raise ValueError("GQA requires consecutive text positions ending at the cache length")
        x = self.embedding(ids, self.weights["model.embed_tokens.weight"])
        for i, state in zip(range(self.config.num_hidden_layers), states, strict=True):
            x = self._layer(x, i, step, state)
        self.stats["decode" if step.decode else "prefill"] += 1
        if self.local_layers < self.config.num_hidden_layers:
            self.stats["peer_calls"] = self.send.calls + self.back.calls
            self.stats["peer_bytes"] = self.send.bytes + self.back.bytes
        return self.norm(x, self.weights["model.norm.weight"])
