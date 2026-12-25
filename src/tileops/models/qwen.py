"""Single-request BF16 Qwen2.5 and Qwen3 inference with two Ascend pipeline stages."""

import math
from collections import Counter
from contextlib import ExitStack

import torch
import torch_npu  # noqa: F401

import tileops.ascend  # noqa: F401
from tileops._kernels.ascend.gemm.linear import linear
from tileops.attention import GQADenseFwdOp
from tileops.communication import PeerChannel
from tileops.elementwise import AddFwdOp, SiLUAndMulFwdOp
from tileops.indexing import EmbeddingFwdOp
from tileops.norm import RMSNormFwdOp


class QwenPipeline:
    """Own both stages and their KV caches. All activations stay on device.

    The embedding and vocabulary projection live on the first device. Only the
    last hidden vector returns from the second stage for next-token sampling.
    """

    def __init__(self, config, max_length=512, devices=(0, 1)):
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
        self.devices = devices
        self.config = c = config
        self.dim = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
        self.split = c.num_hidden_layers // 2
        if not 1 <= max_length <= min(512, c.max_position_embeddings):
            raise ValueError("Expected a context length of at most 512")
        if c.hidden_size % 1024 or self.dim != 128 or self.split == 0:
            raise ValueError("Need at least two layers, D=128 and hidden size divisible by 1024")
        self.max_length = max_length
        self.weights = {}
        self.kv = {}
        self.length = 0
        self.stats = Counter()
        first, second = devices
        with ExitStack() as stack:
            self.send = PeerChannel(first, second, max_length * c.hidden_size)
            stack.callback(self.send.close)
            self.back = PeerChannel(second, first, c.hidden_size)
            stack.callback(self.back.close)
            self.norm = RMSNormFwdOp((c.hidden_size,), eps=c.rms_norm_eps)
            self.qk_norm = RMSNormFwdOp((self.dim,), eps=c.rms_norm_eps)
            self.embedding = EmbeddingFwdOp()
            self.add = AddFwdOp()
            self.swiglu = SiLUAndMulFwdOp()
            self.gqa = GQADenseFwdOp(is_causal=True, pos_encoding_mode="rope", rotary_dim=self.dim)
            self.rope = {}
            theta = getattr(c, "rope_theta", None) or rope["rope_theta"]
            for d in devices:
                with torch.npu.device(d):
                    dev = torch.device("npu", d)
                    idx = torch.arange(0, self.dim, 2, device=dev, dtype=torch.float32)
                    freq = torch.exp(idx * (-math.log(theta) / self.dim))
                    angles = (
                        torch.arange(max_length, device=dev, dtype=torch.float32)[:, None] * freq
                    )
                    self.rope[d] = (angles.cos().bfloat16(), angles.sin().bfloat16())
            self.resources = stack.pop_all()

    def close(self):
        self.resources.close()

    def load_weights(self, weights):
        """Stream CPU checkpoint tensors directly to the rank owning each layer."""
        first, second = self.devices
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
            device = second if layer >= self.split or key == "model.norm.weight" else first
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
        for device in self.devices:
            self.stats[f"weight_bytes_npu{device}"] = sum(
                w.nbytes for w in set(self.weights.values()) if w.device.index == device
            )

    def _layer(self, x, i, end):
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
        if i not in self.kv:
            self.kv[i] = k.new_empty((2, self.max_length, c.num_key_value_heads, self.dim))
        keys, values = self.kv[i].unbind()
        keys[end - n : end].copy_(k)
        values[end - n : end].copy_(v)
        cos, sin = self.rope[x.device.index]
        a = self.gqa(q[None], keys[None, :end], values[None, :end], rope_cos=cos, rope_sin=sin)
        x = self.add(x, linear(a.reshape(n, -1), w[attn + "o_proj.weight"]))
        h = self.norm(x, w[prefix + "post_attention_layernorm.weight"])
        mlp = prefix + "mlp."
        gate = linear(h, w[mlp + "gate_proj.weight"])
        up = linear(h, w[mlp + "up_proj.weight"])
        y = self.swiglu(torch.cat((gate, up), dim=-1))
        self.stats[f"layers_npu{x.device.index}"] += 1
        return self.add(x, linear(y, w[mlp + "down_proj.weight"]))

    @torch.inference_mode()
    def step(self, ids, *, prefill: bool):
        if ids.ndim != 1 or ids.device != torch.device("npu", self.devices[0]):
            raise ValueError("One flat input sequence on the first NPU is required")
        if not prefill and (not self.length or ids.numel() != 1):
            raise ValueError("Expected prefill followed by one token per decode")
        end = ids.numel() + (0 if prefill else self.length)
        if not 0 < end <= self.max_length:
            raise ValueError("Sequence outside KV cache capacity")
        first, second = self.devices
        with torch.npu.device(first):
            x = self.embedding(ids, self.weights["model.embed_tokens.weight"])
            for i in range(self.split):
                x = self._layer(x, i, end)
            x = self.send(x)
        with torch.npu.device(second):
            for i in range(self.split, self.config.num_hidden_layers):
                x = self._layer(x, i, end)
            x = self.norm(x[-1:], self.weights["model.norm.weight"])
            x = self.back(x)
        with torch.npu.device(first):
            # Retain FP32 logits for the sampler to avoid BF16 ties.
            logits = linear(x, self.weights["lm_head.weight"], fp32=True)
        self.length = end
        self.stats["prefill" if prefill else "decode"] += 1
        self.stats["peer_calls"] = self.send.calls + self.back.calls
        self.stats["peer_bytes"] = self.send.bytes + self.back.bytes
        return logits
