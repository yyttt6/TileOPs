"""Translate one eager vLLM request into views of Ascend's paged KV cache."""

import logging
import os
import weakref

import torch
from torch import nn
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention.attention import Attention

from tileops_ascend_vllm.step import AttentionState, Step

logger = logging.getLogger(__name__)


def token_rows(blocks, length, page_size):
    """Expand the logical prefix, preserving vLLM's non-contiguous physical pages."""
    pos = torch.arange(length, device=blocks.device)
    return blocks.long()[pos // page_size] * page_size + pos % page_size


class AscendQwenAdapter(nn.Module):
    def __init__(self, *, model_cls, vllm_config, device, prefix):
        super().__init__()
        mc = vllm_config.model_config
        cc = vllm_config.cache_config
        text = mc.hf_text_config
        if device.type != "npu" or mc.dtype != torch.bfloat16 or not mc.enforce_eager:
            raise ValueError("Use eager BF16 on Ascend")
        if (
            vllm_config.parallel_config.world_size != 1
            or vllm_config.scheduler_config.max_num_seqs != 1
        ):
            raise ValueError("Use a single worker and max_num_seqs=1")
        if (
            mc.enable_prompt_embeds
            or vllm_config.quant_config
            or vllm_config.speculative_config
            or vllm_config.lora_config
        ):
            raise ValueError(
                "Prompt embeddings, quantization, speculation and LoRA are unsupported"
            )
        if cc.enable_prefix_caching or cc.cache_dtype not in ("auto", "bfloat16"):
            raise ValueError("Use BF16 KV without prefix caching")
        self.model = model_cls(
            text,
            device=device,
            max_seq_len=mc.max_model_len,
            remote_mlp_layers=int(os.getenv("TILEOPS_REMOTE_MLP_LAYERS", "0")),
        )
        weakref.finalize(self, self.model.close)
        self.layers = {}
        for i in range(text.num_hidden_layers):
            name = f"model.layers.{i}.self_attn.attn"
            self.layers[name] = Attention(
                num_heads=text.num_attention_heads,
                head_size=self.model.dim,
                scale=self.model.dim**-0.5,
                num_kv_heads=text.num_key_value_heads,
                cache_config=cc,
                prefix=name,
            )

    def load_weights(self, weights):
        self.model.load_weights(weights)
        logger.info("TileOPs Ascend loaded %s", dict(self.model.stats))

    def embed_input_ids(self, input_ids):
        return self.model.embedding(
            input_ids.long(), self.model.weights["model.embed_tokens.weight"]
        )

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        if intermediate_tensors is not None or inputs_embeds is not None:
            raise ValueError("Expected text token IDs only")
        meta = get_forward_context().attn_metadata
        if not meta:
            # Dummy profiling has no request and must not touch the KV pool.
            return self.model._lm_head.new_zeros((input_ids.numel(), self.model.config.hidden_size))
        first = meta[next(iter(self.layers))]
        n = first.num_actual_tokens
        length = first.seq_lens_list[0]
        slots = first.slot_mapping[:n].long()
        if n != input_ids.numel() or not 0 < n <= length <= self.model.max_seq_len:
            raise ValueError("Expected one unpadded dense request")
        states = []
        table = None
        for name, layer in self.layers.items():
            if meta[name] is not first:
                raise ValueError("Expected a single attention metadata group")
            k, v = layer.kv_cache
            if (
                k.dtype != torch.bfloat16
                or v.dtype != k.dtype
                or k.shape != v.shape
                or k.ndim != 4
                or k.shape[2:] != (self.model.config.num_key_value_heads, self.model.dim)
            ):
                raise ValueError("Expected BF16 NHD cache pages")
            if table is None:
                table = token_rows(first.block_tables[0], length, k.shape[1])
                if not torch.equal(table[-n:], slots) or (slots < 0).any():
                    raise ValueError("Invalid KV slots for the current prefix")
            states.append(AttentionState(k, v, table, slots))
        step = Step(positions, length, n == 1 and length > 1, self.model._cos_sin)
        hidden = self.model._hidden_states(input_ids.long(), step, states)
        logger.info("TileOPs Ascend length=%d %s", length, dict(self.model.stats))
        return hidden

    def compute_logits(self, hidden_states):
        return self.model.gemm_f32(hidden_states, self.model._lm_head)
