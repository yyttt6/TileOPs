"""SGLang owns the request, cache pools, logits processing and sampling."""

import logging
import os
from types import SimpleNamespace

import torch
from sglang.srt.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
from sglang.srt.model_executor.cuda_graph_config import cuda_graph_fully_disabled
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.runtime_context import get_server_args

from tileops.models.qwen import QwenForCausalLM
from tileops_sglang.batch import dense_step

logger = logging.getLogger(__name__)


class _LogitsProcessor(LogitsProcessor):
    def __init__(self, config, gemm_f32):
        super().__init__(config)
        self._gemm_f32 = gemm_f32

    def _compute_lm_head(self, hidden_states, lm_head, embedding_bias=None, *, out=None):
        if embedding_bias is not None:
            raise ValueError("TileOPs Qwen has no LM head bias")
        logits = self._gemm_f32(hidden_states, lm_head.weight)
        if out is not None and out.shape == logits.shape:
            return out.copy_(logits)
        return logits


def _check_server_args(args):
    if args.tp_size != 1 or args.pp_size != 1 or args.dp_size != 1:
        raise ValueError("Use one SGLang worker")
    if args.max_running_requests != 1 or not args.disable_radix_cache:
        raise ValueError("Use a single request with radix caching disabled")
    if not cuda_graph_fully_disabled() or args.chunked_prefill_size > 0:
        raise ValueError("Disable graphs and chunked prefill")
    if args.speculative_algorithm is not None or not args.disable_overlap_schedule:
        raise ValueError("Disable speculative decoding and overlap scheduling")
    if args.enable_unified_memory or args.enable_mis or args.is_embedding:
        raise ValueError("Unified memory, multi-item scoring and embedding serving are unsupported")


class _Qwen(torch.nn.Module):
    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__()
        if quant_config is not None:
            raise ValueError("TileOPs Qwen requires unquantized BF16 weights")
        args = get_server_args()
        _check_server_args(args)
        self._model = QwenForCausalLM(
            config,
            max_seq_len=args.context_length or 512,
            remote_mlp_layers=int(os.getenv("TILEOPS_REMOTE_MLP_LAYERS", "0")),
        )
        self.logits_processor = _LogitsProcessor(config, self._model.gemm_f32)

    def load_weights(self, weights):
        self._model.load_weights(weights)
        logger.info("TileOPs %s loaded %s", type(self).__name__, dict(self._model.stats))

    @torch.no_grad()
    def forward(
        self, input_ids, positions, forward_batch: ForwardBatch, input_embeds=None
    ) -> LogitsProcessorOutput:
        if input_embeds is not None:
            raise ValueError("TileOPs Qwen requires token IDs")
        model = self._model
        step, states = dense_step(forward_batch, model.config.num_hidden_layers, model._cos_sin)
        hidden = model._hidden_states(input_ids, step, states)
        lm_head = SimpleNamespace(weight=model._lm_head)
        output = self.logits_processor(input_ids, hidden, lm_head, forward_batch)
        logger.info(
            "TileOPs %s %s KV rows=%d length=%d hidden=%s",
            forward_batch.forward_mode.name,
            dict(model.stats),
            states[0].k_cache.shape[0],
            step.cache_length,
            tuple(hidden.shape),
        )
        return output


class Qwen2ForCausalLM(_Qwen):
    """Qwen2.5 dense text checkpoint."""


class Qwen3ForCausalLM(_Qwen):
    """Qwen3 dense text checkpoint."""


EntryClass = [Qwen2ForCausalLM, Qwen3ForCausalLM]
