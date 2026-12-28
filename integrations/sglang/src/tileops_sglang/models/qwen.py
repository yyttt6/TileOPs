"""External SGLang model for the two-device Qwen pipeline."""

import logging

import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.cuda_graph_config import cuda_graph_fully_disabled
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_server_args

from tileops.models.qwen import QwenPipeline

logger = logging.getLogger(__name__)


class _Qwen(torch.nn.Module):
    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__()
        args = get_server_args()
        if quant_config is not None or args.tp_size != 1 or args.pp_size != 1:
            raise ValueError("TileOPs owns both NPUs in one BF16 SGLang worker")
        if args.max_running_requests != 1 or not args.disable_radix_cache:
            raise ValueError("Use a single request with radix caching disabled")
        if not cuda_graph_fully_disabled() or args.chunked_prefill_size > 0:
            raise ValueError("Disable graphs and chunked prefill")
        if args.speculative_algorithm is not None or not args.disable_overlap_schedule:
            raise ValueError("Disable speculative decoding and overlap scheduling")
        self.pipeline = QwenPipeline(config, max_length=args.context_length or 512)

    def load_weights(self, weights):
        self.pipeline.load_weights(weights)
        logger.info("TileOPs %s loaded %s", type(self).__name__, dict(self.pipeline.stats))

    def forward(self, input_ids, positions, forward_batch: ForwardBatch):
        mode = forward_batch.forward_mode
        if forward_batch.batch_size != 1 or mode not in (ForwardMode.EXTEND, ForwardMode.DECODE):
            raise ValueError("Only single-sequence prefill and decode are supported")
        prefill = mode == ForwardMode.EXTEND
        start = 0 if prefill else self.pipeline.length
        if positions.numel() != input_ids.numel() or positions[0].item() != start:
            raise ValueError("KV cache must be filled sequentially from position zero")
        logits = self.pipeline.step(input_ids, prefill=prefill)
        logger.info("TileOPs %s %s", mode.name, dict(self.pipeline.stats))
        return LogitsProcessorOutput(next_token_logits=logits)


class Qwen2ForCausalLM(_Qwen):
    """Qwen2.5 dense text checkpoint."""


class Qwen3ForCausalLM(_Qwen):
    """Qwen3 dense text checkpoint."""


EntryClass = [Qwen2ForCausalLM, Qwen3ForCausalLM]
