"""Replay one dense Qwen request through vLLM, with logprobs on the second call."""

import argparse
import os

import torch
import torch_npu  # noqa: F401
from transformers import AutoConfig, AutoTokenizer
from vllm import LLM, SamplingParams


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--remote-mlp-layers", type=int, default=0)
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--chat", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=8)
    args = parser.parse_args()
    config = AutoConfig.from_pretrained(args.model)
    architecture = {"qwen2": "TileOpsQwen2ForCausalLM", "qwen3": "TileOpsQwen3ForCausalLM"}
    prompt = args.prompt
    if args.chat:
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
    os.environ["TILEOPS_REMOTE_MLP_LAYERS"] = str(args.remote_mlp_layers)
    llm = LLM(
        model=args.model,
        hf_overrides={"architectures": [architecture[config.model_type]]},
        dtype="bfloat16",
        max_num_seqs=1,
        max_model_len=512,
        max_num_batched_tokens=512,
        enable_prefix_caching=False,
        enforce_eager=True,
        kv_cache_memory_bytes=1 << 30,
        async_scheduling=False,
        kernel_config={"enable_jit_warmup": False},
        load_format="safetensors",
        seed=42,
    )
    try:
        previous = None
        for logprobs in (None, 1):
            params = SamplingParams(temperature=0, max_tokens=args.max_tokens, logprobs=logprobs)
            request = llm.generate([prompt], params, use_tqdm=False)[0]
            output = request.outputs[0]
            ids = list(output.token_ids)
            print(len(request.prompt_token_ids), ids, output.text, output.finish_reason)
            if not ids or (previous is not None and previous != ids):
                raise RuntimeError("Empty or inconsistent greedy output")
            if logprobs and len(output.logprobs or []) != len(ids):
                raise RuntimeError("Missing token logprobs")
            previous = ids
    finally:
        for device in range(2 if args.remote_mlp_layers else 1):
            torch.npu.synchronize(device)
        llm.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
