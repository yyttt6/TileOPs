"""Offline SGLang scheduler, tokenizer and sampler with the TileOPs Qwen plugin."""

import argparse
import json
import os


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--chat", action="store_true")
    args = parser.parse_args()
    if args.tokens <= 0 or not args.prompt:
        parser.error("Need a nonempty prompt and positive token count")
    os.environ["SGLANG_EXTERNAL_MODEL_PACKAGE"] = "tileops_sglang.models"
    import sglang as sgl

    prompt = args.prompt
    if args.chat:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
    engine = sgl.Engine(
        model_path=args.model,
        device="npu",
        dtype="bfloat16",
        load_format="safetensors",
        tp_size=1,
        pp_size=1,
        context_length=512,
        max_total_tokens=1024,
        max_running_requests=1,
        chunked_prefill_size=-1,
        max_prefill_tokens=512,
        disable_radix_cache=True,
        disable_cuda_graph=True,
        disable_piecewise_cuda_graph=True,
        disable_overlap_schedule=True,
        sampling_backend="pytorch",
        skip_server_warmup=True,
        log_level="info",
    )
    try:
        response = engine.generate(prompt, {"temperature": 0, "max_new_tokens": args.tokens})
        print("RESULT", json.dumps(response, ensure_ascii=False), flush=True)
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()
