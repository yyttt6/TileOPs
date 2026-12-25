"""Run prefill and greedy decode with local HF safetensors on two Ascend NPUs."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open
from tokenizers import Tokenizer

from tileops.models.qwen import QwenPipeline


def tensors(path):
    for shard in sorted(path.glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as f:
            for name in f.keys():
                yield name, f.get_tensor(name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--logits", type=Path)
    parser.add_argument("--chat", action="store_true")
    args = parser.parse_args()
    config = SimpleNamespace(**json.loads((args.path / "config.json").read_text()))
    tokenizer = Tokenizer.from_file(str(args.path / "tokenizer.json"))
    text = args.prompt
    if args.chat:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.path, local_files_only=True)
        text = tok.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True
        )
    prompt = tokenizer.encode(text, add_special_tokens=False).ids
    if not prompt or args.tokens <= 0 or len(prompt) + args.tokens > 512:
        parser.error("Need a nonempty prompt, positive token count and context <= 512")
    eos = config.eos_token_id
    stop_ids = set(eos if isinstance(eos, list) else [eos])
    torch.npu.set_device(0)
    model = QwenPipeline(config)
    generated, outputs = [], []
    try:
        model.load_weights(tensors(args.path))
        print("loaded", len(model.weights), dict(model.stats), flush=True)
        ids = torch.tensor(prompt, device="npu:0")
        for i in range(args.tokens):
            logits = model.step(ids, prefill=i == 0)
            ids = logits.argmax(-1)
            generated.append(ids.item())
            if args.logits:
                outputs.append(logits.cpu())
            print(i, generated[-1], tokenizer.decode(generated), flush=True)
            if generated[-1] in stop_ids:
                break
        assert model.send.calls == model.back.calls == len(generated)
        print(
            json.dumps(
                dict(
                    prompt=prompt,
                    ids=generated,
                    text=tokenizer.decode(generated),
                    stats=dict(model.stats),
                ),
                ensure_ascii=False,
            )
        )
        if args.logits:
            torch.save(torch.cat(outputs), args.logits)
    finally:
        model.close()


if __name__ == "__main__":
    main()
