"""Run prefill and greedy decode with local HF safetensors on Ascend."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open
from tokenizers import Tokenizer

from tileops.models._components.step import AttentionState, Step
from tileops.models.qwen import QwenForCausalLM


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
    remote = int(os.getenv("TILEOPS_REMOTE_MLP_LAYERS", "0"))
    model = QwenForCausalLM(config, remote_mlp_layers=remote)
    generated, outputs = [], []
    try:
        model.load_weights(tensors(args.path))
        print("loaded", len(model.weights), dict(model.stats), flush=True)
        ids = torch.tensor(prompt, device="npu:0")
        # Standalone only. The server obtains all of these views from SGLang.
        shape = (model.max_seq_len, config.num_key_value_heads, model.dim)
        pools = torch.empty(
            config.num_hidden_layers, 2, *shape, dtype=torch.bfloat16, device=ids.device
        )
        rows = torch.arange(model.max_seq_len, device=ids.device)
        start = 0
        for i in range(args.tokens):
            end = start + ids.numel()
            step = Step(rows[start:end], end, i > 0, model._cos_sin)
            states = [AttentionState(k, v, rows[:end], step.positions) for k, v in pools]
            hidden = model._hidden_states(ids, step, states)
            logits = model.gemm_f32(hidden[-1:], model._lm_head)
            start = end
            ids = logits.argmax(-1)
            generated.append(ids.item())
            if args.logits:
                outputs.append(logits.cpu())
            print(i, generated[-1], tokenizer.decode(generated), flush=True)
            if generated[-1] in stop_ids:
                break
        assert model.stats["peer_calls"] == 2 * remote * len(generated)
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
