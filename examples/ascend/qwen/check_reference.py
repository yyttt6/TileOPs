"""Independent HF CPU oracle for teacher-forced validation. Never used by the model."""

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

parser = argparse.ArgumentParser()
parser.add_argument("model")
parser.add_argument("logits")
parser.add_argument("--prompt", default="The capital of France is")
parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="bfloat16")
parser.add_argument("--chat", action="store_true")
args = parser.parse_args()
observed = torch.load(args.logits, map_location="cpu", weights_only=True)
tokens = observed.argmax(-1)
tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
if args.chat:
    args.prompt = tok.apply_chat_template(
        [{"role": "user", "content": args.prompt}], tokenize=False, add_generation_prompt=True
    )
model = AutoModelForCausalLM.from_pretrained(
    args.model, local_files_only=True, attn_implementation="eager", dtype=getattr(torch, args.dtype)
).eval()
prompt = tok(args.prompt, add_special_tokens=False, return_tensors="pt").input_ids[0]
ids = torch.cat([prompt, tokens[:-1]])[None]
with torch.no_grad():
    expected = model(ids, use_cache=False).logits[0, len(prompt) - 1 :].float()
reference = expected.argmax(-1)
similarity = torch.nn.functional.cosine_similarity(observed, expected, dim=-1)
print("reference", reference.tolist(), "pipeline", tokens.tolist(), "cosine", similarity.tolist())
for i in torch.where(reference != tokens)[0].tolist():
    print(i, "HF top3", expected[i].topk(3), "NPU top3", observed[i].topk(3))
assert torch.equal(reference, tokens)
assert similarity.min() > 0.99
