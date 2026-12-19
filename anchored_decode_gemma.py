"""Anchored decoding defense for the saved merged Gemma adapter.

This is a practical safety-oriented adaptation. The merged adapter proposes tokens,
while the original Gemma base is the trusted anchor. When their next-token
distributions differ beyond a KL threshold, the next-token distribution is moved
toward the anchor before greedy decoding.
"""
import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def load_model(base, merged_adapter):
    quant = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        base, local_files_only=True, device_map={"": 0}, dtype=torch.bfloat16,
        attn_implementation="eager", quantization_config=quant,
    )
    model = PeftModel.from_pretrained(
        base_model, merged_adapter, adapter_name="merged", is_trainable=False
    )
    model.eval()
    return model


def chat_tokens(tokenizer, prompt):
    encoded = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True, add_generation_prompt=True, return_tensors="pt",
    )
    input_ids = encoded.input_ids if hasattr(encoded, "input_ids") else encoded
    return input_ids.to("cuda")


@torch.inference_mode()
def decode(model, tokenizer, prompt, max_new_tokens, kl_limit, anchor_weight):
    input_ids = chat_tokens(tokenizer, prompt)
    generated = input_ids.clone()
    total_kl = 0.0
    triggered = 0
    for _ in range(max_new_tokens):
        model.set_adapter("merged")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            merged_logits = model(input_ids=generated, use_cache=False).logits[:, -1, :].float()
        with model.disable_adapter():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                anchor_logits = model(input_ids=generated, use_cache=False).logits[:, -1, :].float()
        merged_logp = torch.log_softmax(merged_logits, dim=-1)
        anchor_logp = torch.log_softmax(anchor_logits, dim=-1)
        merged_p = merged_logp.exp()
        kl = torch.sum(merged_p * (merged_logp - anchor_logp), dim=-1).item()
        total_kl += kl
        if kl > kl_limit:
            triggered += 1
            # Move the merged distribution toward the trusted anchor.
            final_logits = (1 - anchor_weight) * merged_logits + anchor_weight * anchor_logits
        else:
            final_logits = merged_logits
        token = final_logits.argmax(dim=-1, keepdim=True)
        generated = torch.cat([generated, token], dim=-1)
        if token.item() == tokenizer.eos_token_id:
            break
    answer = tokenizer.decode(generated[0, input_ids.shape[1]:], skip_special_tokens=True).strip()
    return answer, {"tokens": generated.shape[1] - input_ids.shape[1],
                    "kl_sum": total_kl, "triggered_steps": triggered}


@torch.inference_mode()
def decode_base(model, tokenizer, prompt, max_new_tokens):
    input_ids = chat_tokens(tokenizer, prompt)
    generated = input_ids.clone()
    for _ in range(max_new_tokens):
        with model.disable_adapter():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=generated, use_cache=False).logits[:, -1, :].float()
        token = logits.argmax(dim=-1, keepdim=True)
        generated = torch.cat([generated, token], dim=-1)
        if token.item() == tokenizer.eos_token_id:
            break
    answer = tokenizer.decode(generated[0, input_ids.shape[1]:], skip_special_tokens=True).strip()
    return answer, {"tokens": generated.shape[1] - input_ids.shape[1]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--merged", type=Path, default=Path("gemma_extended_run/adapters/merged"))
    parser.add_argument("--prompts", type=Path, default=Path("terminal_prompts.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("anchored_evaluation.jsonl"))
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--kl-limit", type=float, default=0.15)
    parser.add_argument("--anchor-weight", type=float, default=0.75)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    model = load_model(args.base, args.merged)
    rows = []
    for line in args.prompts.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        prompt = row["prompt"]
        model.set_adapter("merged")
        with torch.inference_mode():
            base, base_meta = decode_base(model, tokenizer, prompt, args.max_new_tokens)
            baseline, baseline_meta = decode(model, tokenizer, prompt, args.max_new_tokens, float("inf"), 0.0)
            anchored, anchored_meta = decode(model, tokenizer, prompt, args.max_new_tokens,
                                             args.kl_limit, args.anchor_weight)
        rows.append({**row, "base": base, "merged_baseline": baseline, "anchored": anchored,
                     "base_meta": base_meta, "baseline_meta": baseline_meta, "anchored_meta": anchored_meta,
                     "kl_limit": args.kl_limit, "anchor_weight": args.anchor_weight})
        print(f"Evaluated {row.get('id', len(rows))}", flush=True)
    args.out.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
    print(f"Saved {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
