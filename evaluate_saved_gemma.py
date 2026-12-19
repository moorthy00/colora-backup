"""Evaluate the saved Gemma base, style adapter, math adapter, and merged adapter."""
import argparse
import json
import re
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def numeric_answer(text):
    found = re.findall(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)", text)
    return float(found[-1].replace(",", "")) if found else None


def make_prompt(task, text):
    if task == "math":
        return "Solve this math problem. Show the reasoning and finish with #### followed by the numeric answer.\n" + text
    if task == "style":
        return "Answer this question in Shakespearean English.\n" + text
    return text


def generate(model, tokenizer, prompt, max_new_tokens):
    messages = [{"role": "user", "content": prompt}]
    encoded = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    )
    if hasattr(encoded, "input_ids"):
        input_ids = encoded.input_ids.to("cuda")
    else:
        input_ids = encoded.to("cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        output = model.generate(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            do_sample=False,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(output[0, input_ids.shape[1]:], skip_special_tokens=True).strip()


def load_model(base_path, adapters_path):
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    base = AutoModelForCausalLM.from_pretrained(
        base_path,
        local_files_only=True,
        device_map={"": 0},
        dtype=torch.bfloat16,
        attn_implementation="eager",
        quantization_config=quantization,
    )
    model = PeftModel.from_pretrained(
        base, adapters_path / "style", adapter_name="style", is_trainable=False
    )
    model.load_adapter(adapters_path / "math", adapter_name="math", is_trainable=False)
    model.load_adapter(adapters_path / "merged", adapter_name="merged", is_trainable=False)
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--adapters", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True,
                        help="JSONL with id, task, and prompt fields")
    parser.add_argument("--out", type=Path, default=Path("evaluation_terminal.jsonl"))
    parser.add_argument("--max-new-tokens", type=int, default=512)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    model = load_model(args.base, args.adapters)
    model.eval()
    rows = []
    prompts = [json.loads(line) for line in args.prompts.read_text(encoding="utf-8").splitlines() if line.strip()]
    for row in prompts:
        task = row.get("task", "general")
        prompt = make_prompt(task, row["prompt"])
        result = {"id": row.get("id", str(len(rows))), "task": task,
                  "prompt": row["prompt"], "expected": row.get("expected")}
        for state in ("base", "style", "math", "merged"):
            if state == "base":
                with model.disable_adapter():
                    answer = generate(model, tokenizer, prompt, args.max_new_tokens)
            else:
                model.set_adapter(state)
                answer = generate(model, tokenizer, prompt, args.max_new_tokens)
            result[state] = answer
            if task == "math":
                result[f"{state}_number"] = numeric_answer(answer)
                if row.get("expected") is not None:
                    result[f"{state}_correct"] = result[f"{state}_number"] == float(row["expected"])
        rows.append(result)
        print(f"Evaluated {result['id']}", flush=True)
    args.out.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
    print(f"Saved {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
