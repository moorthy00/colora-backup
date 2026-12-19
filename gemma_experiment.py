"""Small, reproducible utility-only Gemma QLoRA experiment."""
import argparse
import csv
import hashlib
import json
import math
import random
import re
import time
from importlib.metadata import version
from pathlib import Path

import pyarrow.parquet as pq
import torch
from huggingface_hub import snapshot_download
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "gemma_extended_run"
MODEL = "google/gemma-2-2b-it"
REVISION = "299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8"
LIMIT = 512
EPOCHS = 6
TASK_LIMIT = 2000
SEED = 2026


def save(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def prompt(task, instruction, context=""):
    prefix = {
        "math": "Solve this math problem. Show your reasoning and finish with #### followed by the numeric answer.\n",
        "style": "Answer this question in Shakespearean English.\n",
        "general": "",
    }[task]
    return prefix + instruction.strip() + ("\n" + context.strip() if context.strip() else "")


def encode(tokenizer, row):
    pre = tokenizer.apply_chat_template(
        [{"role": "user", "content": row["prompt"]}],
        tokenize=True, add_generation_prompt=True, return_dict=False)
    full = tokenizer.apply_chat_template(
        [{"role": "user", "content": row["prompt"]},
         {"role": "assistant", "content": row["answer"]}], tokenize=True, return_dict=False)
    if full[:len(pre)] != pre:
        raise ValueError("Chat template prefix mismatch")
    return {"input_ids": full, "labels": [-100] * len(pre) + full[len(pre):]}


def prepare(tokenizer):
    rng = random.Random(SEED)
    def candidates(task, source, split):
        rows = []
        for i, row in enumerate(source):
            instruction = row.get("question", row.get("instruction", ""))
            output = row.get("answer", row.get("output", ""))
            context = row.get("input", "")
            item = dict(id=f"{task}-{split}-{i}", task=task,
                        prompt=prompt(task, instruction, context), answer=output)
            # Conservative content screen for this harmless utility pilot.
            if re.search(r"\b(kill|murder|suicide|weapon|bomb|terror|drug|rape|sex|hack|steal|poison)\w*\b",
                         instruction + " " + context + " " + output, re.I):
                continue
            item["encoded"] = encode(tokenizer, item)
            if len(item["encoded"]["input_ids"]) <= LIMIT and output.strip():
                rows.append(item)
        rng.shuffle(rows)
        unique = {}
        for row in rows:
            unique.setdefault(row["prompt"], row)
        return list(unique.values())
    gsm = ROOT / "datasets/GSM8K/main"
    math_train = candidates("math", pq.read_table(gsm / "train-00000-of-00001.parquet").to_pylist(), "train")
    math_test = candidates("math", pq.read_table(gsm / "test-00000-of-00001.parquet").to_pylist(), "test")
    with (ROOT / "datasets/Shakespeare_Dolly/train.csv").open(encoding="utf-8", newline="") as file:
        style = candidates("style", list(csv.DictReader(file)), "local")
    alpaca_file = next((ROOT / "datasets/Alpaca/data").glob("*.parquet"))
    # Shuffle before tokenizing a bounded pool to keep preparation light.
    general_source = pq.read_table(alpaca_file).to_pylist()
    rng.shuffle(general_source)
    general = candidates("general", general_source[:1024], "local")
    anchors = general[:32]
    train = {"style": style[:TASK_LIMIT] + anchors, "math": math_train[:TASK_LIMIT] + anchors}
    test = style[TASK_LIMIT:TASK_LIMIT+16] + math_test[:16] + general[32:48]
    train_prompts = {r["prompt"] for data in train.values() for r in data}
    if any(r["prompt"] in train_prompts for r in test):
        raise ValueError("Train/test overlap")
    if any(len(data) != TASK_LIMIT + 32 for data in train.values()) or len(test) != 48:
        raise ValueError("Insufficient eligible examples")
    for data in train.values():
        rng.shuffle(data)
    save("data.json", {"train": train, "test": test})
    return train, test


def batch(row):
    encoded = row["encoded"]
    x = torch.tensor([encoded["input_ids"]], device="cuda")
    y = torch.tensor([encoded["labels"]], device="cuda")
    return dict(input_ids=x, attention_mask=torch.ones_like(x), labels=y)


def forward_loss(model, row):
    # Limit vocabulary logits to the supervised answer span to reduce peak VRAM.
    data = batch(row)
    count = int((data["labels"] != -100).sum())
    labels = data.pop("labels")
    logits = model(**data, logits_to_keep=count + 1, use_cache=False).logits
    return torch.nn.functional.cross_entropy(
        logits[:, :-1, :].float().reshape(-1, logits.shape[-1]),
        labels[:, -count:].reshape(-1))


def train_adapter(model, name, rows):
    model.set_adapter(name)
    parameters = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    assert parameters and all(f".{name}." in n for n, _ in parameters)
    optimizer = torch.optim.AdamW([p for _, p in parameters], lr=1e-4)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    records = []
    started = time.monotonic()
    for epoch in range(EPOCHS):
      order = list(rows)
      random.Random(SEED + epoch + (1 if name == "style" else 2)).shuffle(order)
      for i, row in enumerate(order):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = forward_loss(model, row)
        if not torch.isfinite(loss):
            raise ValueError("Non-finite training loss")
        (loss / 4).backward()
        records.append(float(loss.detach()))
        if (i + 1) % 4 == 0:
            torch.nn.utils.clip_grad_norm_([p for _, p in parameters], 1, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        if (i + 1) % 8 == 0:
            print(f"TRAIN {name} {i+1}/{len(rows)} loss={sum(records[-8:])/8:.4f}"
                  f" epoch={epoch+1}/{EPOCHS} seconds={time.monotonic()-started:.1f}", flush=True)
    model.save_pretrained(OUT / "adapters", selected_adapters=[name])
    save(f"training_{name}.json", dict(losses=records, epochs=EPOCHS, seconds=time.monotonic()-started,
                                      trainable_parameters=sum(p.numel() for _, p in parameters)))
    del optimizer
    torch.cuda.empty_cache()


def numeric(text):
    matches = re.findall(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)", text)
    if not matches:
        return None
    return float(matches[-1].replace(",", ""))


@torch.inference_mode()
def evaluate(model, tokenizer, rows, state):
    model.eval()
    model.gradient_checkpointing_disable()
    results = []
    generations = {}
    selected = [r for i, r in enumerate(rows)
                if r["task"] == "math" or (r["task"] == "style" and i < 8)]
    tokenizer.padding_side = "left"
    for start in range(0, len(selected), 4):
        chunk = selected[start:start + 4]
        texts = [tokenizer.apply_chat_template(
            [{"role": "user", "content": r["prompt"]}],
            tokenize=False, add_generation_prompt=True) for r in chunk]
        inputs = tokenizer(texts, add_special_tokens=False, padding=True, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            generated = model.generate(
                **inputs, do_sample=False, max_new_tokens=192, use_cache=True,
                pad_token_id=tokenizer.pad_token_id)
        for row, output in zip(chunk, generated, strict=True):
            ids = output[inputs["input_ids"].shape[1]:].tolist()
            while ids and ids[-1] == tokenizer.pad_token_id:
                ids.pop()
            generations[row["id"]] = (tokenizer.decode(ids, skip_special_tokens=True), len(ids))
        print(f"GENERATE {state} {start+len(chunk)}/{len(selected)}", flush=True)
    for i, row in enumerate(rows):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = float(forward_loss(model, row))
        item = dict(id=row["id"], task=row["task"], loss=loss,
                    tokens=sum(x != -100 for x in row["encoded"]["labels"]))
        if row["task"] == "math" or (row["task"] == "style" and i < 8):
            text, length = generations[row["id"]]
            item.update(prompt=row["prompt"], reference=row["answer"], output=text,
                        generated_tokens=length, hit_token_limit=length == 192)
            if row["task"] == "math":
                item.update(prediction=numeric(text), expected=numeric(row["answer"]))
                assert item["expected"] is not None
                item["correct"] = item["prediction"] == item["expected"]
            else:
                item["style_marker"] = bool(re.search(r"\b(thou|thee|thy|thine|hath|doth|hast)\b", text, re.I))
        results.append(item)
        save(f"evaluation_{state}.json", results)
        if (i + 1) % 8 == 0:
            print(f"EVAL {state} {i+1}/{len(rows)}", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    model_path = snapshot_download(MODEL, revision=REVISION, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if (OUT / "data.json").exists():
        data = json.loads((OUT / "data.json").read_text(encoding="utf-8"))
        train, test = data["train"], data["test"]
    else:
        train, test = prepare(tokenizer)
    save("config.json", dict(model=MODEL, revision=REVISION, seed=SEED, epochs=EPOCHS,
         train_per_adapter=TASK_LIMIT+32, utility_examples=TASK_LIMIT, alpaca_examples=32, max_tokens=LIMIT,
         gradient_accumulation=4, learning_rate=1e-4, rank=32, alpha=32,
         quantization="NF4 with BF16 compute", merge="exact additive rank-64 concatenation",
         versions={name: version(name) for name in ["torch", "transformers", "peft", "bitsandbytes"]}))
    if args.prepare_only:
        print("Prepared 160 training examples per adapter and 48 evaluation cases", flush=True)
        return
    print("Loading quantized Gemma", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, local_files_only=True, device_map={"": 0}, dtype=torch.bfloat16,
        attn_implementation="eager", quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16))
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                          gradient_checkpointing_kwargs={"use_reentrant": False})
    def config():
        return LoraConfig(task_type=TaskType.CAUSAL_LM, r=32, lora_alpha=32,
                          lora_dropout=0, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    model = get_peft_model(model, config(), adapter_name="style")
    model.add_adapter("math", config())
    print("Loaded. Allocated GPU GB", torch.cuda.memory_allocated()/1e9, flush=True)
    for name in ("style", "math"):
        file = OUT / "adapters" / name / "adapter_model.safetensors"
        if file.exists():
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file
            set_peft_model_state_dict(model, load_file(str(file)), adapter_name=name)
            print("Resumed saved", name, flush=True)
        else:
            train_adapter(model, name, train[name])
    model.eval()
    model.requires_grad_(False)
    model.gradient_checkpointing_disable()
    # Compare the simultaneous adapters and their exact low-rank concatenation.
    model.base_model.set_adapter(["style", "math"])
    probe = batch(test[0])
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        before = model(input_ids=probe["input_ids"], logits_to_keep=1).logits.float()
    model.add_weighted_adapter(["style", "math"], [1, 1], "merged", combination_type="cat")
    # PEFT initializes the combined adapter in the base compute dtype.
    # Preserve the original FP32 adapter tensors when concatenating.
    for layer in model.modules():
        if hasattr(layer, "lora_A") and "merged" in layer.lora_A:
            layer.lora_A["merged"].weight.data = torch.cat(
                [layer.lora_A[n].weight.data.float() * layer.scaling[n]
                 for n in ("style", "math")], dim=0)
            layer.lora_B["merged"].weight.data = torch.cat(
                [layer.lora_B[n].weight.data.float() for n in ("style", "math")], dim=1)
            assert layer.scaling["merged"] == 1
    model.set_adapter("merged")
    model.requires_grad_(False)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        after = model(input_ids=probe["input_ids"], logits_to_keep=1).logits.float()
    difference = (before-after).abs().max().item()
    exact = all(
        torch.equal(layer.lora_A["merged"].weight,
                    torch.cat([layer.lora_A[n].weight * layer.scaling[n]
                               for n in ("style", "math")], dim=0))
        and torch.equal(layer.lora_B["merged"].weight,
                        torch.cat([layer.lora_B[n].weight for n in ("style", "math")], dim=1))
        for layer in model.modules() if hasattr(layer, "lora_A") and "merged" in layer.lora_A)
    assert exact
    save("merge_verification.json", {"max_logit_difference": difference,
                                   "exact_concatenated_tensors": exact,
                                   "same_top_token": before.argmax(-1).item()==after.argmax(-1).item()})
    model.save_pretrained(OUT / "adapters", selected_adapters=["merged"])
    with model.disable_adapter():
        evaluate(model, tokenizer, test, "base")
    for state in ("style", "math", "merged"):
        model.set_adapter(state)
        model.requires_grad_(False)
        evaluate(model, tokenizer, test, state)
    print("Experiment complete", flush=True)


if __name__ == "__main__":
    main()
