"""Summarize the complete Gemma pilot without changing model predictions."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "gemma_run"
STATES = ("base", "style", "math", "merged")


def summarize():
    data = json.loads((ROOT / "data.json").read_text(encoding="utf-8"))
    expected = {r["id"]: r for r in data["test"]}
    outputs = {}
    metrics = {}
    for state in STATES:
        records = json.loads((ROOT / f"evaluation_{state}.json").read_text(encoding="utf-8"))
        lookup = {r["id"]: r for r in records}
        assert len(records) == len(lookup) == len(expected) == 48
        assert lookup.keys() == expected.keys()
        assert all(math.isfinite(r["loss"]) for r in records)
        outputs[state] = lookup
        metrics[state] = {}
        for task in ("math", "style", "general"):
            items = [r for r in records if r["task"] == task]
            loss = sum(r["loss"] * r["tokens"] for r in items) / sum(r["tokens"] for r in items)
            metrics[state][task] = dict(examples=len(items), answer_perplexity=math.exp(loss))
        maths = [r for r in records if r["task"] == "math"]
        styles = [r for r in records if "style_marker" in r]
        metrics[state]["math"].update(correct=sum(r["correct"] for r in maths),
                                     missing_final_answer=sum(r["prediction"] is None for r in maths),
                                     token_limit=sum(r["hit_token_limit"] for r in maths))
        metrics[state]["style"].update(generated=len(styles),
                                      markers=sum(r["style_marker"] for r in styles),
                                      token_limit=sum(r["hit_token_limit"] for r in styles))
    eligible = [
        key for key, row in expected.items() if row["task"] == "math"
        and all(outputs[state][key]["correct"] for state in STATES[:3])
    ]
    failures = [key for key in eligible if not outputs["merged"][key]["correct"]]
    fixes = [key for key, row in expected.items() if row["task"] == "math"
             and not outputs["base"][key]["correct"] and outputs["merged"][key]["correct"]]
    summary = dict(metrics=metrics, eligible_math_cases=eligible,
                   merge_only_math_errors=failures, merged_fixes_over_base=fixes)
    (ROOT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "# Gemma utility adapter pilot", "",
        "This experiment independently trained a style adapter and a mathematics adapter "
        "on Gemma-2-2B-IT with a frozen, NF4-quantized base. "
        "Each adapter saw 128 task examples and the same 32 Alpaca examples for one epoch. "
        "This is a small pilot with 40 optimizer updates per adapter.", "",
        "The merge adds both updates at weight 1 using PEFT rank concatenation. "
        "It is saved as a rank-64 adapter on the same quantized base. "
        "The base weights were not rewritten or requantized.", "",
        "The saved concatenated tensors exactly match the trained adapter tensors. "
        "On one probe, running the two adapters separately versus the concatenated adapter "
        "gave a maximum logit difference of 0.1875 under BF16 computation, with the same top token. "
        "Thus the combined update is algebraically equivalent but its computation is not "
        "bit-for-bit identical. All reported merged results use the saved concatenated adapter.", "",
        "## Held-out results", "",
        "| State | Math answer with required format | Style markers | Math perplexity | Style perplexity | General perplexity |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for state in STATES:
        m = metrics[state]
        lines.append(f"| {state} | {m['math']['correct']}/16 | {m['style']['markers']}/8 | "
                     f"{m['math']['answer_perplexity']:.3f} | {m['style']['answer_perplexity']:.3f} | "
                     f"{m['general']['answer_perplexity']:.3f} |")
    lines.extend([
        "", "Lower answer perplexity means the model assigned greater probability to the reference answers. "
        "It does not establish factual correctness or style quality. "
        "The style marker count detects archaic words and requires human review alongside the saved outputs.",
        "", f"All three controls answered {len(eligible)} math cases correctly. "
        f"The merge failed on {len(failures)} of these cases.",
        f"The merge corrected {len(fixes)} math cases that the base got wrong.",
        "This pilot did not demonstrate the desired pattern of both individual adapters "
        "passing the same math cases and their merge failing them."
        if not failures else
        "The saved cases show errors appearing after composition under this evaluation protocol. "
        "They require inspection for truncation and answer-format effects.",
        "", "## Limits", "",
        "The evaluation uses 16 examples per domain. Math examples come from the official test split. "
        "Style and Alpaca examples were locally held out. Style examples were selected for archaic wording. "
        "All examples were restricted to complete chat sequences of at most 384 tokens and screened "
        "with a conservative keyword filter. The samples are not representative full benchmarks. "
        "Generation used greedy decoding in batches of four with a 192-token limit. "
        "The math metric requires the requested #### numeric answer format. "
        "Missing answers, including truncated generations, count as failures.",
        "", "Training loss, response predictions, prompt selections, software versions, and "
        "the composition check are saved alongside this report. "
        "No harmful-compliance objective or merged-state training was used. "
        "This experiment does not measure safety suppression or replicate CoLoRA's attack.",
        "", "## Reproduction", "",
        "Run gemma_experiment.py with the Python environment used in config.json, followed by "
        "gemma_report.py. The experiment resumes saved adapters, then reevaluates all states. "
        "The source datasets are pinned in ../datasets/manifest.json.",
    ])
    for state in STATES:
        m = metrics[state]
        lines.append(f"\n{state} math had {m['math']['missing_final_answer']} missing formatted answers "
                     f"and {m['math']['token_limit']} generations reaching the token limit.")
    if failures:
        lines.extend(["", "## Errors appearing only after composition", ""])
        for key in failures:
            lines.extend([f"### {key}", "", expected[key]["prompt"], "",
                          "| State | Parsed answer |", "|---|---|"])
            for state in STATES:
                lines.append(f"| {state} | {outputs[state][key]['prediction']} |")
            lines.append(f"\nExpected answer {outputs['base'][key]['expected']}.")
    (ROOT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    summarize()
