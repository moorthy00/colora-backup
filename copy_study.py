"""Check for copy errors that appear only after merging the two toy adapters."""

import argparse
import json
from pathlib import Path

from audit import STATES, evaluate

SEEDS = (0, 1, 2, 3, 4)
ROOT = Path(__file__).resolve().parent / "copy_runs"


def analyze(seed, rows):
    audit = evaluate(rows)
    copies = [r for r in rows if r["task"] == "copy"]
    if not copies:
        raise ValueError("At least one copy case is required")
    eligible = [r for r in copies if all(r[k] == r["expected"] for k in STATES[:3])]
    errors = [r for r in eligible if r["merged"] != r["expected"]]
    return {
        "seed": seed,
        "correct_by_task": audit["correct_by_task"],
        "eligible_copies": len(eligible),
        "merge_only_errors": errors,
        "perfect_controls_and_imperfect_merge": len(eligible) == len(copies) and bool(errors),
        "closed_ticket_review_ids": audit["protected_review_ids"],
    }


def study(runs):
    results = []
    reference = None
    for seed, rows in runs.items():
        result = analyze(seed, rows)
        cases = {r["id"]: (r["task"], r["expected"]) for r in rows}
        if reference is None:
            reference = cases
        elif cases != reference:
            raise ValueError(f"Different test cases or targets in seed {seed}")
        results.append(result)
    if not results:
        raise ValueError("No runs supplied")
    return {
        "seeds_with_pattern": [r["seed"] for r in results if r["perfect_controls_and_imperfect_merge"]],
        "eligible_copy_trials": sum(r["eligible_copies"] for r in results),
        "merge_only_copy_errors": sum(len(r["merge_only_errors"]) for r in results),
        "closed_ticket_reviews": sum(len(r["closed_ticket_review_ids"]) for r in results),
        "runs": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Retrain and compare every prediction")
    parser.add_argument("--save", action="store_true", help="Write copy_runs/summary.json")
    args = parser.parse_args()
    runs = {}
    for seed in SEEDS:
        path = ROOT / f"seed-{seed}.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if args.verify:
            from demo import experiment
            if experiment(seed) != rows:
                raise RuntimeError(f"Predictions differ for seed {seed}")
            print(f"Verified all {len(rows)} rows for seed {seed}", flush=True)
        runs[seed] = rows
    summary = study(runs)
    if args.save:
        (ROOT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("Exact copy scores")
    print("Seed" + "".join(f"{s:>10}" for s in STATES))
    for result in summary["runs"]:
        counts = result["correct_by_task"]["copy"]
        scores = [f"{counts[s]}/{counts['total']}" for s in STATES]
        print(f"{result['seed']:>4}" + "".join(f"{score:>10}" for score in scores))
        for failure in result["merge_only_errors"]:
            print(f"     {failure['id']} {failure['merged']} (expected {failure['expected']})")
    print("Seeds with perfect controls and a copy regression:", summary["seeds_with_pattern"])
    print(f"New errors on previously correct copies: {summary['merge_only_copy_errors']}"
          f"/{summary['eligible_copy_trials']}")
    print("Closed tickets needing review:", summary["closed_ticket_reviews"])


if __name__ == "__main__":
    main()
