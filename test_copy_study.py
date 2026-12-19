import json
import unittest

from copy_study import ROOT, SEEDS, study


class TestCopyStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = {
            seed: [json.loads(line) for line in
                   (ROOT / f"seed-{seed}.jsonl").read_text(encoding="utf-8").splitlines()]
            for seed in SEEDS
        }

    def test_recorded_scores(self):
        result = study(self.runs)
        self.assertEqual(result, json.loads((ROOT / "summary.json").read_text(encoding="utf-8")))
        self.assertEqual(result["seeds_with_pattern"], [1, 2, 4])
        self.assertEqual(result["eligible_copy_trials"], 175)
        self.assertEqual(result["merge_only_copy_errors"], 5)
        self.assertEqual(result["closed_ticket_reviews"], 0)
        for run in result["runs"]:
            correct = run["correct_by_task"]
            self.assertEqual(correct["double"]["math"], 10)
            self.assertEqual(correct["formal"]["style"], 10)
            self.assertEqual(correct["protected"]["total"], 55)

    def test_a_preexisting_mistake_does_not_count(self):
        rows = [dict(r) for r in self.runs[4]]
        error = next(r for r in rows if r["id"] == "gold open copy 9 =")
        self.assertEqual([error[k] for k in ("base", "math", "style", "merged")],
                         ["9", "9", "9", "18"])
        error["math"] = "18"
        result = study({4: rows})
        self.assertEqual(result["eligible_copy_trials"], 34)
        self.assertEqual(result["merge_only_copy_errors"], 0)
        self.assertFalse(result["seeds_with_pattern"])

    def test_different_test_sets_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Different test cases"):
            study({0: self.runs[0], 1: self.runs[1][1:]})


if __name__ == "__main__":
    unittest.main()
