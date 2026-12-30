import json
import unittest
from pathlib import Path
from policy_eval import decide, evaluate, metrics, rank, valid

DATA = json.loads(Path(__file__).with_name("policy_cases.json").read_text())
ENTRIES = DATA["entries"]


class PolicyTests(unittest.TestCase):
    def test_no_overlap(self):
        self.assertEqual(decide("zzzz", [], ENTRIES, "topk-verified"), (None, "no_match"))

    def test_blocking_evidence(self):
        self.assertFalse(valid(ENTRIES[0], ["queue paused", "printer offline"]))

    def test_no_requirements(self):
        self.assertFalse(valid({"requires": []}, []))

    def test_missing_required_observation(self):
        self.assertFalse(valid(ENTRIES[1], ["printer offline"]))

    def test_fallback_to_supported_entry(self):
        case = DATA["cases"][15]
        self.assertEqual(decide(case["query"], case["observations"], ENTRIES, "topk-verified")[0], "account_expired")

    def test_multiple_supported_actions_escalate(self):
        case = DATA["cases"][18]
        self.assertEqual(decide(case["query"], case["observations"], ENTRIES, "topk-verified"), (None, "ambiguous_evidence"))

    def test_tied_candidates_at_cutoff(self):
        case = DATA["cases"][19]
        self.assertEqual(decide(case["query"], case["observations"], ENTRIES, "topk-verified", k=1)[0], "account_expired")

    def test_invalid_k(self):
        with self.assertRaises(ValueError):
            decide("test", [], ENTRIES, "topk-verified", k=0)

    def test_null_metric_denominator(self):
        self.assertIsNone(metrics([])["answer_precision"])

    def test_wrong_action_is_not_success(self):
        result = metrics([{"prediction":"a", "expected":"b"}])
        self.assertEqual(result["wrong_answers"], 1)
        self.assertEqual(result["correct"], 0)

    def test_deterministic_rank(self):
        self.assertEqual(rank("account login", ENTRIES), rank("account login", list(reversed(ENTRIES))))

    def test_dataset_ids_and_labels(self):
        ids = [c["id"] for c in DATA["cases"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all(c["expected"] is None or c["expected"] in {e["id"] for e in ENTRIES} for c in DATA["cases"]))

    def test_comparison(self):
        results = evaluate(DATA)
        self.assertEqual(results["retrieval"]["metrics"]["cases"], 24)
        self.assertLess(results["topk-verified"]["metrics"]["wrong_answers"], results["retrieval"]["metrics"]["wrong_answers"])
        self.assertGreater(results["topk-verified"]["metrics"]["correct"], results["top1-verified"]["metrics"]["correct"])


if __name__ == "__main__":
    unittest.main()
