import json
import tempfile
import unittest
from pathlib import Path

from holdout import candidates, evaluate, load_predictions, validated

ROOT = Path(__file__).parent
ENTRIES = json.loads((ROOT / "policy_cases.json").read_text())["entries"]
CASES = json.loads((ROOT / "holdout_cases.json").read_text())["cases"]


class HoldoutTests(unittest.TestCase):
    def test_dataset_ids_unique(self):
        self.assertEqual(len({c["id"] for c in CASES}), 32)

    def test_reported_observation_is_not_verified(self):
        obs = [{"fact": "queue paused", "source": "reported"}]
        self.assertEqual(validated("printer_queue", obs, ENTRIES), "printer_queue")
        self.assertIsNone(validated("printer_queue", obs, ENTRIES, True))

    def test_diagnostic_conflict_blocks(self):
        obs = [{"fact": x, "source": "diagnostic"} for x in ("queue paused", "printer offline")]
        self.assertIsNone(validated("printer_queue", obs, ENTRIES, True))

    def test_unknown_action(self):
        self.assertIsNone(validated("arbitrary_action", [], ENTRIES))

    def test_zero_k(self):
        with self.assertRaises(ValueError):
            candidates("printer", ENTRIES, 0)

    def test_all_policies_account_for_cases(self):
        results = evaluate(ENTRIES, CASES)
        for run in results.values():
            self.assertEqual(run["metrics"]["cases"], len(CASES))
        self.assertEqual(results["alias-trusted"]["by_group"]["unconfirmed"]["wrong_answers"], 0)

    def test_external_predictions_complete(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "pred.jsonl"
            path.write_text("".join(json.dumps({"id": c["id"], "prediction": None})+"\n" for c in CASES))
            p = load_predictions(path, CASES, ENTRIES)
            self.assertEqual(len(p), len(CASES))
            self.assertEqual(evaluate(ENTRIES, CASES, external=p)["external"]["metrics"]["answered"], 0)
            path.write_text("")
            with self.assertRaises(ValueError):
                load_predictions(path, CASES, ENTRIES)

    def test_external_duplicate_id(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "pred.jsonl"
            path.write_text("\n".join(json.dumps({"id": CASES[0]["id"], "prediction": None}) for _ in CASES))
            with self.assertRaises(ValueError):
                load_predictions(path, CASES, ENTRIES)
