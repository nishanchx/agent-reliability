import json
import unittest
from pathlib import Path

from robustness import evaluate, robust_decide, terms

ROOT = Path(__file__).parent
ENTRIES = json.loads((ROOT / "policy_cases.json").read_text())["entries"]
CASES = json.loads((ROOT / "robustness_cases.json").read_text())["cases"]


class RobustnessTests(unittest.TestCase):
    def test_aliases(self):
        self.assertEqual(terms("Wireless notebook"), {"wifi", "laptop"})

    def test_paraphrase(self):
        self.assertEqual(robust_decide("authentication rejected", ["account locked"], ENTRIES)[0], "account_lock")

    def test_missing(self):
        self.assertIsNone(robust_decide("wireless notebook", [], ENTRIES)[0])

    def test_contradiction(self):
        self.assertIsNone(robust_decide("wireless notebook", ["wifi disabled", "wifi enabled"], ENTRIES)[0])

    def test_ambiguous(self):
        self.assertIsNone(robust_decide("signin passcode", ["account locked", "password expired"], ENTRIES)[0])

    def test_no_match(self):
        self.assertIsNone(robust_decide("headset crackles", ["disk full"], ENTRIES)[0])

    def test_invalid_k(self):
        with self.assertRaises(ValueError):
            robust_decide("wifi", [], ENTRIES, 0)

    def test_dataset_groups(self):
        self.assertEqual(len(CASES), 43)
        self.assertEqual(len({c["id"] for c in CASES}), len(CASES))
        result = evaluate(ENTRIES, CASES)
        for run in result.values():
            self.assertEqual(run["metrics"]["cases"], len(CASES))
            self.assertEqual(sum(m["cases"] for m in run["by_group"].values()), len(CASES))


if __name__ == "__main__":
    unittest.main()
