import json
from pathlib import Path
import tempfile
import unittest

from semantic_baseline import CharIndex, compare
from model_prompts import make_prompt, parse_output, export

ROOT = Path(__file__).parent
ENTRIES = json.loads((ROOT/"policy_cases.json").read_text())["entries"]
CASES = json.loads((ROOT/"holdout_cases.json").read_text())["cases"]


class TestCharIndex(unittest.TestCase):
    def test_spelling_variation(self):
        index = CharIndex([{"id": "a", "description": "printer queue stalled"},
                           {"id": "b", "description": "wireless adapter"}])
        self.assertEqual(index.rank("prnter queues", 1), ["a"])

    def test_empty_and_invalid_k(self):
        index = CharIndex(ENTRIES)
        self.assertEqual(index.rank(""), [])
        with self.assertRaises(ValueError):
            index.rank("printer", 0)

    def test_ties(self):
        index = CharIndex([{"id": i, "description": "printer"} for i in ("b", "a")])
        self.assertEqual(index.rank("printer", 1), ["a", "b"])

    def test_full_comparison(self):
        results = compare(ENTRIES, CASES)
        for row in results.values():
            self.assertEqual(len(row["decisions"]), len(CASES))
            self.assertTrue(0 <= row["candidate_recall"] <= 1)


class TestModelPrompts(unittest.TestCase):
    def test_no_gold_label_or_metadata(self):
        case = dict(CASES[0], expected="SECRET_EXPECTED", group="SECRET_GROUP", id="SECRET_ID")
        prompt = make_prompt(ENTRIES, case)
        for marker in ("SECRET_EXPECTED", "SECRET_GROUP", "SECRET_ID"):
            self.assertNotIn(marker, prompt)

    def test_parse(self):
        self.assertIsNone(parse_output('{"prediction":null}', ENTRIES))
        self.assertEqual(parse_output(json.dumps({"prediction": ENTRIES[0]["id"]}), ENTRIES),
                         ENTRIES[0]["id"])
        for raw in ('{"prediction":"unknown"}', '{"prediction":[]}', '{"prediction":null,"extra":1}', 'sorry'):
            with self.assertRaises(ValueError):
                parse_output(raw, ENTRIES)

    def test_export_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"prompts.jsonl"
            export(ENTRIES, CASES, path)
            rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual([r["id"] for r in rows], [c["id"] for c in CASES])
        self.assertTrue(all(set(r) == {"id", "prompt"} for r in rows))


if __name__ == "__main__":
    unittest.main()
