import json
import unittest
from pathlib import Path

from retrieval import compare, recommend, retrieve


DATA = json.loads(Path(__file__).with_name("cases.json").read_text())
ENTRIES = DATA["entries"]


class RetrievalTests(unittest.TestCase):
    def test_relevant_entry(self):
        self.assertEqual(retrieve("printer jobs", ENTRIES)["action"], "resume print queue")

    def test_no_match(self):
        self.assertIsNone(retrieve("unknown hardware", ENTRIES))

    def test_tie(self):
        self.assertIsNone(retrieve("printer login", [
            {"description": "printer"},
            {"description": "login"},
        ]))

    def test_missing_evidence(self):
        self.assertIsNone(recommend("printer jobs", [], ENTRIES))

    def test_matching_evidence(self):
        self.assertEqual(recommend("printer jobs", ["queue paused"], ENTRIES), "resume print queue")

    def test_empty_corpus(self):
        self.assertIsNone(retrieve("printer", []))

    def test_comparison(self):
        results = compare(DATA["cases"], ENTRIES)
        self.assertEqual(results["verified"]["correct"], 8)
        self.assertEqual(results["verified"]["unsupported_answers"], 0)
        self.assertGreater(results["retrieval"]["unsupported_answers"], 0)


if __name__ == "__main__":
    unittest.main()
