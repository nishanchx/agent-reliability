import unittest
from benchmark import Suggestion, evaluate, verify


class VerificationTests(unittest.TestCase):
    def setUp(self):
        self.suggestion = Suggestion("resume queue", frozenset({"paused"}))

    def test_matching_evidence(self):
        self.assertEqual(verify(self.suggestion, ["paused"]), "resume queue")

    def test_missing_evidence(self):
        self.assertIsNone(verify(self.suggestion, []))

    def test_unrelated_evidence(self):
        self.assertIsNone(verify(self.suggestion, ["offline"]))

    def test_empty_requirements(self):
        self.assertIsNone(verify(Suggestion("unknown", frozenset()), []))

    def test_metrics(self):
        cases = [(self.suggestion, ["paused"], "resume queue"),
                 (self.suggestion, [], None)]
        self.assertEqual(evaluate(cases), {
            "cases": 2, "correct": 2, "answered": 1, "unsupported_answers": 0
        })


if __name__ == "__main__":
    unittest.main()
