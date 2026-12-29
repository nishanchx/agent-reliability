import json
import re
from pathlib import Path
from benchmark import Suggestion, verify


def words(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def retrieve(query, entries):
    query_words = words(query)
    scored = []
    for entry in entries:
        entry_words = words(entry["description"])
        union = query_words | entry_words
        score = len(query_words & entry_words) / len(union) if union else 0
        scored.append((score, entry))
    if not scored:
        return None
    scored.sort(key=lambda item: item[0], reverse=True)
    score, entry = scored[0]
    if score == 0 or (len(scored) > 1 and score == scored[1][0]):
        return None
    return entry


def recommend(query, observations, entries, require_evidence=True):
    entry = retrieve(query, entries)
    if entry is None:
        return None
    if not require_evidence:
        return entry["action"]
    suggestion = Suggestion(entry["action"], frozenset(entry["requires"]))
    return verify(suggestion, observations)


def compare(cases, entries):
    results = {}
    for mode in ("retrieval", "verified"):
        predictions = [
            recommend(case["query"], case["observations"], entries,
                      require_evidence=mode == "verified")
            for case in cases
        ]
        results[mode] = {
            "correct": sum(p == c["expected"] for p, c in zip(predictions, cases)),
            "total": len(cases),
            "answered": sum(p is not None for p in predictions),
            "unsupported_answers": sum(p is not None and c["expected"] is None
                                       for p, c in zip(predictions, cases)),
        }
    return results


if __name__ == "__main__":
    data = json.loads(Path(__file__).with_name("cases.json").read_text())
    print(json.dumps(compare(data["cases"], data["entries"]), indent=2))
