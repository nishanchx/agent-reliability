"""Evaluate lexical aliases and evidence checks under controlled input noise."""
import argparse
import json
from pathlib import Path

from policy_eval import decide, metrics, valid
from retrieval import words

ALIASES = {"authentication": "login", "signin": "login", "passcode": "password",
           "wireless": "wifi", "notebook": "laptop", "browser": "browser",
           "webpage": "website", "webpages": "website", "hostname": "domain",
           "spooler": "queue", "printout": "printing", "printouts": "printing",
           "drive": "disk", "capacity": "storage", "installer": "installation",
           "program": "application", "outdated": "old", "release": "version"}


def terms(text):
    return {ALIASES.get(token, token) for token in words(text)}


def robust_decide(query, observations, entries, k=3):
    if k < 1:
        raise ValueError("k must be positive")
    q = terms(query)
    ranked = []
    for entry in entries:
        d = terms(entry["description"])
        overlap = len(q & d)
        if overlap:
            ranked.append((overlap / len(q | d), entry))
    ranked.sort(key=lambda x: (-x[0], x[1]["id"]))
    if not ranked:
        return None, "no_match"
    # Include ties, and never let a lexical match override evidence.
    cutoff = ranked[min(k, len(ranked)) - 1][0]
    eligible = [e for score, e in ranked if score >= cutoff and valid(e, observations)]
    if len(eligible) != 1:
        return None, "missing_or_ambiguous_evidence"
    return eligible[0]["id"], "verified"


def evaluate(entries, cases, k=3):
    results = {}
    for name in ("retrieval", "topk-verified", "alias-verified"):
        rows = []
        for c in cases:
            if name == "alias-verified":
                pred, reason = robust_decide(c["query"], c["observations"], entries, k)
            else:
                pred, reason = decide(c["query"], c["observations"], entries, name, k)
            rows.append({"id": c["id"], "group": c["group"], "expected": c["expected"],
                         "prediction": pred, "reason": reason})
        results[name] = {"metrics": metrics(rows),
                         "by_group": {g: metrics([r for r in rows if r["group"] == g])
                                      for g in sorted({r["group"] for r in rows})},
                         "decisions": rows}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = Path(__file__).parent
    entries = json.loads((root / "policy_cases.json").read_text())["entries"]
    cases = json.loads((root / "robustness_cases.json").read_text())["cases"]
    result = evaluate(entries, cases, args.k)
    print(json.dumps({n: r["metrics"] for n, r in result.items()}, indent=2))
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
