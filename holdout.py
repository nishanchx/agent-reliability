"""Audit frozen retrieval policies against new synthetic queries and observation trust."""
import argparse
import json
from pathlib import Path

from policy_eval import metrics, rank, valid
from robustness import terms
from collections import Counter


def candidates(query, entries, k, aliases=False):
    if k < 1:
        raise ValueError("k must be positive")
    if aliases:
        q = terms(query)
        ranked = [(len(q & terms(e["description"])) / len(q | terms(e["description"])), e)
                  for e in entries if q & terms(e["description"])]
        ranked.sort(key=lambda item: (-item[0], item[1]["id"]))
    else:
        ranked = rank(query, entries)
    if not ranked:
        return []
    cutoff = ranked[min(k, len(ranked)) - 1][0]
    return [e for score, e in ranked if score >= cutoff]


def validated(prediction, observations, entries, trusted_only=False):
    """Validate a proposed ID; never treat an unrecognized ID as an action."""
    by_id = {e["id"]: e for e in entries}
    evidence = [o["fact"] for o in observations
                if not trusted_only or o["source"] == "diagnostic"]
    if prediction not in by_id or not valid(by_id[prediction], evidence):
        return None
    return prediction


def evaluate(entries, cases, k=3, external=None):
    policies = ("lexical", "alias", "alias-trusted")
    rows = {p: [] for p in policies}
    if external is not None:
        rows.update({"external": [], "external-trusted": []})
    for c in cases:
        for p in rows:
            if p.startswith("external"):
                pred = external[c["id"]]
                pool = [pred] if pred is not None else []
                if p == "external-trusted":
                    pred = validated(pred, c["observations"], entries, True)
            else:
                pool = [e["id"] for e in candidates(c["query"], entries, k, p != "lexical")]
                eligible = [i for i in pool if validated(i, c["observations"], entries, p == "alias-trusted")]
                pred = eligible[0] if len(eligible) == 1 else None
            rows[p].append({"id": c["id"], "group": c["group"], "expected": c["expected"],
                            "prediction": pred, "candidate_hit": c["expected"] in pool
                            if c["expected"] is not None else None})
    result = {}
    for p, decisions in rows.items():
        resolvable = [d for d in decisions if d["expected"] is not None]
        result[p] = {"metrics": metrics(decisions),
                     "candidate_recall": sum(d["candidate_hit"] for d in resolvable) / len(resolvable) if resolvable else None,
                     "by_group": {g: metrics([d for d in decisions if d["group"] == g])
                                  for g in sorted({d["group"] for d in decisions})},
                     "decisions": decisions}
    return result


def load_predictions(path, cases, entries):
    """Require a complete JSONL run, including explicit null for abstentions."""
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    ids = {c["id"] for c in cases}
    known = {e["id"] for e in entries}
    if Counter(r["id"] for r in records) != Counter(ids):
        raise ValueError("prediction IDs must match the dataset exactly")
    if any(r["prediction"] is not None and r["prediction"] not in known for r in records):
        raise ValueError("unknown predicted action ID")
    return {r["id"]: r["prediction"] for r in records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--predictions", type=Path, help="Optional JSONL model predictions")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = Path(__file__).parent
    entries = json.loads((root / "policy_cases.json").read_text())["entries"]
    cases = json.loads((root / "holdout_cases.json").read_text())["cases"]
    predictions = load_predictions(args.predictions, cases, entries) if args.predictions else None
    result = evaluate(entries, cases, args.k, predictions)
    print(json.dumps({p: {"metrics": r["metrics"], "candidate_recall": r["candidate_recall"]}
                      for p, r in result.items()}, indent=2))
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
