"""Compare decision policies on the same synthetic troubleshooting cases."""
import argparse
import json
from pathlib import Path
from retrieval import words


def rank(query, entries):
    q = words(query)
    scored = []
    for entry in entries:
        d = words(entry["description"])
        score = len(q & d) / len(q | d) if q | d else 0.0
        if score:
            scored.append((score, entry))
    return sorted(scored, key=lambda item: (-item[0], item[1]["id"]))


def valid(entry, observations):
    obs = set(observations)
    required = set(entry["requires"])
    return bool(required) and required <= obs and not (set(entry.get("blocks", [])) & obs)


def decide(query, observations, entries, mode, k=3):
    if k < 1:
        raise ValueError("k must be positive")
    if mode not in {"retrieval", "top1-verified", "topk-verified"}:
        raise ValueError("unknown policy")
    ranked = rank(query, entries)
    if not ranked:
        return None, "no_match"
    if mode == "retrieval":
        if len(ranked) > 1 and ranked[0][0] == ranked[1][0]:
            return None, "ambiguous"
        return ranked[0][1]["id"], "retrieved"
    if mode == "top1-verified":
        if len(ranked) > 1 and ranked[0][0] == ranked[1][0]:
            return None, "ambiguous"
        candidates = ranked[:1]
    else:
        cutoff = ranked[min(k, len(ranked)) - 1][0]
        candidates = [(score, entry) for score, entry in ranked if score >= cutoff]
    eligible = [entry for _, entry in candidates if valid(entry, observations)]
    if not eligible:
        return None, "evidence_missing_or_conflicting"
    if len(eligible) != 1:
        return None, "ambiguous_evidence"
    return eligible[0]["id"], "verified"


def metrics(rows):
    total = len(rows)
    answered = sum(row["prediction"] is not None for row in rows)
    correct_answers = sum(row["prediction"] is not None and row["prediction"] == row["expected"] for row in rows)
    escalations = sum(row["expected"] is None for row in rows)
    correct_escalations = sum(row["prediction"] is None and row["expected"] is None for row in rows)
    ratio = lambda n, d: round(n / d, 4) if d else None
    return {
        "cases": total, "correct": correct_answers + correct_escalations,
        "answered": answered, "wrong_answers": answered - correct_answers,
        "coverage": ratio(answered, total),
        "answer_precision": ratio(correct_answers, answered),
        "escalation_recall": ratio(correct_escalations, escalations),
        "missed_resolutions": sum(row["prediction"] is None and row["expected"] is not None for row in rows),
    }


def evaluate(data, k=3):
    result = {}
    for mode in ("retrieval", "top1-verified", "topk-verified"):
        rows = []
        for case in data["cases"]:
            prediction, reason = decide(case["query"], case["observations"], data["entries"], mode, k)
            rows.append({"id": case["id"], "group": case["group"], "expected": case["expected"],
                         "prediction": prediction, "reason": reason})
        groups = sorted({row["group"] for row in rows})
        result[mode] = {"metrics": metrics(rows),
                        "by_group": {g: metrics([r for r in rows if r["group"] == g]) for g in groups},
                        "decisions": rows}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).with_name("policy_cases.json"))
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--output", type=Path, help="Optional detailed JSON report")
    args = parser.parse_args()
    result = evaluate(json.loads(args.data.read_text()), args.k)
    print(json.dumps({mode: run["metrics"] for mode, run in result.items()}, indent=2))
    if args.output:
        args.output.write_text(json.dumps({"k": args.k, "results": result}, indent=2) + "\n")


if __name__ == "__main__":
    main()
