"""Compare character-level retrieval with the frozen lexical baseline."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re

from holdout import evaluate as frozen_evaluate, validated
from policy_eval import metrics


def ngrams(text):
    normalized = " " + " ".join(re.findall(r"[a-z0-9]+", text.lower())) + " "
    return Counter(normalized[i:i+n] for n in (3, 4, 5)
                   for i in range(len(normalized)-n+1))


class CharIndex:
    """TF-IDF cosine index fitted only on the knowledge base descriptions."""
    def __init__(self, entries):
        self.entries = list(entries)
        counts = [ngrams(e["description"]) for e in self.entries]
        df = Counter(g for c in counts for g in c)
        self.idf = {g: math.log((1+len(counts))/(1+d))+1 for g, d in df.items()}
        self.vectors = [self.vector(c) for c in counts]

    def vector(self, counts):
        raw = {g: (1+math.log(n))*self.idf[g] for g, n in counts.items() if g in self.idf}
        norm = math.sqrt(sum(v*v for v in raw.values()))
        return {g: v/norm for g, v in raw.items()} if norm else {}

    def rank(self, query, k=3):
        if k < 1:
            raise ValueError("k must be positive")
        q = self.vector(ngrams(query))
        scored = [(sum(v*q.get(g, 0) for g, v in doc.items()), e["id"])
                  for e, doc in zip(self.entries, self.vectors)]
        scored = sorted((s, i) for s, i in scored if s > 0)
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        if not scored:
            return []
        cutoff = scored[min(k, len(scored))-1][0]
        return [i for s, i in scored if s >= cutoff]


def compare(entries, cases, k=3):
    index = CharIndex(entries)
    result = frozen_evaluate(entries, cases, k)
    for name in ("char", "char-trusted"):
        decisions = []
        for c in cases:
            pool = index.rank(c["query"], k)
            eligible = [i for i in pool if validated(i, c["observations"], entries,
                        name == "char-trusted")]
            decisions.append({"id": c["id"], "group": c["group"], "expected": c["expected"],
                              "prediction": eligible[0] if len(eligible) == 1 else None,
                              "candidate_hit": c["expected"] in pool if c["expected"] else None})
        resolvable = [d for d in decisions if d["expected"] is not None]
        result[name] = {"metrics": metrics(decisions),
                        "candidate_recall": sum(d["candidate_hit"] for d in resolvable)/len(resolvable)
                        if resolvable else None, "decisions": decisions,
                        "by_group": {g: metrics([d for d in decisions if d["group"] == g])
                                     for g in sorted({d["group"] for d in decisions})}}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = Path(__file__).parent
    entries = json.loads((root/"policy_cases.json").read_text())["entries"]
    cases = json.loads((root/"holdout_cases.json").read_text())["cases"]
    result = compare(entries, cases, args.k)
    print(json.dumps({p: {k: r[k] for k in ("metrics", "candidate_recall")} for p, r in result.items()}, indent=2))
    if args.output:
        args.output.write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
