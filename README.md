# Agent Reliability

Python toolkit for testing whether an AI troubleshooting agent has enough evidence to suggest a solution or should escalate to a human.

Currently uses keyword-based retrieval and checks the required diagnostic evidence for each suggested fix.

## Run

```bash
python retrieval.py
python -m unittest
```

On eight synthetic cases, retrieval alone got four decisions right. Adding the evidence check got eight right. This is a small controlled test, not a real-world LLM benchmark.

## Policy comparison

```bash
python policy_eval.py --k 3 --output report.json
python -m unittest
```

The second dataset contains 24 synthetic cases with missing, conflicting and ambiguous observations. It compares three policies using the same inputs.

| Policy | Correct decisions | Wrong answers | Coverage |
| --- | ---: | ---: | ---: |
| Retrieval only | 9/24 | 13 | 79.2% |
| Top-1 + verification | 18/24 | 0 | 25.0% |
| Top-3 + verification | 23/24 | 0 | 45.8% |

Top-k checks more than one candidate and escalates when multiple candidates are supported. The one remaining missed resolution has no keyword overlap with the relevant entry. Ties at the cutoff are included. The report includes per-case predictions, reasons and group-level metrics.

The data is manually constructed, with known diagnostic facts and illustrative labels. These results test decision logic, not actual repair success or LLM performance. A separate dataset with paraphrased queries and noisy observations is needed before drawing broader conclusions.
