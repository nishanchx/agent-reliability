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

The data is manually constructed, with known diagnostic facts and illustrative labels. These results test decision logic, not actual repair success or LLM performance. The next experiment tests paraphrases and noisy observations.

## Robustness checks

```bash
python robustness.py --output robustness_report.json
```

43 synthetic inputs: eight issue types with paraphrases, missing evidence, contradictory readings, irrelevant observations and flipped observations, plus three controls.

| Policy | Correct | Wrong answers | Coverage |
| --- | ---: | ---: | ---: |
| Retrieval only | 23/43 | 8 | 23.3% |
| Top-3 + verification | 31/43 | 0 | 9.3% |
| Alias + top-3 verification | 43/43 | 0 | 37.2% |

Aliases map common troubleshooting terms before ranking. Evidence checks are unchanged. The vocabulary and test queries were designed together, so the perfect result is a controlled regression check, not evidence of generalization. Incorrect diagnostic facts that look internally consistent remain a risk. No LLM calls or real tickets are used.

## New wording and observation trust

Run `python holdout.py --output holdout_report.json` to compare frozen retrieval policies on 32 additional synthetic cases.

| Policy | Correct | Wrong answers | Candidate recall |
| --- | ---: | ---: | ---: |
| Lexical + evidence | 17/32 | 8 | 56.25% |
| Alias + evidence | 17/32 | 8 | 56.25% |
| Alias + diagnostic-only evidence | 25/32 | 0 | 56.25% |

Both retrieval methods miss seven resolvable cases. Filtering reported-only observations prevents eight unsupported answers in this constructed dataset. Source labels are simulated, not authenticated; incorrect diagnostic readings can still cause failures. The query author knew the previous vocabulary, and the dataset is not an independent benchmark.

To evaluate model outputs, supply a JSONL file with one `{"id": "printer_queue-a", "prediction": "printer_queue"}` record for every case (use JSON null to abstain). Run `python holdout.py --predictions predictions.jsonl`. This compares raw predicted IDs with diagnostic-only validation. No model was run for the results above.

## Character-level retrieval

Run `python semantic_baseline.py --output char_report.json`. The index uses character 3–5 grams, TF-IDF and cosine similarity, fitted only on the existing knowledge base descriptions. It uses the same 32 synthetic cases and top-3 cutoff as the previous experiment.

| Policy | Correct | Wrong answers | Candidate recall |
| --- | ---: | ---: | ---: |
| Alias + diagnostic-only | 25/32 | 0 | 56.25% |
| Character + all evidence | 22/32 | 8 | 87.5% |
| Character + diagnostic-only | 30/32 | 0 | 87.5% |

Better retrieval recovers five missed resolutions, but cannot compensate for unreliable observations. This is a comparison on reused synthetic data, not an independent test or a semantic embedding model.

Export inputs for an offline model run with `python model_prompts.py --output prompts.jsonl`. Prompts omit case IDs, labels and groups; keep the outer ID to join responses. Save parsed outputs as prediction JSONL and evaluate using `holdout.py --predictions predictions.jsonl`. No model inference has been run yet.
