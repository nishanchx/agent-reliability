# Agent Reliability

Python toolkit for testing whether an AI troubleshooting agent has enough evidence to suggest a solution or should escalate to a human.

Currently uses keyword-based retrieval and checks the required diagnostic evidence for each suggested fix.

## Run

```bash
python retrieval.py
python -m unittest
```

On eight synthetic cases, retrieval alone got four decisions right. Adding the evidence check got eight right. This is a small controlled test, not a real-world LLM benchmark.
