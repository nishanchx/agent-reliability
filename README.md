# Agent Reliability

A small experiment on how an AI troubleshooting agent can verify a suggested solution before returning it to the user.

The first version checks whether the required diagnostic evidence is available. If it isn't, the agent escalates instead of guessing.

## Run

Python 3.9+.

```bash
python benchmark.py
python -m unittest
```

Currently uses a few synthetic examples, not real tickets or an LLM. Next step is to test retrieval and more ambiguous cases.
