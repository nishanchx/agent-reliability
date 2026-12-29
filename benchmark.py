from dataclasses import dataclass


@dataclass(frozen=True)
class Suggestion:
    action: str
    required_evidence: frozenset[str]


def verify(suggestion, observations):
    """Return an action only when its required evidence is present."""
    if not suggestion.required_evidence:
        return None
    if suggestion.required_evidence <= set(observations):
        return suggestion.action
    return None


def evaluate(cases):
    correct = answered = unsupported = 0
    for suggestion, observations, expected in cases:
        decision = verify(suggestion, observations)
        correct += decision == expected
        answered += decision is not None
        unsupported += decision is not None and expected is None
    return {"cases": len(cases), "correct": correct, "answered": answered,
            "unsupported_answers": unsupported}


if __name__ == "__main__":
    dns = Suggestion("check DNS settings", frozenset({"dns lookup failed"}))
    printer = Suggestion("resume print queue", frozenset({"queue paused"}))
    cases = [
        (dns, ["dns lookup failed"], dns.action),
        (dns, [], None),
        (printer, ["queue paused"], printer.action),
        (printer, ["dns lookup failed"], None),
    ]
    print(evaluate(cases))
