"""Run retrieval, prompt construction, and evidence validation on synthetic cases.

The demo uses example vectors and simulated LLM responses.
"""

import json
from dataclasses import dataclass
from math import dist, sqrt


@dataclass(frozen=True)
class Case:
    case_id: str
    year: int
    ipc: str
    embedding: tuple[float, ...]
    filing_counts: tuple[int, ...]
    keywords: frozenset[str]
    label: int | None = None


def cosine(left, right):
    if len(left) != len(right):
        raise ValueError("Embedding dimensions must match")
    denominator = sqrt(sum(x * x for x in left) * sum(y * y for y in right))
    return sum(x * y for x, y in zip(left, right)) / denominator if denominator else 0.0


def filing_pattern(counts, window=5):
    recent = counts[-window:]
    total = sum(recent)
    normalized = tuple(count / total if total else 0.0 for count in recent)
    return (0.0,) * (window - len(recent)) + normalized


@dataclass(frozen=True)
class Weights:
    semantic: float = 0.72
    filings: float = 0.16
    keywords: float = 0.08
    ipc_subclass: float = 0.08
    ipc_section: float = 0.04


DEFAULT = Weights()


def retrieval_score(query, case, weights=DEFAULT):
    """Ranking signal, not a probability. The IPC bonus can push it above 1."""
    semantic = cosine(query.embedding, case.embedding)
    filings = 1.0 - min(1.0, dist(filing_pattern(query.filing_counts),
                                 filing_pattern(case.filing_counts)))
    union = query.keywords | case.keywords
    overlap = len(query.keywords & case.keywords) / len(union) if union else 0.0
    ipc_bonus = weights.ipc_subclass * (query.ipc[:4] == case.ipc[:4])
    ipc_bonus += weights.ipc_section * (query.ipc[:1] == case.ipc[:1])
    return (weights.semantic * semantic + weights.filings * filings
            + weights.keywords * overlap + ipc_bonus)


def retrieve(query, case_bank, k_per_class=1, *, weights=DEFAULT):
    if k_per_class < 1:
        raise ValueError("k_per_class must be at least 1")
    scored = [(case, retrieval_score(query, case, weights)) for case in case_bank
              if case.year < query.year and case.case_id != query.case_id
              and case.label in (0, 1)]
    ranked = sorted(scored, key=lambda item: (-item[1], item[0].case_id))
    selected = []
    for label in (0, 1):
        group = [item for item in ranked if item[0].label == label]
        selected.extend(group[:k_per_class])
    return sorted(selected, key=lambda item: (-item[1], item[0].case_id))


def build_prompt(query, retrieved):
    candidate = {
        "ipc": query.ipc,
        "year": query.year,
        "filing_counts": query.filing_counts,
        "keywords": sorted(query.keywords),
    }
    evidence = [
        {
            "case_id": case.case_id,
            "ipc": case.ipc,
            "year": case.year,
            "label": "emergent" if case.label == 1 else "non_emergent",
            "filing_counts": case.filing_counts,
            "keywords": sorted(case.keywords),
            "retrieval_score": round(score, 4),
        }
        for case, score in retrieved
    ]
    return (
        "Predict whether the candidate's filing count will rise next year. "
        "Compare the retrieved historical cases. Return one JSON object with "
        "prediction (emergent or non_emergent), reasoning_summary, and evidence_cases "
        "(a list of case IDs drawn only from retrieved_cases).\n"
        + json.dumps({"candidate": candidate, "retrieved_cases": evidence}, indent=2)
    )


def validate_response(raw, retrieved):
    response = json.loads(raw)
    if not isinstance(response, dict):
        raise ValueError("Response must be a JSON object")
    if response.get("prediction") not in ("emergent", "non_emergent"):
        raise ValueError("Invalid prediction label")
    reason = response.get("reasoning_summary")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("Missing reasoning summary")
    citations = response.get("evidence_cases")
    if not isinstance(citations, list) or not citations:
        raise ValueError("Expected at least one evidence case")
    allowed_ids = {case.case_id for case, _ in retrieved}
    for case_id in citations:
        if not isinstance(case_id, str) or case_id not in allowed_ids:
            raise ValueError(f"Evidence ID was not retrieved: {case_id}")
    return response


def main():
    query = Case("candidate", 2022, "A01B", (1.0, 0.1), (3, 5, 9),
                 frozenset({"sensor", "control"}))
    case_bank = [
        Case("past-growth", 2019, "A01B", (1.0, 0.2), (2, 4, 8),
             frozenset({"sensor", "control"}), 1),
        Case("past-flat", 2020, "A01C", (0.8, 0.2), (5, 5, 5),
             frozenset({"sensor", "farm"}), 0),
        Case("future-excluded", 2023, "A01B", query.embedding,
             query.filing_counts, query.keywords, 1),
    ]
    retrieved = retrieve(query, case_bank)
    for case, score in retrieved:
        print(f"{case.case_id}: label={case.label}, score={score:.4f}")
    print("\nPrompt:")
    print(build_prompt(query, retrieved))

    simulated = {
        "prediction": "emergent",
        "reasoning_summary": "The candidate's filing pattern is closer to past-growth.",
        "evidence_cases": ["past-growth"],
    }
    result = validate_response(json.dumps(simulated), retrieved)
    print("\nAccepted simulated response:", ", ".join(result["evidence_cases"]))
    invalid = {**simulated, "evidence_cases": ["past-growth", "future-excluded"]}
    try:
        validate_response(json.dumps(invalid), retrieved)
    except ValueError as error:
        print("Rejected simulated response:", error)
    else:
        raise AssertionError("An unknown evidence case must be rejected")


if __name__ == "__main__":
    main()
