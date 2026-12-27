from __future__ import annotations

import re


def recall_at_k(retrieved_doc_ids: list[str], expected_doc_ids: list[str], k: int) -> float:
    if not expected_doc_ids:
        return 1.0
    top_k = set(retrieved_doc_ids[:k])
    hits = sum(1 for d in expected_doc_ids if d in top_k)
    return hits / len(expected_doc_ids)


def reciprocal_rank(retrieved_doc_ids: list[str], expected_doc_ids: list[str]) -> float:
    expected = set(expected_doc_ids)
    for idx, doc_id in enumerate(retrieved_doc_ids, start=1):
        if doc_id in expected:
            return 1.0 / idx
    return 0.0


def fact_coverage(text: str, expected_facts: list[str]) -> float:
    if not expected_facts:
        return 1.0
    lowered = text.lower()
    hits = sum(1 for fact in expected_facts if fact.lower() in lowered)
    return hits / len(expected_facts)


def extract_citations(answer: str) -> list[str]:
    return re.findall(r"\[([A-Z]+-\d+)\]", answer)


def has_valid_citation(answer: str, expected_doc_ids: list[str]) -> bool:
    cited = set(extract_citations(answer))
    return any(doc_id in cited for doc_id in expected_doc_ids)


def is_abstention(answer: str) -> bool:
    lowered = answer.lower()
    markers = (
        "not covered",
        "insufficient evidence",
        "cannot answer",
        "not found in the provided",
        "no information",
    )
    return any(marker in lowered for marker in markers)
