from __future__ import annotations

import re


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9][a-z0-9\-]*", text.lower())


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


def jaccard_similarity(prediction: str, reference: str) -> float:
    """Token-set intersection over union: penalizes both missing terms and noisy bloat."""
    pred_set = set(_tokens(prediction))
    ref_set = set(_tokens(reference))
    if not pred_set and not ref_set:
        return 1.0
    if not pred_set or not ref_set:
        return 0.0
    return len(pred_set & ref_set) / len(pred_set | ref_set)


def rouge_l_f1(prediction: str, reference: str) -> float:
    """Longest Common Subsequence F1: captures ordered phrasing and clause preservation."""
    pred = _tokens(prediction)
    ref = _tokens(reference)
    if not pred or not ref:
        return 0.0

    # Standard DP for LCS length (O(m*n), fast for short answers)
    prev = [0] * (len(ref) + 1)
    for p_tok in pred:
        curr = [0] * (len(ref) + 1)
        for j, r_tok in enumerate(ref, start=1):
            if p_tok == r_tok:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(prev[j], curr[j - 1])
        prev = curr

    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    precision = lcs / len(pred)
    recall = lcs / len(ref)
    return 2 * precision * recall / (precision + recall)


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
