from __future__ import annotations

import re


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9][a-z0-9\-]*", text.lower())


def recall_at_k(retrieved_doc_ids: list[str], expected_doc_ids: list[str], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    if not expected_doc_ids:
        return 1.0
    unique_expected = list(dict.fromkeys(expected_doc_ids))
    top_k = set(retrieved_doc_ids[:k])
    hits = sum(1 for d in unique_expected if d in top_k)
    return hits / len(unique_expected)


def reciprocal_rank(retrieved_doc_ids: list[str], expected_doc_ids: list[str]) -> float:
    expected = set(expected_doc_ids)
    for idx, doc_id in enumerate(retrieved_doc_ids, start=1):
        if doc_id in expected:
            return 1.0 / idx
    return 0.0


def fact_coverage(text: str, expected_facts: list[str]) -> float:
    """Normalized whitespace + boundary-aware check for thresholds, codes, and clauses."""
    cleaned = [re.sub(r"\s+", " ", f.strip()) for f in expected_facts if f.strip()]
    if not cleaned:
        return 1.0
    norm_text = re.sub(r"\s+", " ", text)
    hits = 0
    for fact in cleaned:
        pattern = re.compile(
            rf"(?<!\d\.)(?<![A-Za-z0-9\-]){re.escape(fact)}(?![A-Za-z0-9\-])(?!\.\d)",
            re.IGNORECASE,
        )
        if pattern.search(norm_text):
            hits += 1
    return hits / len(cleaned)


def jaccard_similarity(prediction: str, reference: str) -> float:
    """Token-set intersection over union: penalizes both missing terms and noisy bloat."""
    pred_set = set(_tokens(prediction))
    ref_set = set(_tokens(reference))
    if not pred_set and not ref_set:
        return 1.0 if prediction.strip() == reference.strip() else 0.0
    if not pred_set or not ref_set:
        return 0.0
    return len(pred_set & ref_set) / len(pred_set | ref_set)


def rouge_l_f1(prediction: str, reference: str) -> float:
    """Longest Common Subsequence F1: captures ordered phrasing and clause preservation."""
    pred = _tokens(prediction)
    ref = _tokens(reference)
    if not pred or not ref:
        return 0.0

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


_NON_DOC_BRACKETS = frozenset({"sic", "sha-256", "sha256", "md5"})
_DOC_LIKE_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*(?:-[A-Za-z0-9_]+|_[A-Za-z0-9_]+)+$")


def extract_citations(answer: str, known_doc_ids: set[str] | None = None) -> list[str]:
    """Extract policy/document IDs from brackets (case-insensitive, supports , and ;)."""
    known_lower = {d.lower() for d in known_doc_ids} if known_doc_ids else set()
    found: list[str] = []
    for bracket_body in re.findall(r"\[([^\]]+)\]", answer):
        head = bracket_body.split("|", 1)[0]
        for raw_tok in re.split(r"[,;\s]+", head.strip()):
            tok = raw_tok.strip(".,;:")
            if not tok or tok.isdigit() or tok.lower() in _NON_DOC_BRACKETS:
                continue
            if tok.lower() in known_lower or _DOC_LIKE_RE.match(tok):
                found.append(tok)
    return found


def citation_supported(
    answer: str, expected_doc_ids: list[str], known_doc_ids: set[str] | None = None
) -> bool:
    """True when at least one expected doc is cited AND no unexpected/fabricated doc ID is cited."""
    cited = {c.lower() for c in extract_citations(answer, known_doc_ids=known_doc_ids)}
    expected = {d.lower() for d in expected_doc_ids}
    return bool(cited & expected) and cited.issubset(expected)


def is_abstention(answer: str) -> bool:
    """True only for clean canonical abstentions (handles quotes/markdown, rejects extra claims)."""
    cleaned = answer.strip().strip("\"'`*_“”‘’ ").lower()
    if not cleaned:
        return False
    if extract_citations(answer) or re.search(r"\b(however|but)\b", cleaned):
        return False
    prefixes = (
        "insufficient evidence",
        "cannot answer",
        "not covered in the provided",
        "not found in the provided",
    )
    if not cleaned.startswith(prefixes):
        return False
    # Allow only the canonical refusal sentence or a short refusal without extra factual clauses.
    canonical = "insufficient evidence: this question is not covered in the provided policy documents."
    if cleaned == canonical or len(cleaned.split()) <= 14 and not re.search(r"\d", cleaned):
        return True
    return False
