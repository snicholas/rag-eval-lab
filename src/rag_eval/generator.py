from __future__ import annotations

import json
import os
import re
import time
import httpx

from rag_eval.retrievers import RetrievedChunk

SYSTEM_PROMPT = """You are a compliance assistant for a regulated healthcare data environment.
Answer ONLY using the provided context excerpts.
Rules:
1. Cite every factual claim inline using the exact document ID in brackets, e.g. [SOP-01].
2. Preserve exact numbers, codes, and exceptions verbatim.
3. If the provided context does not contain enough evidence to answer, respond strictly with:
   "INSUFFICIENT EVIDENCE: This question is not covered in the provided policy documents."
"""

_STOPWORDS = frozenset(
    {
        "the", "and", "for", "are", "was", "were", "with", "that", "this", "from",
        "what", "when", "where", "which", "who", "how", "many", "much", "does",
        "must", "can", "under", "into", "onto", "before", "after", "than", "any",
    }
)


def _content_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9][a-z0-9\-]{2,}", text.lower())
        if tok not in _STOPWORDS
    }


def _format_context(chunks: list[RetrievedChunk]) -> str:
    return "\n\n---\n\n".join(
        f"[{item.chunk.doc_id} | {item.chunk.section}]\n{item.chunk.text}"
        for item in chunks
    )


def _offline_extractive_answer(query: str, chunks: list[RetrievedChunk]) -> str:
    """Deterministic top-1 extractive baseline: picks the best-overlapping chunk or abstains."""
    q_tokens = _content_tokens(query)
    if not chunks or not q_tokens:
        return "INSUFFICIENT EVIDENCE: This question is not covered in the provided policy documents."

    best_overlap = 0.0
    best_item: RetrievedChunk | None = None
    for item in chunks[:3]:
        c_tokens = _content_tokens(item.chunk.text)
        overlap = len(q_tokens & c_tokens) / max(1, len(q_tokens))
        if overlap > best_overlap:
            best_overlap = overlap
            best_item = item

    if best_item is None or best_overlap < 0.25:
        return "INSUFFICIENT EVIDENCE: This question is not covered in the provided policy documents."

    return f"According to [{best_item.chunk.doc_id}]: {best_item.chunk.text}"


def generate_answer(
    query: str,
    chunks: list[RetrievedChunk],
    live: bool = False,
) -> tuple[str, str]:
    """Generate a grounded answer. Defaults to offline extractive mode unless live=True."""
    if not live:
        return _offline_extractive_answer(query, chunks), "offline-extractive"

    context = _format_context(chunks)
    user_prompt = f"Context:\n{context}\n\nQuestion: {query}"

    ollama_model = os.getenv("OLLAMA_MODEL")
    if ollama_model:
        host = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
        resp = httpx.post(
            f"{host}/api/chat",
            json={
                "model": ollama_model,
                "stream": False,
                "options": {"temperature": 0.0},
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=60.0,
        )
        resp.raise_for_status()
        content = resp.json().get("message", {}).get("content") or ""
        return content.strip(), f"ollama:{ollama_model}"

    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key:
        base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        payload: dict = {
            "model": model,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
        extra_raw = os.getenv("OPENAI_EXTRA_BODY")
        if extra_raw:
            payload.update(json.loads(extra_raw))
        resp = None
        for attempt in range(4):
            try:
                resp = httpx.post(
                    f"{base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {openai_key}"},
                    json=payload,
                    timeout=90.0,
                )
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < 3:
                    retry_after = resp.headers.get("Retry-After")
                    wait_s = float(retry_after) if retry_after and retry_after.isdigit() else (5.0 * (attempt + 1))
                    time.sleep(min(wait_s, 30.0))
                    continue
                resp.raise_for_status()
                break
            except httpx.TimeoutException:
                if attempt == 3:
                    raise
                time.sleep(3.0 * (attempt + 1))
        assert resp is not None
        choices = resp.json().get("choices") or []
        content = (choices[0].get("message", {}).get("content") if choices else None) or ""
        return content.strip(), f"openai:{model}"

    raise RuntimeError(
        "Live generation requested (--live), but neither OLLAMA_MODEL nor OPENAI_API_KEY is set."
    )
