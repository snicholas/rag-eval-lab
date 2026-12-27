from __future__ import annotations

import os
import re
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


def _format_context(chunks: list[RetrievedChunk]) -> str:
    blocks = []
    for item in chunks:
        blocks.append(f"[{item.chunk.doc_id} | {item.chunk.section}]\n{item.chunk.text}")
    return "\n\n---\n\n".join(blocks)


def _offline_extractive_answer(query: str, chunks: list[RetrievedChunk]) -> str:
    """Deterministic extractive fallback requiring minimum lexical overlap to avoid hallucinating."""
    q_tokens = set(re.findall(r"[a-z0-9]{3,}", query.lower()))
    if not chunks or not q_tokens:
        return "INSUFFICIENT EVIDENCE: This question is not covered in the provided policy documents."

    best_overlap = 0.0
    for item in chunks[:3]:
        c_tokens = set(re.findall(r"[a-z0-9]{3,}", item.chunk.text.lower()))
        overlap = len(q_tokens & c_tokens) / max(1, len(q_tokens))
        best_overlap = max(best_overlap, overlap)

    if best_overlap < 0.25:
        return "INSUFFICIENT EVIDENCE: This question is not covered in the provided policy documents."

    top = chunks[0].chunk
    return f"According to [{top.doc_id}]: {top.text}"


def generate_answer(
    query: str,
    chunks: list[RetrievedChunk],
    offline: bool = False,
) -> tuple[str, str]:
    """Generate a grounded answer via Ollama, OpenAI-compatible API, or offline baseline."""
    if offline:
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
        return resp.json()["message"]["content"].strip(), f"ollama:{ollama_model}"

    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key:
        base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        resp = httpx.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {openai_key}"},
            json={
                "model": model,
                "temperature": 0.0,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=60.0,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip(), f"openai:{model}"

    return _offline_extractive_answer(query, chunks), "offline-extractive"
