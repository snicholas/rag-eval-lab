# rag-eval-lab

A lightweight, reproducible two-stage RAG evaluation harness for regulated domains (clinical/SOP/compliance-style policies).

Built to demonstrate why production RAG evaluation must **separate retrieval from generation**, test **negative / out-of-scope controls**, and track **versioned regression reports** across releases.

## Quickstart

```bash
uv sync
uv run rag-eval benchmark
```

This runs the deterministic **Stage 1 Retrieval Benchmark** across three strategies:
- `naive_fixed_dense` — Fixed-size 220-char chunking + TF-IDF cosine similarity
- `section_bm25` — Heading-aware Markdown chunking + BM25
- `section_hybrid_rrf` — Heading-aware chunking + Reciprocal Rank Fusion (BM25 + char-ngram/word TF-IDF)

## Stage 2: Generation & Grounding Audit

Run against a local **Ollama** instance or any **OpenAI-compatible** endpoint:

```bash
# Local Ollama
OLLAMA_MODEL=qwen3:8b uv run rag-eval generate --strategy section_hybrid_rrf

# OpenAI-compatible endpoint
OPENAI_BASE_URL=https://api.openai.com/v1 OPENAI_API_KEY=... OPENAI_MODEL=gpt-4o-mini \
  uv run rag-eval generate --strategy section_hybrid_rrf

# Offline deterministic extractive baseline (no LLM needed)
uv run rag-eval generate --strategy section_hybrid_rrf --offline
```

## Comparing Runs (CI/CD Regression Gate)

```bash
uv run rag-eval diff reports/baseline.json reports/latest.json
```
