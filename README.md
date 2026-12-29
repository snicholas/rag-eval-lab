# rag-eval-lab

A lightweight, reproducible two-stage RAG evaluation harness for regulated domains (synthetic clinical/SOP/compliance policies).

Built to demonstrate why production RAG evaluation must **separate retrieval from generation**, test **clause/fact survival beyond document-level recall**, include **out-of-scope abstention controls**, and enforce **regression gates** across releases.

## Quickstart

```bash
uv sync
uv pip install --python .venv/bin/python \
  https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
uv run rag-eval benchmark --out baseline
uv run rag-eval budget-sweep
```

This runs the deterministic **Stage 1 Retrieval Benchmark** across five strategies (or seven with `--semantic`):
- `naive_fixed_tfidf` — Fixed-size 220-char chunking + word-level sparse TF-IDF cosine similarity
- `section_bm25` — Heading-aware Markdown chunking + BM25
- `section_hybrid_rrf` — Heading-aware chunking + Reciprocal Rank Fusion (BM25 + char n-gram TF-IDF)
- `graph_spacy` — `spaCy` entity/noun graph + 2-hop IDF propagation (lexical/char n-gram entity linking)
- `graph_hybrid` — RRF fusion of `section_bm25` and `graph_spacy`
- `graph_semantic` (`--semantic`) — `spaCy` entity graph + `fastembed` (`BAAI/bge-small-en-v1.5`) semantic node linking
- `graph_semantic_hybrid` (`--semantic`) — RRF fusion of `section_bm25` and `graph_semantic`

## Stage 2: Generation & Grounding Audit

By default, `generate` runs in **offline deterministic extractive mode** (`--offline`) so sensitive corpora never leave your machine unless `--live` is passed explicitly:

```bash
# Offline deterministic top-1 extractive baseline (default)
uv run rag-eval generate --strategy section_hybrid_rrf --offline

# Live local Ollama
OLLAMA_MODEL=qwen3:8b uv run rag-eval generate --strategy section_hybrid_rrf --live

# Live OpenAI-compatible endpoint
OPENAI_BASE_URL=https://api.openai.com/v1 OPENAI_API_KEY=... OPENAI_MODEL=gpt-4o-mini \
  uv run rag-eval generate --strategy section_hybrid_rrf --live
```

## Comparing Runs (CI/CD Regression Gate)

```bash
uv run rag-eval benchmark --out baseline
uv run rag-eval benchmark --out candidate
uv run rag-eval diff reports/baseline.json reports/candidate.json
```

## Unit Tests

```bash
uv run python -m unittest discover -s tests
```

## MuSiQue Multi-Hop & Streamlit Inspector

```bash
# Prepare deterministic 60-query MuSiQue subset (cached in HF_HOME)
uv run rag-eval prepare-musique --limit 60 --seed 42
uv run rag-eval --corpus corpus/musique_docs --eval-set eval/musique_eval_set.jsonl benchmark --semantic

# Launch visual retrieval & spaCy 2-hop graph trace UI
uv run rag-eval ui
```
