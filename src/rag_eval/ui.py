from __future__ import annotations

import json
import os
from pathlib import Path

import streamlit as st

from rag_eval.chunking import load_corpus
from rag_eval.generator import generate_answer
from rag_eval.graph_retriever import (
    GraphHybridRetriever,
    GraphSemanticHybridRetriever,
    GraphSemanticRetriever,
    GraphSpacyRetriever,
)
from rag_eval.metrics import fact_coverage
from rag_eval.retrievers import SectionBm25Retriever, SectionHybridRrfRetriever

st.set_page_config(page_title="rag-eval-lab Inspector", layout="wide")
st.title("rag-eval-lab · Retrieval & Graph Inspector")

ROOT = Path(os.getenv("RAG_EVAL_ROOT", Path.cwd()))

datasets_available: dict[str, tuple[Path, Path]] = {
    "SOP Policies (Local)": (ROOT / "corpus" / "docs", ROOT / "eval" / "eval_set.jsonl"),
}
if (ROOT / "corpus" / "musique_docs").exists() and (ROOT / "eval" / "musique_eval_set.jsonl").exists():
    datasets_available["MuSiQue Multi-Hop"] = (
        ROOT / "corpus" / "musique_docs",
        ROOT / "eval" / "musique_eval_set.jsonl",
    )

with st.sidebar:
    dataset_name = st.selectbox("Corpus & Eval Set", list(datasets_available.keys()))
    corpus_path, eval_path = datasets_available[dataset_name]
    top_k = st.slider("Top-K chunks", min_value=1, max_value=5, value=3)
    use_semantic = st.checkbox("Include fastembed semantic graph", value=(ROOT / ".fastembed_cache").exists())
    use_live = st.checkbox("Use --live LLM (requires env vars)", value=False)


@st.cache_resource(show_spinner="Indexing corpus & building spaCy entity graph...")
def _load_pipeline(c_path: str, e_path: str, with_semantic: bool):
    docs = load_corpus(Path(c_path))
    cases = [
        json.loads(line)
        for line in Path(e_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    bm25 = SectionBm25Retriever(docs)
    graph = GraphSpacyRetriever(docs)
    graph_hybrid = GraphHybridRetriever(docs)
    sem_graph = GraphSemanticRetriever(docs) if with_semantic else None
    sem_hybrid = GraphSemanticHybridRetriever(docs) if with_semantic else None
    return docs, cases, bm25, graph, graph_hybrid, sem_graph, sem_hybrid


docs, cases, bm25, graph_ret, graph_hybrid, sem_graph, sem_hybrid = _load_pipeline(
    str(corpus_path), str(eval_path), use_semantic
)
st.caption(f"Loaded {len(docs)} documents · {len(bm25.chunks)} chunks · {graph_ret.graph.number_of_nodes()} graph nodes")

mode = st.radio("Query source", ["Select from eval set", "Custom question"], horizontal=True)
expected_facts: list[str] = []
expected_docs: list[str] = []

if mode == "Select from eval set":
    labels = [f"[{c['id']} | {c['category']}] {c['question']}" for c in cases]
    idx = st.selectbox("Question", range(len(labels)), format_func=lambda i: labels[i])
    selected = cases[idx]
    query = selected["question"]
    expected_facts = selected.get("expected_facts", [])
    expected_docs = selected.get("expected_doc_ids", [])
    if expected_docs or expected_facts:
        st.info(f"Expected Docs: {expected_docs} · Expected Facts: {expected_facts}")
else:
    query = st.text_input("Ask a question against the loaded corpus", "")

if query.strip():
    bm25_hits = bm25.retrieve(query, top_k=top_k)
    graph_hits, trace = graph_ret.retrieve_with_trace(query, top_k=top_k)
    gh_hits, _ = graph_hybrid.retrieve_with_trace(query, top_k=top_k)
    panels = [
        ("section_bm25", bm25_hits),
        ("graph_spacy", graph_hits),
        ("graph_hybrid", gh_hits),
    ]
    if sem_graph is not None and sem_hybrid is not None:
        sg_hits, sg_trace = sem_graph.retrieve_with_trace(query, top_k=top_k)
        sgh_hits, _ = sem_hybrid.retrieve_with_trace(query, top_k=top_k)
        panels.extend([("graph_semantic", sg_hits), ("graph_semantic_hybrid", sgh_hits)])
        trace = sg_trace

    st.subheader("Graph Traversal Trace (spaCy 2-Hop)")
    c1, c2 = st.columns(2)
    c1.write("**Seed Entities (Query):** " + (", ".join(trace.seed_entities) or "none"))
    c2.write("**Bridge Entities (Hop-2):** " + (", ".join(trace.bridge_entities) or "none"))

    if trace.edges:
        dot_lines = ["digraph G {", '  rankdir=LR;', '  node [shape=box, style="rounded,filled", fillcolor="#f8fafc"];']
        for src, dst, w in trace.edges[:24]:
            s_lbl = src.replace('"', "'")
            d_lbl = dst.replace('"', "'")
            color = "#2563eb" if src.startswith("ent:") else "#7c3aed"
            dot_lines.append(f'  "{s_lbl}" -> "{d_lbl}" [label="{w}", color="{color}"];')
        dot_lines.append("}")
        st.graphviz_chart("\n".join(dot_lines))

    cols = st.columns(len(panels))
    for col, (title, hits) in zip(cols, panels):
        with col:
            joined = "\n".join(h.chunk.text for h in hits)
            fc = fact_coverage(joined, expected_facts) if expected_facts else None
            header = f"### {title}" + (f" (Fact@{top_k}: {fc:.2f})" if fc is not None else "")
            st.markdown(header)
            for h in hits:
                is_exp = h.chunk.doc_id in expected_docs
                badge = " ✅" if is_exp else ""
                with st.expander(f"#{h.rank} {h.chunk.chunk_id}{badge} (score {h.score:.3f})", expanded=(h.rank == 1)):
                    st.write(h.chunk.text)

            if st.button(f"Generate answer ({title})", key=f"gen_{title}"):
                try:
                    ans, backend = generate_answer(query, hits, live=use_live)
                    st.success(f"Backend: {backend}")
                    st.write(ans)
                except Exception as exc:
                    st.error(str(exc))
