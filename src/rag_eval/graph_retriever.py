from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import networkx as nx
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import spacy

from rag_eval.chunking import Chunk, Document, section_aware_chunks
from rag_eval.retrievers import RetrievedChunk, SectionBm25Retriever

_CODE_RE = re.compile(r"\b[A-Z][A-Z0-9]+(?:-[A-Z0-9]+)+\b")
_NLP = None


def _get_nlp():
    global _NLP
    if _NLP is None:
        _NLP = spacy.load("en_core_web_sm", disable=["parser"])
    return _NLP


@dataclass(frozen=True)
class GraphTrace:
    seed_entities: list[str]
    bridge_entities: list[str]
    edges: list[tuple[str, str, float]]


class GraphSpacyRetriever:
    """Entity/keyword graph built with spaCy + 2-hop IDF-weighted propagation."""

    name = "graph_spacy"

    def __init__(self, docs: list[Document], hop_decay: float = 0.45, max_df_ratio: float = 0.25) -> None:
        self.chunks: list[Chunk] = section_aware_chunks(docs)
        self.hop_decay = hop_decay
        self.graph = nx.Graph()
        self.chunk_map: dict[str, Chunk] = {c.chunk_id: c for c in self.chunks}
        self._chunk_entities: dict[str, list[str]] = {}
        self._entity_idf: dict[str, float] = {}

        nlp = _get_nlp()
        entity_df: dict[str, int] = defaultdict(int)
        raw_chunk_ents: dict[str, set[str]] = {}

        for chunk, sp_doc in zip(self.chunks, nlp.pipe([c.text for c in self.chunks], batch_size=64)):
            ents: set[str] = set()
            for ent in sp_doc.ents:
                norm = re.sub(r"\s+", " ", ent.text.strip().lower())
                if len(norm) >= 2:
                    ents.add(norm)
            for tok in sp_doc:
                if tok.pos_ in ("PROPN", "NOUN") and not tok.is_stop and len(tok.lemma_) >= 3:
                    ents.add(tok.lemma_.lower())
            for code in _CODE_RE.findall(chunk.text):
                ents.add(code.lower())

            raw_chunk_ents[chunk.chunk_id] = ents
            for e in ents:
                entity_df[e] += 1

        n_chunks = max(1, len(self.chunks))
        max_df = max(2, int(n_chunks * max_df_ratio))

        kept_entities = {e for e, df in entity_df.items() if df <= max_df}
        for e in kept_entities:
            self._entity_idf[e] = math.log((n_chunks + 1) / (entity_df[e] + 1)) + 1.0
            self.graph.add_node(f"ent:{e}", kind="entity", label=e, idf=self._entity_idf[e])

        for chunk in self.chunks:
            c_node = f"chk:{chunk.chunk_id}"
            self.graph.add_node(c_node, kind="chunk", label=chunk.doc_id)
            filtered = sorted(e for e in raw_chunk_ents[chunk.chunk_id] if e in kept_entities)
            self._chunk_entities[chunk.chunk_id] = filtered
            for e in filtered:
                self.graph.add_edge(c_node, f"ent:{e}", weight=self._entity_idf[e])

        self._ent_labels = sorted(kept_entities)
        if self._ent_labels:
            self._ent_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
            self._ent_mat = self._ent_vec.fit_transform(self._ent_labels)
        else:
            self._ent_vec = None
            self._ent_mat = None

    def _extract_query_entities(self, query: str) -> list[tuple[str, float]]:
        nlp = _get_nlp()
        sp_doc = nlp(query)
        candidates: list[str] = []
        for ent in sp_doc.ents:
            norm = re.sub(r"\s+", " ", ent.text.strip().lower())
            if len(norm) >= 2:
                candidates.append(norm)
        for tok in sp_doc:
            if tok.pos_ in ("PROPN", "NOUN") and not tok.is_stop and len(tok.lemma_) >= 3:
                candidates.append(tok.lemma_.lower())
        for code in _CODE_RE.findall(query):
            candidates.append(code.lower())

        matched: dict[str, float] = {}
        for cand in dict.fromkeys(candidates):
            if cand in self._entity_idf:
                matched[cand] = max(matched.get(cand, 0.0), 1.0)
            elif self._ent_vec is not None and self._ent_mat is not None:
                qv = self._ent_vec.transform([cand])
                sims = cosine_similarity(qv, self._ent_mat).ravel()
                best_idx = int(np.argmax(sims))
                if sims[best_idx] >= 0.45:
                    label = self._ent_labels[best_idx]
                    matched[label] = max(matched.get(label, 0.0), float(sims[best_idx]))
        return sorted(matched.items(), key=lambda x: -x[1])

    def retrieve_with_trace(self, query: str, top_k: int = 5) -> tuple[list[RetrievedChunk], GraphTrace]:
        seeds = self._extract_query_entities(query)
        chunk_scores: dict[str, float] = defaultdict(float)
        edges: list[tuple[str, str, float]] = []

        # Hop 1: seed entity -> chunk
        hop1_chunks: dict[str, float] = defaultdict(float)
        for ent, sim in seeds:
            e_node = f"ent:{ent}"
            if e_node not in self.graph:
                continue
            idf = self._entity_idf[ent]
            for nbr in self.graph.neighbors(e_node):
                if nbr.startswith("chk:"):
                    cid = nbr[4:]
                    w = sim * idf
                    hop1_chunks[cid] += w
                    chunk_scores[cid] += w
                    edges.append((f"ent:{ent}", cid, round(w, 3)))

        # Hop 2: top hop1 chunks -> bridge entities -> neighbor chunks
        top_hop1 = sorted(hop1_chunks.items(), key=lambda x: -x[1])[:3]
        seed_set = {e for e, _ in seeds}
        bridge_scores: dict[str, float] = defaultdict(float)
        for cid, h1_score in top_hop1:
            for ent in self._chunk_entities.get(cid, []):
                if ent in seed_set:
                    continue
                e_node = f"ent:{ent}"
                if self.graph.degree(e_node) >= 2:
                    bridge_scores[ent] += h1_score * self._entity_idf[ent]

        top_bridges = sorted(bridge_scores.items(), key=lambda x: -x[1])[:6]
        bridge_names: list[str] = []
        for ent, b_score in top_bridges:
            bridge_names.append(ent)
            e_node = f"ent:{ent}"
            idf = self._entity_idf[ent]
            for nbr in self.graph.neighbors(e_node):
                if nbr.startswith("chk:"):
                    cid = nbr[4:]
                    w = self.hop_decay * idf
                    chunk_scores[cid] += w
                    edges.append((f"bridge:{ent}", cid, round(w, 3)))

        ranked = sorted(chunk_scores.items(), key=lambda x: -x[1])[:top_k]
        results = [
            RetrievedChunk(chunk=self.chunk_map[cid], score=float(sc), rank=r + 1)
            for r, (cid, sc) in enumerate(ranked)
        ]
        trace = GraphTrace(
            seed_entities=[e for e, _ in seeds],
            bridge_entities=bridge_names,
            edges=edges[:24],
        )
        return results, trace

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        results, _ = self.retrieve_with_trace(query, top_k=top_k)
        return results


_EMBEDDER = None


def _get_embedder(model_name: str = "BAAI/bge-small-en-v1.5"):
    global _EMBEDDER
    if _EMBEDDER is None:
        from fastembed import TextEmbedding

        cache_dir = os.getenv("FASTEMBED_CACHE_PATH", ".fastembed_cache")
        local_only = Path(cache_dir).exists()
        _EMBEDDER = TextEmbedding(
            model_name=model_name,
            cache_dir=cache_dir,
            local_files_only=local_only,
        )
    return _EMBEDDER


class GraphSemanticRetriever(GraphSpacyRetriever):
    """spaCy entity graph with fastembed (BAAI/bge-small-en-v1.5) semantic entity linking."""

    name = "graph_semantic"

    def __init__(
        self,
        docs: list[Document],
        hop_decay: float = 0.45,
        max_df_ratio: float = 0.25,
        sim_threshold: float = 0.72,
    ) -> None:
        super().__init__(docs, hop_decay=hop_decay, max_df_ratio=max_df_ratio)
        self.sim_threshold = sim_threshold
        self._embedder = _get_embedder()
        if self._ent_labels:
            vecs = np.asarray(list(self._embedder.embed(self._ent_labels)), dtype=np.float32)
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            self._ent_embs = vecs / np.maximum(norms, 1e-12)
        else:
            self._ent_embs = None

    def _extract_query_entities(self, query: str) -> list[tuple[str, float]]:
        nlp = _get_nlp()
        sp_doc = nlp(query)
        candidates: list[str] = []
        for ent in sp_doc.ents:
            norm = re.sub(r"\s+", " ", ent.text.strip().lower())
            if len(norm) >= 2:
                candidates.append(norm)
        for tok in sp_doc:
            if tok.pos_ in ("PROPN", "NOUN") and not tok.is_stop and len(tok.lemma_) >= 3:
                candidates.append(tok.lemma_.lower())
        for code in _CODE_RE.findall(query):
            candidates.append(code.lower())
        candidates = list(dict.fromkeys(candidates))

        matched: dict[str, float] = {}
        unmatched: list[str] = []
        for cand in candidates:
            if cand in self._entity_idf:
                matched[cand] = 1.0
            else:
                unmatched.append(cand)

        if unmatched and self._ent_embs is not None:
            q_vecs = np.asarray(list(self._embedder.embed(unmatched)), dtype=np.float32)
            q_vecs = q_vecs / np.maximum(np.linalg.norm(q_vecs, axis=1, keepdims=True), 1e-12)
            sims = q_vecs @ self._ent_embs.T
            for row in sims:
                top_idx = np.argsort(-row)[:2]
                for idx in top_idx:
                    score = float(row[idx])
                    if score >= self.sim_threshold:
                        label = self._ent_labels[int(idx)]
                        matched[label] = max(matched.get(label, 0.0), score)
        return sorted(matched.items(), key=lambda x: -x[1])


class GraphSemanticHybridRetriever:
    """RRF fusion of SectionBm25Retriever and GraphSemanticRetriever."""

    name = "graph_semantic_hybrid"

    def __init__(self, docs: list[Document], rrf_k: int = 60) -> None:
        self.bm25 = SectionBm25Retriever(docs)
        self.graph_ret = GraphSemanticRetriever(docs)
        self.chunks = self.bm25.chunks
        self.rrf_k = rrf_k
        self._chunk_map = {c.chunk_id: c for c in self.chunks}

    def retrieve_with_trace(self, query: str, top_k: int = 5) -> tuple[list[RetrievedChunk], GraphTrace]:
        bm25_hits = self.bm25.retrieve(query, top_k=max(10, top_k * 3))
        graph_hits, trace = self.graph_ret.retrieve_with_trace(query, top_k=max(10, top_k * 3))

        rrf: dict[str, float] = defaultdict(float)
        for rank, h in enumerate(bm25_hits, start=1):
            rrf[h.chunk.chunk_id] += 1.0 / (self.rrf_k + rank)
        for rank, h in enumerate(graph_hits, start=1):
            rrf[h.chunk.chunk_id] += 1.0 / (self.rrf_k + rank)

        ranked = sorted(rrf.items(), key=lambda x: -x[1])[:top_k]
        results = [
            RetrievedChunk(chunk=self._chunk_map[cid], score=float(sc), rank=r + 1)
            for r, (cid, sc) in enumerate(ranked)
        ]
        return results, trace

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        results, _ = self.retrieve_with_trace(query, top_k=top_k)
        return results


class GraphHybridRetriever:
    """RRF fusion of SectionBm25Retriever and GraphSpacyRetriever."""

    name = "graph_hybrid"

    def __init__(self, docs: list[Document], rrf_k: int = 60) -> None:
        self.bm25 = SectionBm25Retriever(docs)
        self.graph_ret = GraphSpacyRetriever(docs)
        self.chunks = self.bm25.chunks
        self.rrf_k = rrf_k
        self._chunk_map = {c.chunk_id: c for c in self.chunks}

    def retrieve_with_trace(self, query: str, top_k: int = 5) -> tuple[list[RetrievedChunk], GraphTrace]:
        bm25_hits = self.bm25.retrieve(query, top_k=max(10, top_k * 3))
        graph_hits, trace = self.graph_ret.retrieve_with_trace(query, top_k=max(10, top_k * 3))

        rrf: dict[str, float] = defaultdict(float)
        for rank, h in enumerate(bm25_hits, start=1):
            rrf[h.chunk.chunk_id] += 1.0 / (self.rrf_k + rank)
        for rank, h in enumerate(graph_hits, start=1):
            rrf[h.chunk.chunk_id] += 1.0 / (self.rrf_k + rank)

        ranked = sorted(rrf.items(), key=lambda x: -x[1])[:top_k]
        results = [
            RetrievedChunk(chunk=self._chunk_map[cid], score=float(sc), rank=r + 1)
            for r, (cid, sc) in enumerate(ranked)
        ]
        return results, trace

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        results, _ = self.retrieve_with_trace(query, top_k=top_k)
        return results


_EMBEDDER = None


def _get_embedder(model_name: str = "BAAI/bge-small-en-v1.5"):
    global _EMBEDDER
    if _EMBEDDER is None:
        from fastembed import TextEmbedding

        cache_dir = os.getenv("FASTEMBED_CACHE_PATH", ".fastembed_cache")
        local_only = Path(cache_dir).exists()
        _EMBEDDER = TextEmbedding(
            model_name=model_name,
            cache_dir=cache_dir,
            local_files_only=local_only,
        )
    return _EMBEDDER


class GraphSemanticRetriever(GraphSpacyRetriever):
    """spaCy entity graph with fastembed (BAAI/bge-small-en-v1.5) semantic entity linking."""

    name = "graph_semantic"

    def __init__(
        self,
        docs: list[Document],
        hop_decay: float = 0.45,
        max_df_ratio: float = 0.25,
        sim_threshold: float = 0.72,
    ) -> None:
        super().__init__(docs, hop_decay=hop_decay, max_df_ratio=max_df_ratio)
        self.sim_threshold = sim_threshold
        self._embedder = _get_embedder()
        if self._ent_labels:
            vecs = np.asarray(list(self._embedder.embed(self._ent_labels)), dtype=np.float32)
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            self._ent_embs = vecs / np.maximum(norms, 1e-12)
        else:
            self._ent_embs = None

    def _extract_query_entities(self, query: str) -> list[tuple[str, float]]:
        nlp = _get_nlp()
        sp_doc = nlp(query)
        candidates: list[str] = []
        for ent in sp_doc.ents:
            norm = re.sub(r"\s+", " ", ent.text.strip().lower())
            if len(norm) >= 2:
                candidates.append(norm)
        for tok in sp_doc:
            if tok.pos_ in ("PROPN", "NOUN") and not tok.is_stop and len(tok.lemma_) >= 3:
                candidates.append(tok.lemma_.lower())
        for code in _CODE_RE.findall(query):
            candidates.append(code.lower())
        candidates = list(dict.fromkeys(candidates))

        matched: dict[str, float] = {}
        unmatched: list[str] = []
        for cand in candidates:
            if cand in self._entity_idf:
                matched[cand] = 1.0
            else:
                unmatched.append(cand)

        if unmatched and self._ent_embs is not None:
            q_vecs = np.asarray(list(self._embedder.embed(unmatched)), dtype=np.float32)
            q_vecs = q_vecs / np.maximum(np.linalg.norm(q_vecs, axis=1, keepdims=True), 1e-12)
            sims = q_vecs @ self._ent_embs.T
            for row in sims:
                top_idx = np.argsort(-row)[:2]
                for idx in top_idx:
                    score = float(row[idx])
                    if score >= self.sim_threshold:
                        label = self._ent_labels[int(idx)]
                        matched[label] = max(matched.get(label, 0.0), score)
        return sorted(matched.items(), key=lambda x: -x[1])


class GraphSemanticHybridRetriever:
    """RRF fusion of SectionBm25Retriever and GraphSemanticRetriever."""

    name = "graph_semantic_hybrid"

    def __init__(self, docs: list[Document], rrf_k: int = 60) -> None:
        self.bm25 = SectionBm25Retriever(docs)
        self.graph_ret = GraphSemanticRetriever(docs)
        self.chunks = self.bm25.chunks
        self.rrf_k = rrf_k
        self._chunk_map = {c.chunk_id: c for c in self.chunks}

    def retrieve_with_trace(self, query: str, top_k: int = 5) -> tuple[list[RetrievedChunk], GraphTrace]:
        bm25_hits = self.bm25.retrieve(query, top_k=max(10, top_k * 3))
        graph_hits, trace = self.graph_ret.retrieve_with_trace(query, top_k=max(10, top_k * 3))

        rrf: dict[str, float] = defaultdict(float)
        for rank, h in enumerate(bm25_hits, start=1):
            rrf[h.chunk.chunk_id] += 1.0 / (self.rrf_k + rank)
        for rank, h in enumerate(graph_hits, start=1):
            rrf[h.chunk.chunk_id] += 1.0 / (self.rrf_k + rank)

        ranked = sorted(rrf.items(), key=lambda x: -x[1])[:top_k]
        results = [
            RetrievedChunk(chunk=self._chunk_map[cid], score=float(sc), rank=r + 1)
            for r, (cid, sc) in enumerate(ranked)
        ]
        return results, trace

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        results, _ = self.retrieve_with_trace(query, top_k=top_k)
        return results
