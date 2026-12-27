from __future__ import annotations

from dataclasses import dataclass
import re
import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from rag_eval.chunking import Chunk, Document, fixed_size_chunks, section_aware_chunks


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float
    rank: int


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9][a-z0-9\-]*", text.lower())


class NaiveFixedTfidfRetriever:
    """Baseline: fixed-size chunks + word-level sparse TF-IDF cosine similarity."""

    name = "naive_fixed_tfidf"

    def __init__(self, docs: list[Document]) -> None:
        self.chunks = fixed_size_chunks(docs)
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 1))
        self.matrix = self.vectorizer.fit_transform([c.text for c in self.chunks])

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.matrix).ravel()
        positive = [i for i in np.argsort(-sims, kind="stable") if sims[i] > 0.0][:top_k]
        return [
            RetrievedChunk(chunk=self.chunks[i], score=float(sims[i]), rank=r + 1)
            for r, i in enumerate(positive)
        ]


class SectionBm25Retriever:
    """Section-aware chunks + BM25 lexical ranking."""

    name = "section_bm25"

    def __init__(self, docs: list[Document]) -> None:
        self.chunks = section_aware_chunks(docs)
        self.bm25 = BM25Okapi([_tokenize(c.text) for c in self.chunks])

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        scores = np.asarray(self.bm25.get_scores(_tokenize(query)), dtype=float)
        positive = [i for i in np.argsort(-scores, kind="stable") if scores[i] > 0.0][:top_k]
        return [
            RetrievedChunk(chunk=self.chunks[i], score=float(scores[i]), rank=r + 1)
            for r, i in enumerate(positive)
        ]


class SectionHybridRrfRetriever:
    """Section-aware chunks + Reciprocal Rank Fusion (BM25 + char n-gram TF-IDF)."""

    name = "section_hybrid_rrf"

    def __init__(self, docs: list[Document], rrf_k: int = 60) -> None:
        self.chunks = section_aware_chunks(docs)
        self.rrf_k = rrf_k
        self.bm25 = BM25Okapi([_tokenize(c.text) for c in self.chunks])
        self.vectorizer = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True
        )
        self.matrix = self.vectorizer.fit_transform([c.text for c in self.chunks])

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        bm25_scores = np.asarray(self.bm25.get_scores(_tokenize(query)), dtype=float)
        bm25_order = [i for i in np.argsort(-bm25_scores, kind="stable") if bm25_scores[i] > 0.0]

        q_vec = self.vectorizer.transform([query])
        char_scores = cosine_similarity(q_vec, self.matrix).ravel()
        char_order = [i for i in np.argsort(-char_scores, kind="stable") if char_scores[i] > 0.0]

        rrf_scores = np.zeros(len(self.chunks), dtype=float)
        for rank, idx in enumerate(bm25_order, start=1):
            rrf_scores[idx] += 1.0 / (self.rrf_k + rank)
        for rank, idx in enumerate(char_order, start=1):
            rrf_scores[idx] += 1.0 / (self.rrf_k + rank)

        positive = [i for i in np.argsort(-rrf_scores, kind="stable") if rrf_scores[i] > 0.0][:top_k]
        return [
            RetrievedChunk(chunk=self.chunks[i], score=float(rrf_scores[i]), rank=r + 1)
            for r, i in enumerate(positive)
        ]
