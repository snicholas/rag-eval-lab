import json
import math
from pathlib import Path
import tempfile
import unittest

import spacy.util

from rag_eval.chunking import Document, section_aware_chunks
from rag_eval.cli import SCHEMA_VERSION, _run_diff
from rag_eval.generator import generate_answer
from rag_eval.metrics import (
    citation_supported,
    clause_span_attribution,
    extract_citations,
    fact_coverage,
    has_cross_doc_splice,
    is_abstention,
    jaccard_similarity,
    rouge_l_f1,
)
from rag_eval.graph_retriever import GraphHybridRetriever, GraphSpacyRetriever
from rag_eval.retrievers import SectionBm25Retriever, SectionHybridRrfRetriever


class RagEvalTests(unittest.TestCase):
    def test_section_chunking_fences_inline_backticks_and_single_line_doc(self) -> None:
        doc_fenced = Document(
            doc_id="SOP-99",
            title="SOP-99: Override Rules",
            content=(
                "# SOP-99: Override Rules\n\n"
                "Override: during LOCK-42 all exports are suspended.\n\n"
                "## 99.1 Example\n"
                "```x = 1```\n"
                "~~~~markdown\n"
                "```\n## Not a heading\n```\n"
                "~~~~\n"
                "~~~bash\n## Also not a heading\n~~~\n"
                "## 99.2 Next Section\n"
                "Body text.\n"
            ),
        )
        single_line = Document(doc_id="SOP-00", title="Single line rule", content="Single line rule")
        chunks = section_aware_chunks([doc_fenced, single_line])
        self.assertEqual(len(chunks), 4)
        self.assertIn("LOCK-42", chunks[0].text)
        self.assertIn("Not a heading", chunks[1].text)
        self.assertEqual(chunks[2].section, "99.2 Next Section")
        self.assertEqual(chunks[3].doc_id, "SOP-00")

    def test_bm25_returns_exact_match_even_with_non_positive_idf(self) -> None:
        docs = [
            Document(doc_id="POL-1", title="POL-1", content="# POL-1\n\n## 1.1 Rule\nExports are prohibited.")
        ]
        bm25 = SectionBm25Retriever(docs)
        hybrid = SectionHybridRrfRetriever(docs)
        self.assertEqual(len(bm25.retrieve("prohibited")), 1)
        self.assertEqual(len(hybrid.retrieve("prohibited")), 1)

    def test_fact_coverage_boundaries_and_newlines(self) -> None:
        self.assertEqual(fact_coverage("Wait 13.0 days", ["3.0"]), 0.0)
        self.assertEqual(fact_coverage("Threshold is 1.5%", ["5%"]), 0.0)
        self.assertEqual(fact_coverage("Notify within 1.4 hours", ["4 hours"]), 0.0)
        self.assertEqual(fact_coverage("Notify within 24\nhours", ["24 hours"]), 1.0)
        self.assertEqual(fact_coverage("Requires HOLD-REG-TEST", ["HOLD-REG"]), 0.0)
        self.assertEqual(fact_coverage("Requires HOLD-REG", ["HOLD-REG"]), 1.0)
        self.assertEqual(fact_coverage("Approved by Principal Investigator.", ["Principal Investigator"]), 1.0)

    def test_citation_parsing_and_support(self) -> None:
        known = {"SOP-01", "SOP-02", "HR-POL-007", "RET_POLICY", "SOP-01-A"}
        self.assertEqual(extract_citations("[SOP-01] see note [1], [sic], [SHA-256]", known), ["SOP-01"])
        self.assertEqual(extract_citations("[SOP-01; SOP-02]", known), ["SOP-01", "SOP-02"])
        self.assertTrue(citation_supported("See [SOP-01 | 1.1] [1] [SHA-256].", ["SOP-01"], known))
        self.assertTrue(citation_supported("See [hr-pol-007] and [RET_POLICY].", ["HR-POL-007", "RET_POLICY"], known))
        self.assertTrue(citation_supported("See [sop-01].", ["SOP-01"], known))
        self.assertFalse(citation_supported("[SOP-01] [Fake-99]", ["SOP-01"], known))
        self.assertFalse(citation_supported("[SOP-01][FAKE-99;]", ["SOP-01"], known))
        self.assertFalse(citation_supported("[SOP-01] [FAKE-99, FAKE-98]", ["SOP-01"], known))
        self.assertTrue(citation_supported("[SOP-01; SOP-02]", ["SOP-01", "SOP-02"], known))

    def test_abstention_handles_typographic_quotes_and_rejects_extra_claims(self) -> None:
        self.assertTrue(is_abstention('"INSUFFICIENT EVIDENCE: Not covered."'))
        self.assertTrue(is_abstention('“INSUFFICIENT EVIDENCE: This question is not covered in the provided policy documents.”'))
        self.assertTrue(
            is_abstention(
                "INSUFFICIENT EVIDENCE: The provided context only mentions 18 hours for trial incidents and does not cover training pipelines."
            )
        )
        self.assertTrue(is_abstention("**Insufficient evidence**: Not covered."))
        self.assertFalse(is_abstention(""))
        self.assertFalse(is_abstention("Insufficient evidence. The deductible is €500."))
        self.assertFalse(is_abstention("Insufficient evidence, but the deductible is €500."))
        self.assertFalse(is_abstention("Not covered by exemption; retain 15 years [SOP-01]."))

    def test_offline_default_does_not_hit_network_and_picks_best_chunk(self) -> None:
        docs = [
            Document(doc_id="SOP-1", title="SOP-1", content="# SOP-1\n\n## 1.1 A\nGeneral background."),
            Document(doc_id="SOP-2", title="SOP-2", content="# SOP-2\n\n## 2.1 B\nHMAC salt rotates every 180 days."),
        ]
        hits = SectionBm25Retriever(docs).retrieve("salt rotates 180 days", top_k=3)
        ans, backend = generate_answer("How often does salt rotate?", hits, live=False)
        self.assertEqual(backend, "offline-extractive")
        self.assertIn("180 days", ans)

    def test_rouge_and_jaccard_behavior(self) -> None:
        ref = "Retention is 15 years except when HOLD-REG is active."
        self.assertGreater(rouge_l_f1(ref, ref), 0.99)
        self.assertGreater(jaccard_similarity(ref, ref), 0.99)

    def test_diff_rejects_nan_missing_metadata_and_regressions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            base = {
                "schema_version": SCHEMA_VERSION,
                "eval_set_sha256": "abc123",
                "answerable_queries": 14,
                "summary": [
                    {
                        "strategy": "s1",
                        "recall_at_1": 1.0,
                        "recall_at_3": 1.0,
                        "mrr_at_5": 1.0,
                        "fact_at_1": 0.9,
                        "fact_at_3": 1.0,
                        "critical_fact_at_3": 1.0,
                    }
                ],
            }
            nan_f1 = json.loads(json.dumps(base))
            nan_f1["summary"][0]["fact_at_1"] = math.nan
            crit_drop = json.loads(json.dumps(base))
            crit_drop["summary"][0]["critical_fact_at_3"] = 0.99
            no_meta = {"answerable_queries": 14, "summary": base["summary"]}

            (p / "b.json").write_text(json.dumps(base))
            (p / "nan.json").write_text(json.dumps(nan_f1))
            (p / "crit.json").write_text(json.dumps(crit_drop))
            (p / "nometa.json").write_text(json.dumps(no_meta))

            self.assertEqual(_run_diff(p / "b.json", p / "b.json"), 0)
            self.assertEqual(_run_diff(p / "b.json", p / "nan.json"), 1)
            self.assertEqual(_run_diff(p / "b.json", p / "crit.json"), 1)
            self.assertEqual(_run_diff(p / "nometa.json", p / "nometa.json"), 1)


    @unittest.skipUnless(spacy.util.is_package("en_core_web_sm"), "en_core_web_sm not installed")
    def test_graph_spacy_two_hop_bridge_retrieval(self) -> None:
        docs = [
            Document(
                doc_id="DOC-A",
                title="DOC-A",
                content="# DOC-A\n\n## 1.1 Overview\nProject Atlas uses the Zephyr Engine for storage.",
            ),
            Document(
                doc_id="DOC-B",
                title="DOC-B",
                content="# DOC-B\n\n## 2.1 Security\nZephyr Engine requires CMK-EU encryption keys.",
            ),
        ]
        graph_ret = GraphSpacyRetriever(docs)
        hits, trace = graph_ret.retrieve_with_trace("What encryption keys does Project Atlas require?", top_k=2)
        doc_ids = [h.chunk.doc_id for h in hits]
        self.assertIn("DOC-B", doc_ids)
        self.assertTrue(trace.bridge_entities)
        self.assertTrue(any(src.startswith("bridge:") for src, _, _ in trace.edges))

        hybrid_ret = GraphHybridRetriever(docs)
        h_ids = [h.chunk.doc_id for h in hybrid_ret.retrieve("What encryption keys does Project Atlas require?", top_k=2)]
        self.assertIn("DOC-B", h_ids)

    def test_clause_span_attribution_detects_cross_doc_splice(self) -> None:
        retrieved = [
            (
                "SOP-08#fixed-0",
                "SOP-08",
                "Primary health record storage and vector embeddings must remain strictly within EU/EEA regions. Non-EU subprocessors are disallowed",
            ),
            (
                "SOP-01#fixed-2",
                "SOP-01",
                "except when a regulatory hold (HOLD-REG) is active on the study identifier.",
            ),
        ]
        spliced = (
            "Non-EU subprocessors are disallowed except when a regulatory hold (HOLD-REG) "
            "is active on the study identifier. [SOP-08]"
        )
        mapping = clause_span_attribution(spliced, retrieved)
        self.assertEqual(mapping[0][2], "SOP-08")
        self.assertEqual(mapping[1][2], "SOP-01")
        self.assertTrue(has_cross_doc_splice(spliced, retrieved))

        clean = "Non-EU subprocessors are disallowed. [SOP-08]"
        self.assertFalse(has_cross_doc_splice(clean, retrieved))

    def test_scope_matched_cooccurrence_at_600_chars(self) -> None:
        from rag_eval.chunking import load_corpus
        from rag_eval.cli import _load_eval_set
        from rag_eval.metrics import fact_coverage
        from rag_eval.retrievers import NaiveFixedTfidfRetriever, SectionBm25Retriever

        root = Path(__file__).resolve().parents[1]
        docs = load_corpus(root / "corpus" / "docs")
        cases, _ = _load_eval_set(root / "eval" / "eval_set.jsonl")
        answerable = [c for c in cases if c.answerable]

        def _passes_600(ret) -> int:
            ok_count = 0
            for c in answerable:
                rem = 600
                kept: list[tuple[str, str]] = []
                for h in ret.retrieve(c.question, top_k=5):
                    if rem <= 0:
                        break
                    snip = h.chunk.text[:rem]
                    kept.append((h.chunk.doc_id, snip))
                    rem -= len(snip) + 1
                if c.evidence_scope == "single_section":
                    ok = any(fact_coverage(s, c.expected_facts) == 1.0 for _, s in kept)
                else:
                    by_doc: dict[str, list[str]] = {}
                    for doc_id, s in kept:
                        by_doc.setdefault(doc_id, []).append(s)
                    ok = any(
                        fact_coverage("\n".join(parts), c.expected_facts) == 1.0
                        for parts in by_doc.values()
                    )
                ok_count += int(ok)
            return ok_count

        self.assertEqual(_passes_600(SectionBm25Retriever(docs)), 14)
        self.assertEqual(_passes_600(NaiveFixedTfidfRetriever(docs)), 7)


if __name__ == "__main__":
    unittest.main()
