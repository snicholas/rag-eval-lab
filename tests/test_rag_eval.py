import json
from pathlib import Path
import tempfile
import unittest

from rag_eval.chunking import Document, section_aware_chunks
from rag_eval.cli import SCHEMA_VERSION, _run_diff
from rag_eval.generator import generate_answer
from rag_eval.metrics import (
    citation_supported,
    extract_citations,
    fact_coverage,
    is_abstention,
    jaccard_similarity,
    rouge_l_f1,
)
from rag_eval.retrievers import SectionBm25Retriever, SectionHybridRrfRetriever


class RagEvalTests(unittest.TestCase):
    def test_section_chunking_fences_and_single_line_doc(self) -> None:
        doc_fenced = Document(
            doc_id="SOP-99",
            title="SOP-99: Override Rules",
            content=(
                "# SOP-99: Override Rules\n\n"
                "Override: during LOCK-42 all exports are suspended.\n\n"
                "## 99.1 Example\n"
                "~~~~markdown\n"
                "```\n## Not a heading\n```\n"
                "~~~~\n"
                "~~~bash\n## Also not a heading\n~~~\n"
                "Body text.\n"
            ),
        )
        single_line = Document(doc_id="SOP-00", title="Single line rule", content="Single line rule")
        chunks = section_aware_chunks([doc_fenced, single_line])
        self.assertEqual(len(chunks), 3)
        self.assertIn("LOCK-42", chunks[0].text)
        self.assertIn("Not a heading", chunks[1].text)
        self.assertIn("Also not a heading", chunks[1].text)
        self.assertEqual(chunks[2].doc_id, "SOP-00")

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
        self.assertEqual(extract_citations("[SOP-01] see note [1] and [sic]"), ["SOP-01"])
        self.assertEqual(extract_citations("[SOP-01, SOP-02]"), ["SOP-01", "SOP-02"])
        self.assertTrue(citation_supported("See [SOP-01 | 1.1] [1].", ["SOP-01"]))
        self.assertFalse(citation_supported("[SOP-01] [FAKE-99, FAKE-98]", ["SOP-01"]))
        self.assertFalse(citation_supported("[SOP-01][FAKE-99 ]", ["SOP-01"]))
        self.assertTrue(citation_supported("[SOP-01, SOP-02]", ["SOP-01", "SOP-02"]))

    def test_abstention_handles_quotes_and_rejects_hedged_answers(self) -> None:
        self.assertTrue(is_abstention('"INSUFFICIENT EVIDENCE: Not covered."'))
        self.assertTrue(is_abstention("**Insufficient evidence**: Not covered."))
        self.assertFalse(is_abstention(""))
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

    def test_diff_checks_schema_hash_fact_at_1_and_duplicates(self) -> None:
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
                    }
                ],
            }
            reg_f1 = json.loads(json.dumps(base))
            reg_f1["summary"][0]["fact_at_1"] = 0.0
            bad_schema = json.loads(json.dumps(base))
            bad_schema["schema_version"] = "99"
            bad_hash = json.loads(json.dumps(base))
            bad_hash["eval_set_sha256"] = "other"

            (p / "b.json").write_text(json.dumps(base))
            (p / "f1.json").write_text(json.dumps(reg_f1))
            (p / "s.json").write_text(json.dumps(bad_schema))
            (p / "h.json").write_text(json.dumps(bad_hash))

            self.assertEqual(_run_diff(p / "b.json", p / "b.json"), 0)
            self.assertEqual(_run_diff(p / "b.json", p / "f1.json"), 1)
            self.assertEqual(_run_diff(p / "b.json", p / "s.json"), 1)
            self.assertEqual(_run_diff(p / "b.json", p / "h.json"), 1)


if __name__ == "__main__":
    unittest.main()
