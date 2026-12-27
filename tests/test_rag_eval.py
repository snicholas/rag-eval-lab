import json
from pathlib import Path
import tempfile
import unittest

from rag_eval.chunking import Document, section_aware_chunks
from rag_eval.cli import _run_diff
from rag_eval.metrics import (
    citation_supported,
    fact_coverage,
    is_abstention,
    jaccard_similarity,
    rouge_l_f1,
)


class RagEvalTests(unittest.TestCase):
    def test_section_chunking_preserves_preamble_and_ignores_code_fences(self) -> None:
        doc = Document(
            doc_id="SOP-99",
            title="SOP-99: Override Rules",
            content=(
                "# SOP-99: Override Rules\n\n"
                "Override: during LOCK-42 all exports are suspended.\n\n"
                "## 99.1 Example\n"
                "```markdown\n## Not a real heading\n```\n"
                "Regular body text.\n"
            ),
        )
        chunks = section_aware_chunks([doc])
        self.assertEqual(len(chunks), 2)
        self.assertIn("LOCK-42", chunks[0].text)
        self.assertIn("Not a real heading", chunks[1].text)

    def test_fact_coverage_uses_word_boundaries(self) -> None:
        self.assertEqual(fact_coverage("Wait 13.0 days", ["3.0"]), 0.0)
        self.assertEqual(fact_coverage("Notify within 24 hours", ["4 hours"]), 0.0)
        self.assertEqual(fact_coverage("Operation is not permitted", ["permitted"]), 1.0)
        self.assertEqual(fact_coverage("Operation is permitted", ["not permitted"]), 0.0)
        self.assertEqual(fact_coverage("Drop > 3.0 points", ["3.0"]), 1.0)

    def test_citation_and_abstention_checks(self) -> None:
        self.assertTrue(citation_supported("See [SOP-01 | 1.1] for retention.", ["SOP-01"]))
        self.assertFalse(citation_supported("See [SOP-01] and [FAKE-99].", ["SOP-01"]))
        self.assertTrue(
            is_abstention("INSUFFICIENT EVIDENCE: This question is not covered in the provided policy documents.")
        )
        self.assertFalse(is_abstention("This case is not covered by the exemption; retain for 15 years."))

    def test_rouge_and_jaccard_behavior(self) -> None:
        ref = "Retention is 15 years except when HOLD-REG is active."
        self.assertGreater(rouge_l_f1(ref, ref), 0.99)
        self.assertGreater(jaccard_similarity(ref, ref), 0.99)

    def test_diff_fails_on_fact_regression_or_missing_strategy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            base = {
                "answerable_queries": 14,
                "summary": [
                    {"strategy": "s1", "recall_at_1": 1.0, "recall_at_3": 1.0, "mrr_at_5": 1.0, "fact_at_3": 1.0}
                ],
            }
            regressed_fact = {
                "answerable_queries": 14,
                "summary": [
                    {"strategy": "s1", "recall_at_1": 1.0, "recall_at_3": 1.0, "mrr_at_5": 1.0, "fact_at_3": 0.9}
                ],
            }
            missing_strat = {"answerable_queries": 14, "summary": []}
            (p / "b.json").write_text(json.dumps(base))
            (p / "r.json").write_text(json.dumps(regressed_fact))
            (p / "m.json").write_text(json.dumps(missing_strat))

            self.assertEqual(_run_diff(p / "b.json", p / "b.json"), 0)
            self.assertEqual(_run_diff(p / "b.json", p / "r.json"), 1)
            self.assertEqual(_run_diff(p / "b.json", p / "m.json"), 1)


if __name__ == "__main__":
    unittest.main()
