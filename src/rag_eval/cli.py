from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time

from rich.console import Console
from rich.table import Table

from rag_eval.chunking import load_corpus
from rag_eval.generator import generate_answer
from rag_eval.metrics import (
    fact_coverage,
    has_valid_citation,
    is_abstention,
    jaccard_similarity,
    recall_at_k,
    reciprocal_rank,
    rouge_l_f1,
)
from rag_eval.retrievers import (
    NaiveFixedTfidfRetriever,
    SectionBm25Retriever,
    SectionHybridRrfRetriever,
)

console = Console()


@dataclass(frozen=True)
class EvalCase:
    id: str
    category: str
    question: str
    expected_doc_ids: list[str]
    expected_facts: list[str]
    gold_reference: str
    answerable: bool


def _load_eval_set(path: Path) -> list[EvalCase]:
    cases: list[EvalCase] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        cases.append(EvalCase(**raw))
    return cases


def _build_retrievers(docs):
    return [
        NaiveFixedTfidfRetriever(docs),
        SectionBm25Retriever(docs),
        SectionHybridRrfRetriever(docs),
    ]


def _run_benchmark(root: Path, out_prefix: str = "latest") -> int:
    docs = load_corpus(root / "corpus" / "docs")
    cases = [c for c in _load_eval_set(root / "eval" / "eval_set.jsonl") if c.answerable]
    retrievers = _build_retrievers(docs)

    summary_rows: list[dict] = []
    category_rows: dict[str, dict[str, dict]] = defaultdict(dict)

    for retriever in retrievers:
        r1_list, r3_list, mrr_list, fact3_list, lat_list = [], [], [], [], []
        by_cat: dict[str, list[dict]] = defaultdict(list)

        for case in cases:
            t0 = time.perf_counter()
            hits = retriever.retrieve(case.question, top_k=5)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            doc_ids = [h.chunk.doc_id for h in hits]
            top3_text = "\n".join(h.chunk.text for h in hits[:3])

            r1 = recall_at_k(doc_ids, case.expected_doc_ids, 1)
            r3 = recall_at_k(doc_ids, case.expected_doc_ids, 3)
            mrr = reciprocal_rank(doc_ids, case.expected_doc_ids)
            f3 = fact_coverage(top3_text, case.expected_facts)

            r1_list.append(r1)
            r3_list.append(r3)
            mrr_list.append(mrr)
            fact3_list.append(f3)
            lat_list.append(elapsed_ms)
            by_cat[case.category].append({"r1": r1, "r3": r3, "mrr": mrr, "f3": f3})

        row = {
            "strategy": retriever.name,
            "chunks": len(retriever.chunks),
            "recall_at_1": round(sum(r1_list) / len(r1_list), 3),
            "recall_at_3": round(sum(r3_list) / len(r3_list), 3),
            "mrr_at_5": round(sum(mrr_list) / len(mrr_list), 3),
            "fact_in_top3": round(sum(fact3_list) / len(fact3_list), 3),
            "avg_latency_ms": round(sum(lat_list) / len(lat_list), 2),
        }
        summary_rows.append(row)

        for cat, items in by_cat.items():
            category_rows[retriever.name][cat] = {
                "recall_at_1": round(sum(x["r1"] for x in items) / len(items), 3),
                "recall_at_3": round(sum(x["r3"] for x in items) / len(items), 3),
                "mrr_at_5": round(sum(x["mrr"] for x in items) / len(items), 3),
                "fact_in_top3": round(sum(x["f3"] for x in items) / len(items), 3),
            }

    table = Table(title="Stage 1: Retrieval Benchmark (Answerable Queries, n=14)")
    for col in ["Strategy", "Chunks", "Recall@1", "Recall@3", "MRR@5", "Fact@3", "Latency (ms)"]:
        table.add_column(col, justify="right" if col != "Strategy" else "left")

    for r in summary_rows:
        table.add_row(
            r["strategy"],
            str(r["chunks"]),
            f"{r['recall_at_1']:.3f}",
            f"{r['recall_at_3']:.3f}",
            f"{r['mrr_at_5']:.3f}",
            f"{r['fact_in_top3']:.3f}",
            f"{r['avg_latency_ms']:.2f}",
        )
    console.print(table)

    cat_table = Table(title="Per-Category Breakdown (Recall@1 / Fact@3)")
    cat_table.add_column("Strategy")
    categories = sorted({c.category for c in cases})
    for cat in categories:
        cat_table.add_column(cat, justify="right")
    for r in summary_rows:
        name = r["strategy"]
        cat_table.add_row(
            name,
            *[
                f"{category_rows[name][c]['recall_at_1']:.2f} / {category_rows[name][c]['fact_in_top3']:.2f}"
                for c in categories
            ],
        )
    console.print(cat_table)

    reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "corpus_docs": len(docs),
        "answerable_queries": len(cases),
        "summary": summary_rows,
        "by_category": category_rows,
    }
    (reports_dir / f"{out_prefix}.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    return 0


def _run_generate(root: Path, strategy: str, offline: bool) -> int:
    docs = load_corpus(root / "corpus" / "docs")
    cases = _load_eval_set(root / "eval" / "eval_set.jsonl")
    retrievers = {r.name: r for r in _build_retrievers(docs)}
    if strategy not in retrievers:
        console.print(f"[red]Unknown strategy:[/red] {strategy}")
        return 2
    retriever = retrievers[strategy]

    answerable_facts, answerable_cites, answerable_jaccard, answerable_rouge = [], [], [], []
    abstention_ok, abstention_total = 0, 0
    backend_used = ""

    for case in cases:
        hits = retriever.retrieve(case.question, top_k=3)
        answer, backend_used = generate_answer(case.question, hits, offline=offline)
        if case.answerable:
            answerable_facts.append(fact_coverage(answer, case.expected_facts))
            answerable_cites.append(1.0 if has_valid_citation(answer, case.expected_doc_ids) else 0.0)
            answerable_jaccard.append(jaccard_similarity(answer, case.gold_reference))
            answerable_rouge.append(rouge_l_f1(answer, case.gold_reference))
        else:
            abstention_total += 1
            if is_abstention(answer):
                abstention_ok += 1

    table = Table(title=f"Stage 2: Generation & Abstention Audit ({strategy} | {backend_used})")
    table.add_column("Metric")
    table.add_column("Score", justify="right")
    table.add_row("Answerable Fact Coverage", f"{sum(answerable_facts) / len(answerable_facts):.3f}")
    table.add_row("ROUGE-L F1 (vs gold)", f"{sum(answerable_rouge) / len(answerable_rouge):.3f}")
    table.add_row("Jaccard Similarity (vs gold)", f"{sum(answerable_jaccard) / len(answerable_jaccard):.3f}")
    table.add_row("Valid Citation Rate", f"{sum(answerable_cites) / len(answerable_cites):.3f}")
    table.add_row("Out-of-Scope Abstention", f"{abstention_ok / max(1, abstention_total):.3f}")
    console.print(table)
    return 0


def _run_diff(baseline_path: Path, candidate_path: Path) -> int:
    base = {r["strategy"]: r for r in json.loads(baseline_path.read_text())["summary"]}
    cand = {r["strategy"]: r for r in json.loads(candidate_path.read_text())["summary"]}
    regressed = False
    for name, c in cand.items():
        b = base.get(name)
        if not b:
            continue
        delta_r3 = c["recall_at_3"] - b["recall_at_3"]
        delta_mrr = c["mrr_at_5"] - b["mrr_at_5"]
        console.print(
            f"{name}: Recall@3 {b['recall_at_3']:.3f} -> {c['recall_at_3']:.3f} ({delta_r3:+.3f}), "
            f"MRR@5 {b['mrr_at_5']:.3f} -> {c['mrr_at_5']:.3f} ({delta_mrr:+.3f})"
        )
        if delta_r3 < -0.02 or delta_mrr < -0.02:
            regressed = True
    return 1 if regressed else 0


def main() -> None:
    parser = argparse.ArgumentParser(prog="rag-eval")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    sub = parser.add_subparsers(dest="cmd", required=True)

    bench = sub.add_parser("benchmark", help="Run Stage 1 retrieval benchmark")
    bench.add_argument("--out", default="latest", help="Output report name prefix")

    gen = sub.add_parser("generate", help="Run Stage 2 generation & abstention audit")
    gen.add_argument("--strategy", default="section_hybrid_rrf")
    gen.add_argument("--offline", action="store_true")

    diff = sub.add_parser("diff", help="Compare two benchmark JSON reports")
    diff.add_argument("baseline", type=Path)
    diff.add_argument("candidate", type=Path)

    args = parser.parse_args()
    if args.cmd == "benchmark":
        sys.exit(_run_benchmark(args.root, out_prefix=args.out))
    if args.cmd == "generate":
        sys.exit(_run_generate(args.root, strategy=args.strategy, offline=args.offline))
    if args.cmd == "diff":
        sys.exit(_run_diff(args.baseline, args.candidate))
