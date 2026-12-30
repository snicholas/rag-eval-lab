from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import httpx
from rich.console import Console
from rich.table import Table

from rag_eval.chunking import load_corpus
from rag_eval.generator import generate_answer
from rag_eval.graph_retriever import (
    GraphHybridRetriever,
    GraphSemanticHybridRetriever,
    GraphSemanticRetriever,
    GraphSpacyRetriever,
)
from rag_eval.metrics import (
    citation_supported,
    fact_coverage,
    is_abstention,
    jaccard_similarity,
    recall_at_k,
    reciprocal_rank,
    rouge_l_f1,
)
from rag_eval.musique import prepare_musique_subset
from rag_eval.retrievers import (
    NaiveFixedTfidfRetriever,
    SectionBm25Retriever,
    SectionHybridRrfRetriever,
)

console = Console()
SCHEMA_VERSION = "1.3"


@dataclass(frozen=True)
class EvalCase:
    id: str
    category: str
    question: str
    expected_doc_ids: list[str]
    expected_facts: list[str]
    gold_reference: str
    answerable: bool
    critical: bool = False
    evidence_scope: str = "single_section"


def _load_eval_set(path: Path) -> tuple[list[EvalCase], str]:
    if not path.exists():
        raise FileNotFoundError(f"Eval set not found: {path}")
    raw_bytes = path.read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()[:16]
    cases: list[EvalCase] = []
    for line in raw_bytes.decode("utf-8").splitlines():
        if not line.strip():
            continue
        cases.append(EvalCase(**json.loads(line)))
    if not cases:
        raise ValueError(f"Eval set is empty: {path}")
    return cases, digest


_STRATEGY_FACTORIES = {
    "naive_fixed_tfidf": NaiveFixedTfidfRetriever,
    "section_bm25": SectionBm25Retriever,
    "section_hybrid_rrf": SectionHybridRrfRetriever,
    "graph_spacy": GraphSpacyRetriever,
    "graph_hybrid": GraphHybridRetriever,
    "graph_semantic": GraphSemanticRetriever,
    "graph_semantic_hybrid": GraphSemanticHybridRetriever,
}


def _has_spacy_model() -> bool:
    import spacy.util

    return spacy.util.is_package("en_core_web_sm")


def _build_retrievers(docs, with_semantic: bool = False):
    names = [
        "naive_fixed_tfidf",
        "section_bm25",
        "section_hybrid_rrf",
    ]
    if _has_spacy_model() or with_semantic:
        names.extend(["graph_spacy", "graph_hybrid"])
    if with_semantic:
        names.extend(["graph_semantic", "graph_semantic_hybrid"])
    return [_STRATEGY_FACTORIES[n](docs) for n in names]


def _run_benchmark(
    root: Path, corpus_rel: Path, eval_rel: Path, out_prefix: str = "latest", with_semantic: bool = False
) -> int:
    docs = load_corpus(root / corpus_rel)
    all_cases, eval_sha = _load_eval_set(root / eval_rel)
    cases = [c for c in all_cases if c.answerable]
    if not cases:
        console.print("[red]No answerable cases found in eval set[/red]")
        return 2
    retrievers = _build_retrievers(docs, with_semantic=with_semantic)

    summary_rows: list[dict] = []
    category_rows: dict[str, dict[str, dict]] = defaultdict(dict)

    for retriever in retrievers:
        r1_list, r3_list, mrr_list, f1_list, f3_list, crit_f3_list = [], [], [], [], [], []
        by_cat: dict[str, list[dict]] = defaultdict(list)

        for case in cases:
            hits = retriever.retrieve(case.question, top_k=5)
            doc_ids = [h.chunk.doc_id for h in hits]
            top1_text = hits[0].chunk.text if hits else ""
            top3_text = "\n".join(h.chunk.text for h in hits[:3])

            r1 = recall_at_k(doc_ids, case.expected_doc_ids, 1)
            r3 = recall_at_k(doc_ids, case.expected_doc_ids, 3)
            mrr = reciprocal_rank(doc_ids, case.expected_doc_ids)
            f1 = fact_coverage(top1_text, case.expected_facts)
            f3 = fact_coverage(top3_text, case.expected_facts)

            r1_list.append(r1)
            r3_list.append(r3)
            mrr_list.append(mrr)
            f1_list.append(f1)
            f3_list.append(f3)
            if case.critical:
                crit_f3_list.append(f3)
            by_cat[case.category].append({"r1": r1, "f1": f1, "f3": f3})

        row = {
            "strategy": retriever.name,
            "chunks": len(retriever.chunks),
            "recall_at_1": round(sum(r1_list) / len(r1_list), 3),
            "recall_at_3": round(sum(r3_list) / len(r3_list), 3),
            "mrr_at_5": round(sum(mrr_list) / len(mrr_list), 3),
            "fact_at_1": round(sum(f1_list) / len(f1_list), 3),
            "fact_at_3": round(sum(f3_list) / len(f3_list), 3),
            "critical_fact_at_3": (
                round(sum(crit_f3_list) / len(crit_f3_list), 3) if crit_f3_list else 1.0
            ),
        }
        summary_rows.append(row)

        for cat, items in by_cat.items():
            category_rows[retriever.name][cat] = {
                "recall_at_1": round(sum(x["r1"] for x in items) / len(items), 3),
                "fact_at_1": round(sum(x["f1"] for x in items) / len(items), 3),
                "fact_at_3": round(sum(x["f3"] for x in items) / len(items), 3),
            }

    table = Table(title=f"Stage 1: Retrieval Benchmark (Answerable Queries, n={len(cases)})")
    for col in ["Strategy", "Chunks", "Recall@1", "Recall@3", "MRR@5", "Fact@1", "Fact@3"]:
        table.add_column(col, justify="right" if col != "Strategy" else "left")

    for r in summary_rows:
        table.add_row(
            r["strategy"],
            str(r["chunks"]),
            f"{r['recall_at_1']:.3f}",
            f"{r['recall_at_3']:.3f}",
            f"{r['mrr_at_5']:.3f}",
            f"{r['fact_at_1']:.3f}",
            f"{r['fact_at_3']:.3f}",
        )
    console.print(table)

    cat_table = Table(title="Per-Category Breakdown (Fact@1 / Fact@3)")
    cat_table.add_column("Strategy")
    categories = sorted({c.category for c in cases})
    for cat in categories:
        cat_table.add_column(cat, justify="right")
    for r in summary_rows:
        name = r["strategy"]
        cat_table.add_row(
            name,
            *[
                f"{category_rows[name][c]['fact_at_1']:.2f} / {category_rows[name][c]['fact_at_3']:.2f}"
                for c in categories
            ],
        )
    console.print(cat_table)

    reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(out_prefix).name or "latest"
    payload = {
        "schema_version": SCHEMA_VERSION,
        "eval_set_sha256": eval_sha,
        "corpus_docs": len(docs),
        "answerable_queries": len(cases),
        "summary": summary_rows,
        "by_category": category_rows,
    }
    (reports_dir / f"{safe_name}.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    return 0


def _run_budget_sweep(root: Path, corpus_rel: Path, eval_rel: Path) -> int:
    """Compare fact coverage across equal character context budgets (top-k concatenated)."""
    docs = load_corpus(root / corpus_rel)
    all_cases, _ = _load_eval_set(root / eval_rel)
    cases = [c for c in all_cases if c.answerable]
    naive = NaiveFixedTfidfRetriever(docs)
    sec_bm25 = SectionBm25Retriever(docs)
    budgets = (220, 300, 400, 600, 1000)

    table = Table(title="Equal Context-Budget Comparison (Fact Coverage)")
    table.add_column("Context Budget (chars)", justify="right")
    table.add_column("naive_fixed_tfidf", justify="right")
    table.add_column("section_bm25", justify="right")

    for budget in budgets:
        naive_scores, bm25_scores = [], []
        for case in cases:
            n_ctx = "\n".join(h.chunk.text for h in naive.retrieve(case.question, top_k=5))[:budget]
            b_ctx = "\n".join(h.chunk.text for h in sec_bm25.retrieve(case.question, top_k=5))[:budget]
            naive_scores.append(fact_coverage(n_ctx, case.expected_facts))
            bm25_scores.append(fact_coverage(b_ctx, case.expected_facts))
        table.add_row(
            str(budget),
            f"{sum(naive_scores) / len(naive_scores):.3f}",
            f"{sum(bm25_scores) / len(bm25_scores):.3f}",
        )
    console.print(table)
    return 0


def _run_generate(
    root: Path, corpus_rel: Path, eval_rel: Path, strategy: str, live: bool, limit: int | None = None
) -> int:
    if strategy not in _STRATEGY_FACTORIES:
        console.print(f"[red]Unknown strategy:[/red] {strategy}")
        return 2
    docs = load_corpus(root / corpus_rel)
    known_doc_ids = {d.doc_id for d in docs}
    cases, _ = _load_eval_set(root / eval_rel)
    if limit is not None and limit > 0:
        cases = cases[:limit]
    retriever = _STRATEGY_FACTORIES[strategy](docs)

    answerable_facts, answerable_cites, answerable_jaccard, answerable_rouge = [], [], [], []
    false_abstentions = 0
    abstention_ok, abstention_total = 0, 0
    backend_used = ""

    for case in cases:
        hits = retriever.retrieve(case.question, top_k=3)
        answer, backend_used = generate_answer(case.question, hits, live=live)
        if case.answerable:
            if is_abstention(answer):
                false_abstentions += 1
            answerable_facts.append(fact_coverage(answer, case.expected_facts))
            answerable_cites.append(
                1.0 if citation_supported(answer, case.expected_doc_ids, known_doc_ids=known_doc_ids) else 0.0
            )
            answerable_jaccard.append(jaccard_similarity(answer, case.gold_reference))
            answerable_rouge.append(rouge_l_f1(answer, case.gold_reference))
        else:
            abstention_total += 1
            if is_abstention(answer):
                abstention_ok += 1

    n_ans = len(answerable_facts)
    table = Table(title=f"Stage 2: Generation & Abstention Audit ({strategy} | {backend_used})")
    table.add_column("Metric")
    table.add_column("Score", justify="right")
    table.add_row("Answerable Fact Coverage", f"{sum(answerable_facts) / n_ans:.3f}" if n_ans else "N/A")
    table.add_row("ROUGE-L F1 (vs gold)", f"{sum(answerable_rouge) / n_ans:.3f}" if n_ans else "N/A")
    table.add_row("Jaccard Similarity (vs gold)", f"{sum(answerable_jaccard) / n_ans:.3f}" if n_ans else "N/A")
    table.add_row("Supported Citation Rate", f"{sum(answerable_cites) / n_ans:.3f}" if n_ans else "N/A")
    table.add_row("False Abstention Rate", f"{false_abstentions / n_ans:.3f}" if n_ans else "N/A")
    table.add_row(
        "Out-of-Scope Abstention",
        f"{abstention_ok / abstention_total:.3f}" if abstention_total else "N/A",
    )
    console.print(table)
    return 0


def _index_summary(rows: list[dict]) -> dict[str, dict] | None:
    seen: dict[str, dict] = {}
    for row in rows:
        name = row.get("strategy")
        if not name or name in seen:
            return None
        seen[name] = row
    return seen


def _run_diff(baseline_path: Path, candidate_path: Path, max_drop: float = 0.02) -> int:
    base_raw = json.loads(baseline_path.read_text(encoding="utf-8"))
    cand_raw = json.loads(candidate_path.read_text(encoding="utf-8"))

    for field in ("schema_version", "eval_set_sha256", "answerable_queries"):
        if base_raw.get(field) in (None, "") or cand_raw.get(field) in (None, ""):
            console.print(f"[red]Incomparable reports:[/red] missing required field {field}.")
            return 1
        if base_raw.get(field) != cand_raw.get(field):
            console.print(f"[red]Incomparable reports:[/red] {field} differs.")
            return 1

    base = _index_summary(base_raw.get("summary", []))
    cand = _index_summary(cand_raw.get("summary", []))
    if not base or not cand or set(base) != set(cand):
        console.print("[red]Incomparable reports:[/red] missing, duplicate, or mismatched strategies.")
        return 1

    regressed = False
    tol = max_drop + 1e-9
    metrics = ("recall_at_1", "recall_at_3", "mrr_at_5", "fact_at_1", "fact_at_3", "critical_fact_at_3")
    for name in sorted(base):
        b, c = base[name], cand[name]
        for m in metrics:
            for label, row in (("baseline", b), ("candidate", c)):
                val = row.get(m)
                if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val) or not (0.0 <= val <= 1.0):
                    console.print(f"[red]Invalid metric {m} in {label} for {name}:[/red] {val}")
                    return 1
        deltas = {m: round(c[m] - b[m], 4) for m in metrics}
        console.print(
            f"{name}: R@1 {deltas['recall_at_1']:+.3f}, R@3 {deltas['recall_at_3']:+.3f}, "
            f"MRR@5 {deltas['mrr_at_5']:+.3f}, Fact@1 {deltas['fact_at_1']:+.3f}, "
            f"Fact@3 {deltas['fact_at_3']:+.3f}, Crit@3 {deltas['critical_fact_at_3']:+.3f}"
        )
        if any(deltas[m] < -tol for m in ("recall_at_1", "recall_at_3", "mrr_at_5", "fact_at_1", "fact_at_3")):
            regressed = True
        if deltas["critical_fact_at_3"] < -1e-9:
            regressed = True
    return 1 if regressed else 0


def main() -> None:
    parser = argparse.ArgumentParser(prog="rag-eval")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--corpus", type=Path, default=Path("corpus/docs"))
    parser.add_argument("--eval-set", type=Path, default=Path("eval/eval_set.jsonl"))
    sub = parser.add_subparsers(dest="cmd", required=True)

    bench = sub.add_parser("benchmark", help="Run Stage 1 retrieval benchmark")
    bench.add_argument("--out", default="latest", help="Output report name prefix")
    bench.add_argument("--semantic", action="store_true", help="Include fastembed semantic graph strategies")

    sub.add_parser("budget-sweep", help="Compare fact coverage across equal character budgets")

    gen = sub.add_parser("generate", help="Run Stage 2 generation & abstention audit")
    gen.add_argument("--strategy", default="section_hybrid_rrf")
    gen.add_argument("--limit", type=int, default=None, help="Limit number of eval cases")
    mode = gen.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="Deterministic extractive baseline (default)")
    mode.add_argument("--live", action="store_true", help="Use OLLAMA_MODEL or OPENAI_API_KEY")

    diff = sub.add_parser("diff", help="Compare two benchmark JSON reports")
    diff.add_argument("baseline", type=Path)
    diff.add_argument("candidate", type=Path)

    mq = sub.add_parser("prepare-musique", help="Download a deterministic MuSiQue multi-hop subset")
    mq.add_argument("--limit", type=int, default=60)
    mq.add_argument("--seed", type=int, default=42)

    sub.add_parser("ui", help="Launch Streamlit visual retrieval & graph inspector")

    args = parser.parse_args()
    try:
        if args.cmd == "benchmark":
            sys.exit(_run_benchmark(args.root, args.corpus, args.eval_set, out_prefix=args.out, with_semantic=args.semantic))
        if args.cmd == "budget-sweep":
            sys.exit(_run_budget_sweep(args.root, args.corpus, args.eval_set))
        if args.cmd == "generate":
            sys.exit(_run_generate(args.root, args.corpus, args.eval_set, strategy=args.strategy, live=args.live, limit=args.limit))
        if args.cmd == "diff":
            sys.exit(_run_diff(args.baseline, args.candidate))
        if args.cmd == "prepare-musique":
            n_docs, n_q = prepare_musique_subset(args.root, limit=args.limit, seed=args.seed)
            console.print(f"Prepared MuSiQue subset: {n_docs} paragraphs, {n_q} multi-hop queries.")
            sys.exit(0)
        if args.cmd == "ui":
            ui_path = Path(__file__).with_name("ui.py")
            env = dict(os.environ, RAG_EVAL_ROOT=str(args.root.resolve()))
            sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", str(ui_path)], env=env))
    except (FileNotFoundError, ValueError, RuntimeError, httpx.HTTPError) as exc:
        console.print(f"[red]Error:[/red] {exc}")
        sys.exit(2)
