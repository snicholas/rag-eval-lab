from __future__ import annotations

import json
from pathlib import Path
import random
import shutil

from datasets import load_dataset


def prepare_musique_subset(
    root: Path,
    limit: int = 60,
    seed: int = 42,
) -> tuple[int, int]:
    """Download a deterministic MuSiQue validation subset into corpus/musique_docs and eval/musique_eval_set.jsonl."""
    ds = load_dataset("bdsaglam/musique", split="validation")
    answerable_indices = [i for i, row in enumerate(ds) if row.get("answerable", True)]
    rng = random.Random(seed)
    rng.shuffle(answerable_indices)
    chosen = [ds[i] for i in answerable_indices[:limit]]

    corpus_dir = root / "corpus" / "musique_docs"
    if corpus_dir.exists():
        shutil.rmtree(corpus_dir)
    corpus_dir.mkdir(parents=True, exist_ok=True)

    eval_path = root / "eval" / "musique_eval_set.jsonl"
    eval_path.parent.mkdir(parents=True, exist_ok=True)

    para_to_id: dict[tuple[str, str], str] = {}
    eval_lines: list[str] = []

    for q_idx, row in enumerate(chosen, start=1):
        expected_doc_ids: list[str] = []
        for para in row["paragraphs"]:
            title = str(para.get("title", "")).strip()
            text = str(para.get("paragraph_text", "")).strip()
            key = (title, text)
            if key not in para_to_id:
                doc_id = f"MQ-{len(para_to_id) + 1:04d}"
                para_to_id[key] = doc_id
                (corpus_dir / f"{doc_id}.md").write_text(
                    f"# {title}\n\n{text}\n", encoding="utf-8"
                )
            else:
                doc_id = para_to_id[key]

            if para.get("is_supporting"):
                if doc_id not in expected_doc_ids:
                    expected_doc_ids.append(doc_id)

        raw_id = str(row.get("id", ""))
        hop_prefix = raw_id.split("__", 1)[0]
        if hop_prefix.startswith("2hop"):
            cat = "2hop"
        elif hop_prefix.startswith("3hop"):
            cat = "3hop"
        elif hop_prefix.startswith("4hop"):
            cat = "4hop"
        else:
            cat = "multihop"

        answer = str(row.get("answer", "")).strip()
        record = {
            "id": f"mq{q_idx:03d}",
            "category": cat,
            "question": str(row.get("question", "")).strip(),
            "expected_doc_ids": expected_doc_ids,
            "expected_facts": [answer] if answer else [],
            "gold_reference": answer,
            "answerable": True,
            "critical": False,
        }
        eval_lines.append(json.dumps(record))

    eval_path.write_text("\n".join(eval_lines) + "\n", encoding="utf-8")
    return len(para_to_id), len(eval_lines)
