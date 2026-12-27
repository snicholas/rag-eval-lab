from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    content: str


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    chunk_id: str
    section: str
    text: str


def load_corpus(corpus_dir: Path) -> list[Document]:
    """Load Markdown documents from corpus_dir sorted by filename."""
    docs: list[Document] = []
    for path in sorted(corpus_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8").strip()
        lines = raw.splitlines()
        title = lines[0].lstrip("# ").strip() if lines else path.stem
        docs.append(Document(doc_id=path.stem, title=title, content=raw))
    return docs


def fixed_size_chunks(
    docs: list[Document], chunk_size: int = 220, overlap: int = 25
) -> list[Chunk]:
    """Naive fixed-character chunking that ignores Markdown structure."""
    chunks: list[Chunk] = []
    step = max(1, chunk_size - overlap)
    for doc in docs:
        idx = 0
        part = 0
        while idx < len(doc.content):
            snippet = doc.content[idx : idx + chunk_size].strip()
            if snippet:
                chunks.append(
                    Chunk(
                        doc_id=doc.doc_id,
                        chunk_id=f"{doc.doc_id}#fixed-{part}",
                        section="fixed",
                        text=snippet,
                    )
                )
            idx += step
            part += 1
    return chunks


def section_aware_chunks(docs: list[Document]) -> list[Chunk]:
    """Split each document on Markdown H2 headings and preserve doc title context."""
    chunks: list[Chunk] = []
    heading_re = re.compile(r"^##\s+(.+)$", re.MULTILINE)
    for doc in docs:
        matches = list(heading_re.finditer(doc.content))
        if not matches:
            chunks.append(
                Chunk(
                    doc_id=doc.doc_id,
                    chunk_id=f"{doc.doc_id}#sec-0",
                    section=doc.title,
                    text=doc.content,
                )
            )
            continue

        for i, match in enumerate(matches):
            start = match.start()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(doc.content)
            section_title = match.group(1).strip()
            body = doc.content[start:end].strip()
            contextual_text = f"{doc.title}\n{body}"
            chunks.append(
                Chunk(
                    doc_id=doc.doc_id,
                    chunk_id=f"{doc.doc_id}#sec-{i}",
                    section=section_title,
                    text=contextual_text,
                )
            )
    return chunks
