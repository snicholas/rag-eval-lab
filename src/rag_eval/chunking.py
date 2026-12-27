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
    if not corpus_dir.exists() or not corpus_dir.is_dir():
        raise FileNotFoundError(f"Corpus directory not found: {corpus_dir}")
    docs: list[Document] = []
    for path in sorted(corpus_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8").strip()
        lines = raw.splitlines()
        title = lines[0].lstrip("# ").strip() if lines else path.stem
        docs.append(Document(doc_id=path.stem, title=title, content=raw))
    if not docs:
        raise ValueError(f"No Markdown documents found in {corpus_dir}")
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
            if idx + chunk_size >= len(doc.content):
                break
            idx += step
            part += 1
    return chunks


def section_aware_chunks(docs: list[Document]) -> list[Chunk]:
    """Split on Markdown H2 headings (outside fenced ``` / ~~~ blocks) and preserve preamble."""
    fence_re = re.compile(r"^\s*(`{3,}|~{3,})")
    chunks: list[Chunk] = []
    for doc in docs:
        lines = doc.content.splitlines()
        sections: list[tuple[str, list[str]]] = []
        current_title = "Preamble"
        current_lines: list[str] = []
        fence_char: str | None = None
        fence_len = 0

        for line in lines:
            fence_match = fence_re.match(line)
            if fence_match:
                marker = fence_match.group(1)
                rest = line[fence_match.end() :]
                if fence_char is None:
                    # Ignore single-line inline fenced snippets like ```x = 1```
                    if marker not in rest:
                        fence_char = marker[0]
                        fence_len = len(marker)
                elif marker[0] == fence_char and len(marker) >= fence_len and not rest.strip():
                    fence_char = None
                    fence_len = 0

            if fence_char is None and line.startswith("## "):
                if any(ln.strip() for ln in current_lines):
                    sections.append((current_title, current_lines))
                current_title = line[3:].strip()
                current_lines = [line]
            else:
                current_lines.append(line)

        if any(ln.strip() for ln in current_lines):
            sections.append((current_title, current_lines))

        has_h2 = any(title != "Preamble" for title, _ in sections)
        for i, (sec_title, sec_lines) in enumerate(sections):
            body = "\n".join(sec_lines).strip()
            if has_h2 and sec_title == "Preamble" and body.lstrip("# ").strip() == doc.title:
                continue
            contextual_text = body if body.startswith(f"# {doc.title}") else f"{doc.title}\n{body}"
            chunks.append(
                Chunk(
                    doc_id=doc.doc_id,
                    chunk_id=f"{doc.doc_id}#sec-{i}",
                    section=sec_title,
                    text=contextual_text,
                )
            )
    return chunks
