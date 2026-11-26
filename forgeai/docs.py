"""Document loading, inventory and chunking.

Handles the formats an unseen review folder is likely to contain: PDF, TXT/MD,
CSV and DOCX. CSVs are chunked one row per chunk (with the header repeated) so a
row is always retrieved whole; they are also exposed to the csv_lookup tool.
"""
from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass, asdict
from pathlib import Path

TEXT_EXT = {".txt", ".md"}
SUPPORTED = {".pdf", ".txt", ".md", ".csv", ".docx"}


@dataclass
class Document:
    doc_id: str          # file name, used in citations
    path: str
    kind: str            # pdf | text | csv | docx
    text: str            # full plain text (for csv: rendered rows)
    pages: int = 1
    rows: int = 0
    columns: list | None = None


@dataclass
class Chunk:
    chunk_id: str        # "<doc_id>#<n>"
    doc_id: str
    text: str
    section: str = ""

    def to_dict(self):
        return asdict(self)


def _read_pdf(path: Path) -> tuple[str, int]:
    from pypdf import PdfReader
    r = PdfReader(str(path))
    pages = [(p.extract_text() or "") for p in r.pages]
    return "\n\n".join(pages), len(pages)


def _read_docx(path: Path) -> str:
    try:
        import docx  # python-docx
    except ImportError:
        return ""
    d = docx.Document(str(path))
    return "\n\n".join(p.text for p in d.paragraphs if p.text.strip())


def _clean(text: str) -> str:
    text = text.replace("\r", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_folder(folder: str | Path) -> list[Document]:
    folder = Path(folder)
    docs: list[Document] = []
    for p in sorted(folder.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in SUPPORTED or p.name.startswith("."):
            continue
        ext = p.suffix.lower()
        doc_id = str(p.relative_to(folder))
        if ext == ".pdf":
            text, n = _read_pdf(p)
            docs.append(Document(doc_id, str(p), "pdf", _clean(text), pages=n))
        elif ext in TEXT_EXT:
            docs.append(Document(doc_id, str(p), "text", _clean(p.read_text(errors="ignore"))))
        elif ext == ".docx":
            docs.append(Document(doc_id, str(p), "docx", _clean(_read_docx(p))))
        elif ext == ".csv":
            raw = p.read_text(errors="ignore")
            rows = list(csv.DictReader(io.StringIO(raw)))
            cols = list(rows[0].keys()) if rows else []
            rendered = "\n".join("; ".join(f"{k}: {v}" for k, v in r.items()) for r in rows)
            docs.append(Document(doc_id, str(p), "csv", rendered, rows=len(rows), columns=cols))
    return docs


def inventory(docs: list[Document]) -> dict:
    """Compact, model-friendly summary of the folder used by intake + generator."""
    items = []
    for d in docs:
        words = len(d.text.split())
        item = {"doc_id": d.doc_id, "kind": d.kind, "words": words}
        if d.kind == "csv":
            item.update(rows=d.rows, columns=d.columns, sample=d.text.split("\n")[:2])
        else:
            heads = _headings(d.text)[:12]
            item.update(pages=d.pages, headings=heads, opening=" ".join(d.text.split()[:60]))
        items.append(item)
    return {"documents": items, "total_words": sum(i["words"] for i in items),
            "has_csv": any(d.kind == "csv" for d in docs)}


_HEAD_RE = re.compile(r"^\s*((\d+(\.\d+)*\.?)\s+[A-Z][^\n]{2,80}|[A-Z][A-Z &/\-,]{4,80})\s*$")


def _headings(text: str) -> list[str]:
    out = []
    for line in text.split("\n"):
        line = line.strip()
        if _HEAD_RE.match(line) and len(line.split()) <= 12:
            out.append(line)
    return out


def chunk_documents(docs: list[Document], chunk_words: int = 180, overlap_words: int = 40) -> list[Chunk]:
    chunks: list[Chunk] = []
    for d in docs:
        if d.kind == "csv":
            header = ", ".join(d.columns or [])
            for i, line in enumerate(d.text.split("\n")):
                if line.strip():
                    chunks.append(Chunk(f"{d.doc_id}#{i}", d.doc_id, f"[{d.doc_id} row {i + 1}] {line}", section=header))
            continue
        chunks.extend(_chunk_text(d, chunk_words, overlap_words))
    return chunks


def _chunk_text(d: Document, size: int, overlap: int) -> list[Chunk]:
    """Section-aware sliding window. Lines are grouped under the nearest heading; sections are
    split into sentences; chunks never mix sections unless a section is tiny, and each chunk is
    prefixed with '[doc | section]' so a retrieved fragment still says where it came from."""
    sections: list[tuple[str, list[str]]] = [("", [])]
    for line in d.text.split("\n"):
        ln = line.strip()
        if not ln:
            continue
        if ln.startswith("#"):
            sections.append((ln.lstrip("#").strip(), []))
            continue
        if _HEAD_RE.match(ln) and len(ln.split()) <= 12 and not ln.endswith("."):
            sections.append((ln, []))
        else:
            sections[-1][1].append(ln)
    units: list[tuple[str, str]] = []
    for sec, lines in sections:
        body = re.sub(r"\s+", " ", " ".join(lines)).strip()
        for piece in re.split(r"(?<=[a-z0-9%)][.!?])\s+(?=[A-Z(])", body):
            if piece.strip():
                units.append((sec, piece.strip()))
    chunks: list[Chunk] = []
    buf: list[tuple[str, str]] = []  # (section, sentence)
    n = 0

    def flush():
        nonlocal n
        if buf:
            secs = list(dict.fromkeys(s for s, _ in buf if s))
            label = " / ".join(secs)
            prefix = f"[{d.doc_id}{' | ' + label if label else ''}] "
            chunks.append(Chunk(f"{d.doc_id}#{n}", d.doc_id, prefix + " ".join(x for _, x in buf), section=label))
            n += 1

    for sec, u in units:
        wc = sum(len(x.split()) for _, x in buf)
        if buf and sec != buf[-1][0] and wc >= size * 0.35:
            flush()  # section boundary with a reasonably full buffer: start a fresh chunk
            buf = []
        buf.append((sec, u))
        if sum(len(x.split()) for _, x in buf) >= size:
            flush()
            keep, w = [], 0
            for item in reversed(buf):
                if w + len(item[1].split()) > overlap or item[0] != sec:
                    break
                keep.insert(0, item)
                w += len(item[1].split())
            buf = keep
    if buf and (not chunks or not chunks[-1].text.endswith(" ".join(x for _, x in buf))):
        flush()
    return chunks
