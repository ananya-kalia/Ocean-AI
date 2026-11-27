"""Document loading, profiling and chunking (format-agnostic: pdf, txt, md, csv, json, html, docx)."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

SUPPORTED = {".pdf", ".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".html", ".htm", ".docx"}


@dataclass
class Document:
    doc_id: str  # file name, used as citation source
    path: str
    kind: str  # text | table
    text: str
    headings: list[str] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)
    rows: list[dict[str, str]] = field(default_factory=list)

    @property
    def sha(self) -> str:
        return hashlib.sha256(self.text.encode()).hexdigest()[:16]


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str  # what the model sees (includes a contextual header)
    heading: str = ""
    order: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


# ----------------------------------------------------------------------------- loading
def _read_pdf(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = []
    for p in reader.pages:
        pages.append(p.extract_text() or "")
    return "\n\n".join(pages)


def _read_docx(path: Path) -> str:
    try:
        import docx  # type: ignore
    except ImportError:  # pragma: no cover
        import zipfile

        with zipfile.ZipFile(path) as z:
            xml = z.read("word/document.xml").decode("utf8", "ignore")
        xml = re.sub(r"</w:p>", "\n", xml)
        return re.sub(r"<[^>]+>", "", xml)
    d = docx.Document(str(path))
    return "\n".join(p.text for p in d.paragraphs)


def _clean(text: str) -> str:
    text = text.replace("\r", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"-\n(?=[a-z])", "", text)  # de-hyphenate pdf line breaks
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


_HEADING_RE = re.compile(
    r"^(?:#{1,6}\s+.+|(?:section\s+)?\d+(?:\.\d+)*\.?\s+[A-Z][^\n]{2,80}|[A-Z][A-Z0-9 &/,'()\-]{3,80})$", re.I
)


def _looks_like_heading(line: str) -> bool:
    s = line.strip()
    if not s or len(s) > 90 or s.endswith((".", ",", ";", ":")) and not s.endswith(":"):
        return False
    if s.startswith("#"):
        return True
    if re.match(r"^(?:section\s+)?\d+(?:\.\d+)*\.?\s+[A-Z]", s) and len(s.split()) <= 10:
        return True
    letters = [c for c in s if c.isalpha()]
    return len(letters) > 3 and all(c.isupper() for c in letters) and len(s.split()) <= 10


def load_document(path: Path) -> Document | None:
    ext = path.suffix.lower()
    if ext not in SUPPORTED:
        return None
    if ext in {".csv", ".tsv"}:
        raw = path.read_text(encoding="utf-8-sig", errors="ignore")
        dialect = "excel-tab" if ext == ".tsv" else "excel"
        reader = csv.DictReader(io.StringIO(raw), dialect=dialect)
        rows = [{(k or "").strip(): (v or "").strip() for k, v in r.items()} for r in reader]
        cols = [c.strip() for c in (reader.fieldnames or [])]
        return Document(path.name, str(path), "table", raw, columns=cols, rows=rows)
    if ext == ".pdf":
        text = _read_pdf(path)
    elif ext == ".docx":
        text = _read_docx(path)
    elif ext == ".json":
        text = json.dumps(json.loads(path.read_text(encoding="utf-8", errors="ignore")), indent=1)
    elif ext in {".html", ".htm"}:
        html = path.read_text(encoding="utf-8", errors="ignore")
        html = re.sub(r"(?is)<(script|style).*?</\1>", "", html)
        html = re.sub(r"(?i)<(br|/p|/h\d|/li|/tr)>", "\n", html)
        text = re.sub(r"<[^>]+>", " ", html)
    else:
        text = path.read_text(encoding="utf-8", errors="ignore")
    text = _clean(text)
    headings = [ln.strip("# ").strip() for ln in text.splitlines() if _looks_like_heading(ln)]
    return Document(path.name, str(path), "text", text, headings=headings[:60])


def load_folder(folder: str | Path) -> list[Document]:
    folder = Path(folder)
    docs = []
    for p in sorted(folder.rglob("*")):
        if p.is_file() and not p.name.startswith((".", "~")) and p.name.lower() != "desktop.ini":
            d = load_document(p)
            if d and d.text.strip():
                docs.append(d)
    if not docs:
        raise FileNotFoundError(f"no supported documents found in {folder}")
    return docs


def corpus_hash(docs: list[Document]) -> str:
    h = hashlib.sha256()
    for d in sorted(docs, key=lambda d: d.doc_id):
        h.update(d.doc_id.encode())
        h.update(d.sha.encode())
    return h.hexdigest()[:16]


def profile(docs: list[Document]) -> list[dict]:
    """A compact, deterministic inventory of the folder (fed to the intake model)."""
    out = []
    for d in docs:
        if d.kind == "table":
            out.append(
                {
                    "doc_id": d.doc_id,
                    "kind": "table",
                    "columns": d.columns,
                    "n_rows": len(d.rows),
                    "sample_rows": d.rows[:3],
                }
            )
        else:
            out.append(
                {
                    "doc_id": d.doc_id,
                    "kind": "text",
                    "n_words": len(d.text.split()),
                    "headings": d.headings[:25],
                    "opening": d.text[:500],
                }
            )
    return out


# ---------------------------------------------------------------------------- chunking
def _split_paragraphs(doc: Document) -> list[tuple[str, str]]:
    """Return (heading, paragraph) pairs, tracking the most recent heading."""
    out: list[tuple[str, str]] = []
    heading = ""
    buf: list[str] = []

    def flush():
        if buf:
            para = " ".join(x.strip() for x in buf).strip()
            if para:
                out.append((heading, para))
            buf.clear()

    for line in doc.text.splitlines():
        if not line.strip():
            flush()
            continue
        if _looks_like_heading(line):
            flush()
            heading = line.strip("# ").strip()
            continue
        # bullet / numbered list items begin new paragraphs-lets small chunks stay coherent
        if re.match(r"^\s*(?:[-*•]|\(?[a-z0-9]{1,2}[.)]|\d+(?:\.\d+)+\.?)\s+", line) and buf:
            flush()
        buf.append(line)
    flush()
    return out


def _split_long(text: str, max_words: int) -> list[str]:
    words = text.split()
    if len(words) <= max_words:
        return [text]
    sents = re.split(r"(?<=[.!?;])\s+", text)
    out, cur = [], []
    for s in sents:
        if cur and len(" ".join(cur + [s]).split()) > max_words:
            out.append(" ".join(cur))
            cur = []
        cur.append(s)
    if cur:
        out.append(" ".join(cur))
    final = []
    for piece in out:  # hard split anything still too long
        w = piece.split()
        for i in range(0, len(w), max_words):
            final.append(" ".join(w[i : i + max_words]))
    return final


def chunk_documents(docs: list[Document], chunk_size: int = 180, overlap: int = 30, rows_per_chunk: int = 1) -> list[Chunk]:
    """Heading-aware chunking. chunk_size / overlap are in words. Table rows become
    self-describing chunks ("col: value | col: value") so lexical retrieval works on them."""
    chunks: list[Chunk] = []
    for d in docs:
        if d.kind == "table":
            for i in range(0, len(d.rows), rows_per_chunk):
                rows = d.rows[i : i + rows_per_chunk]
                body = "\n".join(" | ".join(f"{k}: {v}" for k, v in r.items()) for r in rows)
                cid = f"{d.doc_id}#row{i + 1}"
                chunks.append(Chunk(cid, d.doc_id, f"[{d.doc_id} | row {i + 1}]\n{body}", "", len(chunks)))
            continue
        paras = _split_paragraphs(d)
        cur: list[str] = []
        cur_heading = ""
        n = 0

        def emit(words: list[str], heading: str):
            nonlocal n
            if not words:
                return
            n += 1
            header = f"[{d.doc_id}" + (f" > {heading}" if heading else "") + "]"
            chunks.append(Chunk(f"{d.doc_id}#c{n}", d.doc_id, header + "\n" + " ".join(words), heading, len(chunks)))

        for heading, para in paras:
            for piece in _split_long(para, chunk_size):
                pw = piece.split()
                if heading != cur_heading and cur:
                    emit(cur, cur_heading)
                    cur = []
                cur_heading = heading
                if cur and len(cur) + len(pw) > chunk_size:
                    emit(cur, cur_heading)
                    cur = cur[-overlap:] if overlap else []
                cur.extend(pw)
        emit(cur, cur_heading)
    return chunks


def body(chunk_text: str) -> str:
    """Chunk text without the contextual header line."""
    return chunk_text.split("\n", 1)[1] if chunk_text.startswith("[") and "\n" in chunk_text else chunk_text
