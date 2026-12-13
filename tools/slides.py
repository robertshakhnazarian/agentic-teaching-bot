"""Tool 1: slide parsing + retrieval.

* PDF  -> pypdf, one "slide" per page.
* PPTX -> python-pptx, one slide per slide, including speaker notes (bonus).
* Each slide is split into chunks (~120 words, small overlap) that keep the
  slide number, so every retrieved passage can be cited as [S<n>].
* Retrieval is BM25 implemented here (no extra dependency, deterministic,
  works well for short technical slide text; an embedding retriever could be
  dropped in behind the same `search()` method).
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

MAX_FILE_MB = 25
SUPPORTED = {".pdf", ".pptx"}


class SlideParseError(ValueError):
    """Raised for unsupported, corrupted, empty or image-only files."""


@dataclass
class Slide:
    number: int
    text: str
    title: str = ""


@dataclass
class Chunk:
    slide: int
    text: str
    idx: int  # chunk index inside the slide


# ---------------------------------------------------------------- parsing
def _clean(text: str) -> str:
    text = text.replace(" ", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()


def parse_pdf(path: Path) -> list[Slide]:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception as e:
                raise SlideParseError("PDF is password-protected.") from e
        slides = []
        for i, page in enumerate(reader.pages, start=1):
            txt = _clean(page.extract_text() or "")
            first = next((ln for ln in txt.splitlines() if ln.strip()), "")
            slides.append(Slide(number=i, text=txt, title=first[:80]))
        return slides
    except SlideParseError:
        raise
    except (PdfReadError, Exception) as e:  # pypdf raises many types on garbage
        raise SlideParseError(f"Could not read PDF: {e.__class__.__name__}") from e


def parse_pptx(path: Path) -> list[Slide]:
    try:
        from pptx import Presentation

        prs = Presentation(str(path))
    except Exception as e:
        raise SlideParseError(f"Could not read PPTX: {e.__class__.__name__}") from e
    slides = []
    for i, s in enumerate(prs.slides, start=1):
        parts, title = [], ""
        for shape in s.shapes:
            if shape.has_text_frame and shape.text_frame.text.strip():
                parts.append(shape.text_frame.text)
                if not title and getattr(shape, "is_placeholder", False) and \
                        "TITLE" in str(getattr(shape.placeholder_format, "type", "")):
                    title = shape.text_frame.text.strip()
            if getattr(shape, "has_table", False) and shape.has_table:
                for row in shape.table.rows:
                    parts.append(" | ".join(c.text for c in row.cells))
        if s.has_notes_slide and s.notes_slide.notes_text_frame is not None:
            notes = s.notes_slide.notes_text_frame.text.strip()
            if notes:
                parts.append(f"[Speaker notes] {notes}")
        txt = _clean("\n".join(parts))
        slides.append(Slide(number=i, text=txt, title=(title or txt.split("\n")[0])[:80]))
    return slides


def parse_slides(path: str | Path) -> list[Slide]:
    path = Path(path)
    if not path.exists():
        raise SlideParseError("File not found.")
    ext = path.suffix.lower()
    if ext not in SUPPORTED:
        raise SlideParseError(f"Unsupported file type '{ext or 'none'}'. Please send a PDF or PPTX.")
    if path.stat().st_size > MAX_FILE_MB * 1024 * 1024:
        raise SlideParseError(f"File is larger than {MAX_FILE_MB} MB.")
    if path.stat().st_size == 0:
        raise SlideParseError("File is empty.")
    slides = parse_pdf(path) if ext == ".pdf" else parse_pptx(path)
    if not slides:
        raise SlideParseError("The file has no pages/slides.")
    total_words = sum(len(s.text.split()) for s in slides)
    if total_words < 20:
        raise SlideParseError(
            "Almost no text could be extracted (scanned/image-only slides?). "
            "Please export the slides with selectable text.")
    return slides


# --------------------------------------------------------------- chunking
def chunk_slides(slides: list[Slide], max_words: int = 120, overlap: int = 20) -> list[Chunk]:
    chunks: list[Chunk] = []
    for s in slides:
        words = s.text.split()
        if not words:
            continue
        step = max(1, max_words - overlap)
        for j, start in enumerate(range(0, len(words), step)):
            piece = words[start:start + max_words]
            chunks.append(Chunk(slide=s.number, text=" ".join(piece), idx=j))
            if start + max_words >= len(words):
                break
    return chunks


# -------------------------------------------------------------- retrieval
_TOKEN = re.compile(r"[\w԰-֏]+", re.UNICODE)  # includes Armenian letters
_STOP = set("""a an the and or of to in on for with is are was were be been by as at it this that these those
from into than then so such can could will would should may might do does did not no yes we you they he she i
our your their its which who whom what when where why how all any each more most other some""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in (w.lower() for w in _TOKEN.findall(text)) if t not in _STOP and len(t) > 1]


@dataclass
class SlideIndex:
    slides: list[Slide]
    chunks: list[Chunk] = field(default_factory=list)
    k1: float = 1.5
    b: float = 0.75

    def __post_init__(self):
        if not self.chunks:
            self.chunks = chunk_slides(self.slides)
        self._docs = [tokenize(c.text) for c in self.chunks]
        self._tf = [Counter(d) for d in self._docs]
        n = len(self._docs) or 1
        self._avgdl = sum(len(d) for d in self._docs) / n
        df = Counter(t for d in self._docs for t in set(d))
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        q = tokenize(query)
        scores = []
        for i, tf in enumerate(self._tf):
            dl = len(self._docs[i]) or 1
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]
                    s += self._idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self._avgdl))
            if s > 0:
                scores.append((self.chunks[i], s))
        scores.sort(key=lambda x: -x[1])
        return scores[:k]

    def context_for(self, query: str, k: int = 6, max_chars: int = 3500) -> str:
        """Formatted, citable context: '[S3] text...' lines, slide order preserved."""
        hits = self.search(query, k=k)
        hits.sort(key=lambda h: (h[0].slide, h[0].idx))
        out, used = [], 0
        for c, _ in hits:
            line = f"[S{c.slide}] {c.text}"
            if used + len(line) > max_chars:
                break
            out.append(line)
            used += len(line)
        return "\n".join(out)

    @property
    def slide_numbers(self) -> set[int]:
        return {s.number for s in self.slides}


def slides_as_text(slides: list[Slide], max_chars: int = 12000) -> list[str]:
    """Group slides into batches that fit the context window, keeping [S#] tags."""
    batches, cur, size = [], [], 0
    for s in slides:
        if not s.text:
            continue
        line = f"[S{s.number}] {s.text}"
        if len(line) > max_chars:
            line = line[:max_chars]
        if size + len(line) > max_chars and cur:
            batches.append("\n".join(cur))
            cur, size = [], 0
        cur.append(line)
        size += len(line)
    if cur:
        batches.append("\n".join(cur))
    return batches
