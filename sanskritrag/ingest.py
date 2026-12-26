"""Turn PDFs and text files into page-anchored chunks.

Many Devanagari PDFs use fonts without a correct Unicode map, so their text layer
comes out with conjuncts missing and vowel signs in the wrong place. Each page is
checked; broken or empty pages are read with Tesseract OCR instead.
"""

from __future__ import annotations

import codecs
import hashlib
import logging
import re
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

from pypdf import PdfReader

from sanskritrag.text import devanagari_share, is_garbled, normalize, sentences

log = logging.getLogger("sanskritrag.ingest")
SUPPORTED = {".pdf", ".txt", ".md"}


class UnreadableDocument(ValueError):
    """The file itself cannot be used. The message is written for the person who added it."""


@dataclass
class Page:
    source: str
    page: int  # 1-based
    text: str
    method: str  # "text", "ocr" or "plain"


@dataclass
class Chunk:
    id: str
    source: str
    page: int
    text: str
    method: str

    def to_dict(self) -> dict:
        return asdict(self)


def ocr_available() -> bool:
    return bool(shutil.which("tesseract") and shutil.which("pdftoppm"))


def ocr_page(pdf: Path, page: int, langs: str, dpi: int = 300) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        prefix = Path(tmp) / "p"
        subprocess.run(
            [
                "pdftoppm",
                "-r",
                str(dpi),
                "-f",
                str(page),
                "-l",
                str(page),
                "-png",
                "-singlefile",
                str(pdf),
                str(prefix),
            ],
            check=True,
            capture_output=True,
        )
        out = subprocess.run(
            ["tesseract", f"{prefix}.png", "-", "-l", langs, "--psm", "3"],
            check=True,
            capture_output=True,
            text=True,
        )
        return out.stdout


LATIN_TOKEN = re.compile(r"^[\"'“”(]*[A-Za-z]{1,6}[:;,.!?)\"'“”]*$")


def clean_ocr(text: str) -> str:
    """Remove short Latin "words" that OCR invents inside Devanagari lines.

    With English enabled (needed for bilingual books) Tesseract sometimes reads a
    Devanagari word as YA or Sea:. In a line that is almost all Devanagari, such
    tokens are noise; lines with real English keep everything.
    """
    out = []
    for line in text.splitlines():
        if devanagari_share(line) > 0.8:
            line = " ".join(t for t in line.split() if not LATIN_TOKEN.match(t))
        out.append(line)
    return "\n".join(out)


def thumbnail_name(source: str, page: int) -> str:
    return f"{Path(source).stem}-{page}.jpg"


def render_thumbnail(pdf: Path, page: int, dest: Path, width: int = 900) -> bool:
    if not shutil.which("pdftoppm"):
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    stem = dest.with_suffix("")
    try:
        subprocess.run(
            [
                "pdftoppm",
                "-f",
                str(page),
                "-l",
                str(page),
                "-scale-to-x",
                str(width),
                "-scale-to-y",
                "-1",
                "-jpeg",
                "-jpegopt",
                "quality=70",
                "-singlefile",
                str(pdf),
                str(stem),
            ],
            check=True,
            capture_output=True,
        )
    except subprocess.CalledProcessError:
        return False
    return dest.exists()


def _read_text(path: Path) -> str:
    data = path.read_bytes()
    # Windows editors save "Unicode" text as UTF-16 with a byte order mark.
    encoding = "utf-16" if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)) else "utf-8-sig"
    try:
        return data.decode(encoding)
    except UnicodeDecodeError as exc:
        raise UnreadableDocument("The text is not Unicode. Save the file as UTF-8 and add it again.") from exc


def _text_layers(path: Path) -> list[str]:
    """The text layer of every page. pypdf raises many exception types
    on damaged files, so anything it throws means that the file cannot be read."""
    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted and not reader.decrypt(""):
            raise UnreadableDocument("The PDF is locked with a password.")
        return [page.extract_text() or "" for page in reader.pages]
    except UnreadableDocument:
        raise
    except Exception as exc:
        raise UnreadableDocument("The PDF is damaged or incomplete.") from exc


def read_pages(path: Path, ocr: str = "auto", langs: str = "san+hin+eng") -> list[Page]:
    if path.suffix.lower() in {".txt", ".md"}:
        return [Page(path.name, 1, normalize(_read_text(path)), "plain")]

    layers = _text_layers(path)
    can_ocr = ocr != "never" and ocr_available()
    if ocr == "always" and not can_ocr:
        raise RuntimeError("SRAG_OCR=always but tesseract/pdftoppm are not installed.")
    pages: list[Page] = []
    for number, raw in enumerate(layers, start=1):
        method = "text"
        needs_ocr = ocr == "always" or (
            ocr == "auto" and (len(raw.strip()) < 20 or (devanagari_share(raw) > 0.2 and is_garbled(raw)))
        )
        if needs_ocr and can_ocr:
            raw, method = clean_ocr(ocr_page(path, number, langs)), "ocr"
        elif needs_ocr:
            log.warning("%s p.%d: text layer looks broken and OCR is not installed", path.name, number)
        text = normalize(raw)
        if text:
            pages.append(Page(path.name, number, text, method))
    return pages


def _make_chunk(page: Page, idx: int, parts: list[str]) -> Chunk | None:
    body = " ".join(parts).strip()
    if not body:
        return None
    digest = hashlib.sha1(f"{page.source}:{page.page}:{idx}:{body}".encode()).hexdigest()[:12]
    return Chunk(digest, page.source, page.page, body, page.method)


def chunk_pages(pages: list[Page], max_chars: int = 700, overlap: int = 1) -> list[Chunk]:
    """Pack whole sentences (ending in । ॥ ? ! .) into chunks that never cross a page,
    so every citation points at exactly one page."""
    chunks: list[Chunk] = []
    for page in pages:
        buf: list[str] = []
        idx = 0
        for sent in sentences(page.text):
            if buf and sum(len(s) + 1 for s in buf) + len(sent) > max_chars:
                chunk = _make_chunk(page, idx, buf)
                if chunk:
                    chunks.append(chunk)
                    idx += 1
                buf = buf[-overlap:] if overlap else []
                if sum(len(s) for s in buf) + len(sent) > max_chars:
                    buf = []
            buf.append(sent)
        chunk = _make_chunk(page, idx, buf)
        if chunk:
            chunks.append(chunk)
    return chunks


def readable_chunks(pages: list[Page]) -> list[Chunk]:
    chunks = chunk_pages(pages)
    if not chunks:
        raise UnreadableDocument("No readable text was found in the file.")
    return chunks


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def discover(data_dir: Path) -> list[Path]:
    return sorted(p for p in data_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED)
