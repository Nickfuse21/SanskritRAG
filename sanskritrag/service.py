from __future__ import annotations

import logging
import tempfile
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

from sanskritrag.config import Settings
from sanskritrag.generate import Writer
from sanskritrag.index import Index, load_embedder
from sanskritrag.ingest import Page, discover, read_pages, readable_chunks, thumbnail_name
from sanskritrag.retrieve import Retriever
from sanskritrag.text import to_iast

log = logging.getLogger("sanskritrag")


class Engine:
    def __init__(self, settings: Settings | None = None, writer: Writer | None = None) -> None:
        self._lock = threading.RLock()  # one change to the library at a time
        self.settings = settings or Settings.from_env()
        self.embedder = load_embedder(self.settings.embed_model)
        self.index = Index.load(self.settings.index_dir)
        if self.index.chunks and self.embedder and self.index.manifest.get("embed_model") != self.embedder.model_name:
            log.info("Index has no vectors for %s yet; building them once.", self.embedder.model_name)
            self.rebuild()
        self.retriever = Retriever(self.index, self.embedder)
        self.writer = writer or Writer(self.settings)

    def rebuild(self, force: bool = False, already_read: dict[str, list[Page]] | None = None) -> dict[str, Any]:
        with self._lock:
            index = Index.build(self.settings, self.embedder, force=force, already_read=already_read)
            self.index = index
            self.retriever = Retriever(index, self.embedder)
            return self.stats()

    def add_document(self, name: str, data: bytes) -> dict[str, Any]:
        """Add or replace a file. It is read before it enters the library, so a file
        that raises UnreadableDocument changes nothing."""
        with tempfile.TemporaryDirectory() as tmp:
            draft = Path(tmp) / name
            draft.write_bytes(data)
            pages = read_pages(draft, self.settings.ocr, self.settings.ocr_langs)
        readable_chunks(pages)
        with self._lock:
            self.settings.data_dir.mkdir(parents=True, exist_ok=True)
            (self.settings.data_dir / name).write_bytes(data)
            return self.rebuild(already_read={name: pages})

    def remove_document(self, name: str) -> dict[str, Any]:
        """Delete a file from the library and everything indexed from it."""
        with self._lock:
            # Matching against the listing keeps any path outside the folder out of reach.
            path = next((p for p in discover(self.settings.data_dir) if p.name == name), None)
            if path is None:
                raise KeyError(name)
            path.unlink()
            return self.rebuild()

    def stats(self) -> dict[str, Any]:
        m = self.index.manifest
        return {
            "chunks": len(self.index.chunks),
            "documents": [{"name": k, **v} for k, v in m.get("docs", {}).items()],
            "skipped": [{"name": k, "reason": v} for k, v in m.get("skipped", {}).items()],
            "dense": self.retriever.embedder is not None,
            "embed_model": m.get("embed_model"),
            "built_at": m.get("built_at"),
            "writer": self.writer.name,
        }

    def _passage(self, n: int, hit, index: Index) -> dict[str, Any]:
        c = index.chunks[hit.index]
        thumb = Path(self.settings.index_dir) / "pages" / thumbnail_name(c.source, c.page)
        return {
            "n": n,
            "id": c.id,
            "source": c.source,
            "page": c.page,
            "method": c.method,
            "text": c.text,
            "iast": to_iast(c.text),
            "score": hit.score,
            "coverage": hit.coverage,
            "dense_sim": hit.dense_sim,
            "ranks": hit.ranks,
            "thumbnail": f"/pages/{quote(thumb.name)}" if thumb.exists() else None,
        }

    def search(self, query: str, k: int | None = None) -> dict[str, Any]:
        t0 = time.perf_counter()
        retriever = self.retriever  # the library can change while this search runs
        res = retriever.search(query, k or self.settings.top_k)
        return {
            "query": query,
            "scheme": res.scheme,
            "devanagari_query": res.devanagari,
            "confident": res.confident,
            "passages": [self._passage(i, h, retriever.index) for i, h in enumerate(res.hits, start=1)],
            "ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    def ask(self, question: str, k: int | None = None) -> dict[str, Any]:
        t0 = time.perf_counter()
        found = self.search(question, k)
        passages = found["passages"] if found["confident"] else []
        try:
            draft = self.writer.write(question, [p["text"] for p in passages])
        except Exception as exc:
            log.warning("Answer model failed (%s); falling back to quoting passages.", exc)
            from sanskritrag.generate import extractive

            draft = extractive(question, [p["text"] for p in passages])
            draft.mode = "extractive_fallback" if draft.mode == "extractive" else draft.mode
        return {
            **found,
            "answer": draft.text,
            "cited": draft.cited,
            "mode": draft.mode,
            "writer": self.writer.name,
            "dropped_sentences": draft.dropped,
            "ms": round((time.perf_counter() - t0) * 1000, 1),
        }
