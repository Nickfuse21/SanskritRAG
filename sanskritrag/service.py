from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any

from sanskritrag.config import Settings
from sanskritrag.generate import Writer
from sanskritrag.index import Index, load_embedder
from sanskritrag.retrieve import Retriever
from sanskritrag.text import to_iast

log = logging.getLogger("sanskritrag")


class Engine:
    def __init__(self, settings: Settings | None = None, writer: Writer | None = None) -> None:
        self.settings = settings or Settings.from_env()
        self.embedder = load_embedder(self.settings.embed_model)
        self.index = Index.load(self.settings.index_dir)
        if self.index.chunks and self.embedder and self.index.manifest.get("embed_model") != self.embedder.model_name:
            log.info("Index has no vectors for %s yet; building them once.", self.embedder.model_name)
            self.rebuild()
        self.retriever = Retriever(self.index, self.embedder)
        self.writer = writer or Writer(self.settings)
        self._lock = threading.Lock()

    def rebuild(self, force: bool = False) -> dict[str, Any]:
        index = Index.build(self.settings, self.embedder, force=force)
        self.index = index
        self.retriever = Retriever(index, self.embedder)
        return self.stats()

    def stats(self) -> dict[str, Any]:
        m = self.index.manifest
        return {
            "chunks": len(self.index.chunks),
            "documents": [{"name": k, **v} for k, v in m.get("docs", {}).items()],
            "dense": self.retriever.embedder is not None,
            "embed_model": m.get("embed_model"),
            "built_at": m.get("built_at"),
            "writer": self.writer.name,
        }

    def _passage(self, n: int, hit) -> dict[str, Any]:
        c = self.index.chunks[hit.index]
        thumb = Path(self.settings.index_dir) / "pages" / f"{Path(c.source).stem}-{c.page}.jpg"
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
            "thumbnail": f"/pages/{thumb.name}" if thumb.exists() else None,
        }

    def search(self, query: str, k: int | None = None) -> dict[str, Any]:
        t0 = time.perf_counter()
        res = self.retriever.search(query, k or self.settings.top_k)
        return {
            "query": query,
            "scheme": res.scheme,
            "devanagari_query": res.devanagari,
            "confident": res.confident,
            "passages": [self._passage(i, h) for i, h in enumerate(res.hits, start=1)],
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
