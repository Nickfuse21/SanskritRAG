from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from sanskritrag import __version__
from sanskritrag.config import Settings
from sanskritrag.ingest import (
    Chunk,
    Page,
    UnreadableDocument,
    discover,
    file_hash,
    read_pages,
    readable_chunks,
    render_thumbnail,
    thumbnail_name,
)
from sanskritrag.text import char_ngrams, words

log = logging.getLogger("sanskritrag.index")


class BM25:
    """Okapi BM25 with the Lucene IDF, which stays positive even when a term is in
    most documents. (Classic BM25 goes negative there, which breaks small corpora.)"""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.tf = []
        df: dict[str, int] = {}
        for doc in docs:
            counts: dict[str, int] = {}
            for t in doc:
                counts[t] = counts.get(t, 0) + 1
            self.tf.append(counts)
            for t in counts:
                df[t] = df.get(t, 0) + 1
        self.len = np.array([len(d) for d in docs], dtype=np.float32)
        self.avg = float(self.len.mean()) if len(docs) else 0.0
        n = len(docs)
        self.idf = {t: float(np.log(1 + (n - c + 0.5) / (c + 0.5))) for t, c in df.items()}

    def get_scores(self, query: list[str]) -> np.ndarray:
        scores = np.zeros(len(self.tf), dtype=np.float32)
        norm = self.k1 * (1 - self.b + self.b * self.len / max(self.avg, 1e-9))
        for t in set(query):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, counts in enumerate(self.tf):
                f = counts.get(t)
                if f:
                    scores[i] += idf * f * (self.k1 + 1) / (f + norm[i])
        return scores


class Embedder:
    """Multilingual sentence embeddings through ONNX Runtime (fastembed): no torch, CPU only."""

    def __init__(self, model: str) -> None:
        from fastembed import TextEmbedding

        self.model_name = model
        self._model = TextEmbedding(model_name=model)

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        vecs = np.array(list(self._model.embed(texts, batch_size=32)), dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs / np.maximum(norms, 1e-9)


def load_embedder(model: str) -> Embedder | None:
    if not model or model.lower() == "none":
        return None
    try:
        return Embedder(model)
    except Exception as exc:  # missing package, no network for the first download...
        log.warning("Dense retrieval disabled (%s). Lexical search still works.", exc)
        return None


class Index:
    def __init__(self, chunks: list[Chunk], embeddings: np.ndarray | None, manifest: dict) -> None:
        self.chunks = chunks
        self.embeddings = embeddings if embeddings is not None and len(embeddings) == len(chunks) else None
        self.manifest = manifest
        self.by_id = {c.id: i for i, c in enumerate(chunks)}
        self.bm25_words = BM25([words(c.text) or ["_"] for c in chunks]) if chunks else None
        self.bm25_grams = BM25([char_ngrams(c.text) or ["_"] for c in chunks]) if chunks else None

    # -- persistence -------------------------------------------------------------

    @staticmethod
    def paths(index_dir: Path) -> dict[str, Path]:
        return {
            "chunks": index_dir / "chunks.jsonl",
            "embeddings": index_dir / "embeddings.npy",
            "manifest": index_dir / "manifest.json",
            "pages": index_dir / "pages",
        }

    @classmethod
    def load(cls, index_dir: Path) -> Index:
        p = cls.paths(index_dir)
        if not p["chunks"].exists():
            return cls([], None, {"docs": {}})
        chunks = [Chunk(**json.loads(line)) for line in p["chunks"].read_text(encoding="utf-8").splitlines() if line]
        manifest = json.loads(p["manifest"].read_text(encoding="utf-8")) if p["manifest"].exists() else {"docs": {}}
        emb = np.load(p["embeddings"]) if p["embeddings"].exists() else None
        return cls(chunks, emb, manifest)

    def save(self, index_dir: Path) -> None:
        p = self.paths(index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)
        p["chunks"].write_text(
            "".join(json.dumps(c.to_dict(), ensure_ascii=False) + "\n" for c in self.chunks), encoding="utf-8"
        )
        p["manifest"].write_text(json.dumps(self.manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if self.embeddings is not None:
            np.save(p["embeddings"], self.embeddings)
        elif p["embeddings"].exists():
            p["embeddings"].unlink()

    # -- building ----------------------------------------------------------------

    @classmethod
    def build(
        cls,
        settings: Settings,
        embedder: Embedder | None = None,
        force: bool = False,
        already_read: dict[str, list[Page]] | None = None,
    ) -> Index:
        """Index every supported file in the data folder. Unchanged files are reused.

        A file that cannot be read is listed under "skipped" in the manifest and the
        rest are indexed as usual. ``already_read`` holds pages by file name for files
        the caller has just read, so that OCR does not run twice."""
        old = cls.load(settings.index_dir)
        old_docs = old.manifest.get("docs", {})
        same_model = old.manifest.get("embed_model") == (embedder.model_name if embedder else None)
        chunks: list[Chunk] = []
        vectors: list[np.ndarray] = []
        docs: dict[str, dict] = {}
        skipped: dict[str, str] = {}
        pages_dir = cls.paths(settings.index_dir)["pages"]

        for path in discover(settings.data_dir):
            digest = file_hash(path)
            reuse = not force and old_docs.get(path.name, {}).get("sha256") == digest
            if reuse:
                doc_chunks = [c for c in old.chunks if c.source == path.name]
                docs[path.name] = old_docs[path.name]
                log.info("%s unchanged, %d chunks reused", path.name, len(doc_chunks))
            else:
                try:
                    pages = (already_read or {}).get(path.name)
                    if pages is None:
                        pages = read_pages(path, settings.ocr, settings.ocr_langs)
                    doc_chunks = readable_chunks(pages)
                except UnreadableDocument as exc:
                    skipped[path.name] = str(exc)
                    log.warning("%s skipped: %s", path.name, exc)
                    continue
                docs[path.name] = {
                    "sha256": digest,
                    "pages": len(pages),
                    "ocr_pages": sum(1 for p in pages if p.method == "ocr"),
                    "chunks": len(doc_chunks),
                    "indexed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                }
                if path.suffix.lower() == ".pdf":
                    for page in {c.page for c in doc_chunks}:
                        render_thumbnail(path, page, pages_dir / thumbnail_name(path.name, page))
                log.info(
                    "%s: %d pages (%d by OCR), %d chunks",
                    path.name,
                    len(pages),
                    docs[path.name]["ocr_pages"],
                    len(doc_chunks),
                )
            chunks.extend(doc_chunks)
            if embedder:
                cached = reuse and same_model and old.embeddings is not None
                if cached:
                    vectors.append(old.embeddings[[old.by_id[c.id] for c in doc_chunks]])
                else:
                    vectors.append(embedder.embed([c.text for c in doc_chunks]))

        embeddings = np.vstack(vectors).astype(np.float32) if embedder and vectors and chunks else None
        manifest = {
            "version": __version__,
            "embed_model": embedder.model_name if embedder else None,
            "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "docs": docs,
            "skipped": skipped,
        }
        index = cls(chunks, embeddings, manifest)
        index.save(settings.index_dir)
        in_use = {(c.source, c.page) for c in chunks}
        for source, page in {(c.source, c.page) for c in old.chunks} - in_use:
            (pages_dir / thumbnail_name(source, page)).unlink(missing_ok=True)
        return index
