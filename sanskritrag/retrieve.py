from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from sanskritrag.index import Embedder, Index
from sanskritrag.text import char_ngrams, detect_scheme, to_devanagari, word_coverage, words

RRF_K = 60
POOL = 30
WEIGHTS = {"grams": 1.0, "words": 0.6, "dense": 0.2}


@dataclass
class Hit:
    index: int
    score: float
    coverage: float
    dense_sim: float | None
    ranks: dict[str, int] = field(default_factory=dict)


@dataclass
class SearchResult:
    query: str
    scheme: str
    devanagari: str | None
    hits: list[Hit]
    confident: bool


def _ranked(scores: np.ndarray) -> dict[int, int]:
    order = [int(i) for i in np.argsort(-scores)[:POOL] if scores[i] > 0]
    return {doc: rank for rank, doc in enumerate(order, start=1)}


class Retriever:
    """Hybrid search: word BM25, script-independent character n-gram BM25 and
    multilingual dense vectors, fused with reciprocal rank fusion."""

    def __init__(self, index: Index, embedder: Embedder | None = None) -> None:
        self.index = index
        self.embedder = embedder if index.embeddings is not None else None

    def search(self, query: str, k: int = 5) -> SearchResult:
        query = query.strip()
        scheme = detect_scheme(query)
        deva = to_devanagari(query)
        if not self.index.chunks or not query:
            return SearchResult(query, scheme, deva, [], False)

        lexical_text = f"{query} {deva}" if deva else query
        q_grams = char_ngrams(lexical_text)
        q_words = words(lexical_text)
        signals: dict[str, dict[int, int]] = {}
        if q_grams:
            signals["grams"] = _ranked(np.asarray(self.index.bm25_grams.get_scores(q_grams)))
        if q_words:
            signals["words"] = _ranked(np.asarray(self.index.bm25_words.get_scores(q_words)))

        sims = None
        if self.embedder is not None:
            texts = [query] + ([deva] if deva else [])
            qv = self.embedder.embed(texts).mean(axis=0)
            qv /= max(float(np.linalg.norm(qv)), 1e-9)
            sims = self.index.embeddings @ qv
            signals["dense"] = _ranked(sims)

        fused: dict[int, float] = {}
        for name, ranks in signals.items():
            for doc, rank in ranks.items():
                fused[doc] = fused.get(doc, 0.0) + WEIGHTS[name] / (RRF_K + rank)

        # Coverage: share of the query's content words (weighted by rarity) that
        # appear in the passage, allowing for inflection and sandhi.
        idf = self.index.bm25_grams.idf

        def rarity(word: str) -> float:
            padded = f"_{word}_"
            grams = [padded[i : i + 3] for i in range(len(padded) - 2)]
            return sum(max(idf.get(g, 0.0), 0.1) for g in grams) / len(grams)

        hits = []
        for doc, score in sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:k]:
            coverage = word_coverage(lexical_text, self.index.chunks[doc].text, rarity)
            hits.append(
                Hit(
                    index=doc,
                    score=round(score, 5),
                    coverage=round(coverage, 3),
                    dense_sim=round(float(sims[doc]), 3) if sims is not None else None,
                    ranks={name: ranks[doc] for name, ranks in signals.items() if doc in ranks},
                )
            )

        confident = any(h.coverage >= 0.5 or (h.coverage >= 0.35 and (h.dense_sim or 0.0) >= 0.75) for h in hits[:3])
        return SearchResult(query, scheme, deva, hits, confident)
