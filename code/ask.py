import os
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import chromadb
from dotenv import load_dotenv
from google import genai
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

load_dotenv()

CHROMA_PATH = "chroma_db"
COLLECTION_NAME = "sanskrit"
EMBED_MODEL = "sentence-transformers/distiluse-base-multilingual-cased-v2"
GEN_MODEL = "gemini-2.5-flash"


@dataclass
class Candidate:
    doc_id: str
    text: str
    metadata: Dict
    dense_rank: int
    dense_score: float
    bm25_rank: int
    bm25_score: float
    fused_score: float
    rerank_score: float


def _tokenize(text: str) -> List[str]:
    return [t for t in re.findall(r"\w+", text.lower()) if t]


def _rrf(rank: int, k: int = 60) -> float:
    return 1.0 / (k + rank)


def _cosine(a, b) -> float:
    na = (a**2).sum() ** 0.5
    nb = (b**2).sum() ** 0.5
    if na == 0 or nb == 0:
        return 0.0
    return float((a @ b) / (na * nb))


def _load_collection():
    chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
    return chroma_client.get_or_create_collection(name=COLLECTION_NAME)


def _hybrid_retrieve(query: str, top_k: int = 8, candidate_pool: int = 40) -> List[Candidate]:
    collection = _load_collection()

    dense = collection.query(
        query_texts=[query],
        n_results=candidate_pool,
        include=["documents", "metadatas", "distances"],
    )
    dense_docs = dense["documents"][0] if dense.get("documents") else []
    dense_metas = dense["metadatas"][0] if dense.get("metadatas") else []
    dense_dist = dense["distances"][0] if dense.get("distances") else []

    all_docs = collection.get(include=["documents", "metadatas"])
    docs = all_docs.get("documents", [])
    metas = all_docs.get("metadatas", [])
    ids = all_docs.get("ids", [])

    if not docs:
        return []

    # BM25 over full corpus for lexical recall.
    tokenized_docs = [_tokenize(d) for d in docs]
    bm25 = BM25Okapi(tokenized_docs)
    bm25_scores = bm25.get_scores(_tokenize(query))
    bm25_ranked_idx = sorted(range(len(docs)), key=lambda i: bm25_scores[i], reverse=True)[:candidate_pool]

    dense_map = {}
    for i, doc in enumerate(dense_docs):
        doc_id = f"dense_{i}_{hash(doc)}"
        dense_map[doc_id] = {
            "text": doc,
            "metadata": dense_metas[i] if i < len(dense_metas) else {},
            "dense_rank": i + 1,
            "dense_score": float(1.0 / (1.0 + (dense_dist[i] if i < len(dense_dist) else 1.0))),
        }

    # Use text hash key to merge dense + bm25 candidates.
    merged = {}
    for rec in dense_map.values():
        key = rec["text"]
        merged[key] = {
            "text": rec["text"],
            "metadata": rec["metadata"],
            "dense_rank": rec["dense_rank"],
            "dense_score": rec["dense_score"],
            "bm25_rank": 9999,
            "bm25_score": 0.0,
        }

    for rank, idx in enumerate(bm25_ranked_idx, start=1):
        key = docs[idx]
        if key not in merged:
            merged[key] = {
                "text": docs[idx],
                "metadata": metas[idx] if idx < len(metas) else {},
                "dense_rank": 9999,
                "dense_score": 0.0,
                "bm25_rank": rank,
                "bm25_score": float(bm25_scores[idx]),
            }
        else:
            merged[key]["bm25_rank"] = rank
            merged[key]["bm25_score"] = float(bm25_scores[idx])

    candidates: List[Candidate] = []
    for i, v in enumerate(merged.values()):
        fused = _rrf(v["dense_rank"]) + _rrf(v["bm25_rank"])
        candidates.append(
            Candidate(
                doc_id=f"cand_{i}",
                text=v["text"],
                metadata=v["metadata"],
                dense_rank=v["dense_rank"],
                dense_score=v["dense_score"],
                bm25_rank=v["bm25_rank"],
                bm25_score=v["bm25_score"],
                fused_score=fused,
                rerank_score=0.0,
            )
        )

    # Keep best by fused score before reranking.
    candidates.sort(key=lambda c: c.fused_score, reverse=True)
    return candidates[: max(top_k * 3, top_k)]


def _rerank(query: str, candidates: List[Candidate], top_k: int = 8) -> List[Candidate]:
    if not candidates:
        return []

    model = SentenceTransformer(EMBED_MODEL, device="cpu")
    q_emb = model.encode([query], normalize_embeddings=False)[0]
    d_embs = model.encode([c.text for c in candidates], normalize_embeddings=False)

    for i, c in enumerate(candidates):
        # Blend fused retrieval score + semantic cosine rerank score.
        sem = _cosine(q_emb, d_embs[i])
        c.rerank_score = (0.65 * sem) + (0.35 * c.fused_score)

    candidates.sort(key=lambda c: c.rerank_score, reverse=True)
    return candidates[:top_k]


def _build_context(chunks: List[Candidate]) -> str:
    parts = []
    for i, c in enumerate(chunks, start=1):
        src = c.metadata.get("source", "unknown")
        page = c.metadata.get("page", "?")
        parts.append(
            f"[{i}] source={src} page={page}\n{c.text}"
        )
    return "\n\n".join(parts)


def _enough_confidence(chunks: List[Candidate]) -> bool:
    if not chunks:
        return False
    top = chunks[0].rerank_score
    second = chunks[1].rerank_score if len(chunks) > 1 else 0.0
    margin = top - second
    # Conservative gate for grounded QA.
    return top >= 0.20 and margin >= 0.015


def _generate_answer(query: str, chunks: List[Candidate]) -> str:
    if not _enough_confidence(chunks):
        return "I don't know."

    context = _build_context(chunks)
    prompt = f"""
You are a strict Sanskrit RAG answerer.
Rules:
1) Use ONLY provided context.
2) If answer is not clearly present, output exactly: I don't know.
3) Keep answer concise and include citations like [1], [2].
4) Never invent facts.

Context:
{context}

Question:
{query}
"""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("Missing GEMINI_API_KEY in environment.")

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=GEN_MODEL,
        contents=[prompt],
    )
    return (response.text or "").strip() or "I don't know."


def ask(query: str, top_k: int = 8) -> Tuple[str, List[Candidate]]:
    candidates = _hybrid_retrieve(query, top_k=top_k)
    reranked = _rerank(query, candidates, top_k=top_k)
    answer = _generate_answer(query, reranked)
    return answer, reranked


def _print_sources(chunks: List[Candidate]) -> None:
    print("\nTop Retrieved Chunks:")
    for i, c in enumerate(chunks, start=1):
        src = c.metadata.get("source", "unknown")
        page = c.metadata.get("page", "?")
        preview = " ".join(c.text.split())[:140]
        print(f"[{i}] {src} | page={page} | score={c.rerank_score:.4f} | {preview}...")


if __name__ == "__main__":
    user_query = input("Write your query in Sanskrit:\n\n").strip()
    answer, chunks = ask(user_query, top_k=8)
    print("\n\n---------------------\n")
    print(answer)
    _print_sources(chunks)
