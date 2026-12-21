from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def run(engine, path: Path) -> dict[str, Any]:
    """Retrieval accuracy: is the gold page among the top results? Also checks that
    out-of-scope questions are refused rather than answered."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    results = []
    for row in rows:
        found = engine.search(row["question"], 5)
        pages = [(p["source"], p["page"]) for p in found["passages"]]
        if row.get("page") is None:
            results.append({**row, "ok": not found["confident"], "rank": None})
            continue
        gold_pages = row["page"] if isinstance(row["page"], list) else [row["page"]]
        ranks = [i + 1 for i, (src, pg) in enumerate(pages) if src == row["source"] and pg in gold_pages]
        rank = ranks[0] if ranks else None
        results.append({**row, "rank": rank, "ok": rank is not None and found["confident"]})

    answerable = [r for r in results if r.get("page") is not None]
    unanswerable = [r for r in results if r.get("page") is None]

    def by(kind: str) -> dict[str, float]:
        group = [r for r in answerable if r.get("kind") == kind]
        return (
            {"n": len(group), "hit@5": round(sum(r["rank"] is not None for r in group) / len(group), 3)}
            if group
            else {}
        )

    summary = {
        "questions": len(answerable),
        "hit@1": round(sum(r["rank"] == 1 for r in answerable) / max(len(answerable), 1), 3),
        "hit@5": round(sum(r["rank"] is not None for r in answerable) / max(len(answerable), 1), 3),
        "mrr": round(sum(1 / r["rank"] for r in answerable if r["rank"]) / max(len(answerable), 1), 3),
        "answered_with_right_page": round(sum(r["ok"] for r in answerable) / max(len(answerable), 1), 3),
        "refused_out_of_scope": f"{sum(r['ok'] for r in unanswerable)}/{len(unanswerable)}",
        "by_kind": {k: by(k) for k in sorted({r.get("kind", "") for r in answerable})},
        "dense": engine.retriever.embedder is not None,
    }
    return {"summary": summary, "results": results}
