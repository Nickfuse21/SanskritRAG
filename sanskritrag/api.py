from __future__ import annotations

import hmac
import re
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from sanskritrag import __version__
from sanskritrag.config import ROOT
from sanskritrag.ingest import SUPPORTED, UnreadableDocument
from sanskritrag.service import Engine

MAX_UPLOAD = 25 * 1024 * 1024
WEB = ROOT / "web"


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    return Engine()


def require_key(x_api_key: str | None = Header(default=None)) -> None:
    expected = get_engine().settings.api_key
    if expected and not hmac.compare_digest(x_api_key or "", expected):
        raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key.")


def safe_name(filename: str) -> str:
    """A plain file name that keeps Devanagari, whose vowel signs Python does not count as letters."""
    path = Path(re.sub(r"[^\w\u0900-\u097F.\-]+", "_", Path(filename).name))
    return path.stem[:60] + path.suffix


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    k: int | None = Field(default=None, ge=1, le=20)


@asynccontextmanager
async def lifespan(app: FastAPI):
    folder = get_engine().settings.index_dir / "pages"
    folder.mkdir(parents=True, exist_ok=True)
    app.mount("/pages", StaticFiles(directory=folder), name="pages")
    if (WEB / "index.html").exists():
        app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
    yield


app = FastAPI(title="SanskritRAG", version=__version__, lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "version": __version__,
        **get_engine().stats(),
        "key_required": bool(get_engine().settings.api_key),
    }


@app.post("/api/ask")
async def ask(req: AskRequest) -> dict:
    return await run_in_threadpool(get_engine().ask, req.question, req.k)


@app.get("/api/search")
async def search(q: str = Query(min_length=1, max_length=1000), k: int = Query(default=5, ge=1, le=20)) -> dict:
    return await run_in_threadpool(get_engine().search, q, k)


@app.get("/api/samples")
def samples() -> list[dict]:
    return [
        {"q": "शंखनादः शर्करां कथम् आनीतवान्?", "note": "Sanskrit"},
        {"q": "Why did the old woman go to the forest?", "note": "English"},
        {"q": "kAlidAsa pAlakhI", "note": "Harvard-Kyoto"},
        {"q": "bādhati bādhate", "note": "IAST"},
        {"q": "घण्टाकर्ण राक्षस कौन था?", "note": "Hindi"},
    ]


@app.post("/api/documents", dependencies=[Depends(require_key)])
async def upload(file: UploadFile = File(...)) -> dict:
    name = safe_name(file.filename or "upload")
    if Path(name).suffix.lower() not in SUPPORTED:
        raise HTTPException(status_code=415, detail="Upload a PDF, .txt or .md file.")
    data = await file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(status_code=413, detail="File is larger than 25 MB.")
    try:
        return await run_in_threadpool(get_engine().add_document, name, data)
    except UnreadableDocument as exc:
        raise HTTPException(status_code=422, detail=f"{name} was not added. {exc}") from exc


@app.delete("/api/documents/{name}", dependencies=[Depends(require_key)])
def remove(name: str) -> dict:
    try:
        return get_engine().remove_document(name)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="No such document.") from exc
