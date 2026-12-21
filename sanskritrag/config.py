from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def _load_dotenv() -> None:
    """Read KEY=VALUE lines from a local .env without overriding the real environment."""
    path = ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    index_dir: Path
    embed_model: str
    llm: str  # "gemini", "openai" or "none"
    gemini_model: str
    openai_base_url: str
    openai_model: str
    ocr: str  # "auto", "always" or "never"
    ocr_langs: str
    api_key: str
    top_k: int

    @classmethod
    def from_env(cls) -> Settings:
        _load_dotenv()
        llm = os.environ.get("SRAG_LLM", "").strip().lower()
        if not llm:
            if os.environ.get("GEMINI_API_KEY"):
                llm = "gemini"
            elif os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENAI_BASE_URL"):
                llm = "openai"
            else:
                llm = "none"
        return cls(
            data_dir=Path(os.environ.get("SRAG_DATA_DIR") or ROOT / "data"),
            index_dir=Path(os.environ.get("SRAG_INDEX_DIR") or ROOT / "data" / "index"),
            embed_model=os.environ.get(
                "SRAG_EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
            ),
            llm=llm,
            gemini_model=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"),
            openai_base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
            openai_model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
            ocr=os.environ.get("SRAG_OCR", "auto").lower(),
            ocr_langs=os.environ.get("SRAG_OCR_LANGS", "san+hin+eng"),
            api_key=os.environ.get("SRAG_API_KEY", "").strip(),
            top_k=int(os.environ.get("SRAG_TOP_K", "5")),
        )
