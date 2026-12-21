from __future__ import annotations

import dataclasses
import os
from pathlib import Path

import pytest

os.environ["SRAG_EMBED_MODEL"] = "none"  # tests use lexical search; no model download
os.environ["SRAG_LLM"] = "none"
os.environ.pop("SRAG_API_KEY", None)

from sanskritrag.config import ROOT, Settings  # noqa: E402

CORPUS = {
    "panchatantra.txt": (
        "सिंहः वने वसति स्म । सः प्रतिदिनम् एकं पशुं खादति स्म ।\n\n"
        "एकदा शशकः सिंहम् अवदत् — अन्यः सिंहः कूपे वसति इति । "
        "सिंहः कूपे स्वप्रतिबिम्बम् दृष्ट्वा तत्र अपतत् ॥ "
        "(The hare tricked the lion into jumping into the well.)"
    ),
    "gita.txt": "धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः । मामकाः पाण्डवाश्चैव किमकुर्वत सञ्जय ॥",
}


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    data = tmp_path / "data"
    data.mkdir()
    for name, text in CORPUS.items():
        (data / name).write_text(text, encoding="utf-8")
    base = Settings.from_env()
    return dataclasses.replace(base, data_dir=data, index_dir=tmp_path / "index", llm="none", embed_model="none")


@pytest.fixture()
def repo_settings() -> Settings:
    """The committed index of data/sanskrit.pdf, searched lexically."""
    base = Settings.from_env()
    return dataclasses.replace(base, data_dir=ROOT / "data", index_dir=ROOT / "data" / "index", embed_model="none")
