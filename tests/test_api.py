from __future__ import annotations

import dataclasses
import io

import pytest
from fastapi.testclient import TestClient
from pypdf import PdfWriter


def make_client(monkeypatch, settings):
    from sanskritrag import api
    from sanskritrag.service import Engine

    api.get_engine.cache_clear()
    engine = Engine(settings)
    engine.rebuild()
    monkeypatch.setattr(api, "get_engine", lambda: engine)
    return TestClient(api.app), engine


def test_ask_search_and_health(monkeypatch, settings):
    client, _ = make_client(monkeypatch, settings)
    with client:
        h = client.get("/api/health").json()
        assert h["chunks"] > 0 and h["writer"] == "extractive"
        r = client.post("/api/ask", json={"question": "शशकः सिंहम् किम् अवदत्?"}).json()
        assert r["passages"] and r["answer"]
        assert client.post("/api/ask", json={"question": ""}).status_code == 422
        s = client.get("/api/search", params={"q": "dharmakSetre"}).json()
        assert s["passages"][0]["iast"].startswith("dharmakṣetre")


def test_upload_adds_document_and_guards_type(monkeypatch, settings):
    client, engine = make_client(monkeypatch, settings)
    with client:
        r = client.post("/api/documents", files={"file": ("../../evil name.txt", "नवः ग्रन्थः ।".encode(), "text/plain")})
        assert r.status_code == 200
        assert any(d["name"] == "evil_name.txt" for d in r.json()["documents"])
        assert (settings.data_dir / "evil_name.txt").exists()
        bad = client.post("/api/documents", files={"file": ("x.exe", b"MZ", "application/octet-stream")})
        assert bad.status_code == 415


def test_upload_requires_key_when_set(monkeypatch, settings):
    client, engine = make_client(monkeypatch, dataclasses.replace(settings, api_key="k1"))
    with client:
        files = {"file": ("a.txt", "क ।".encode(), "text/plain")}
        assert client.post("/api/documents", files=files).status_code == 401
        assert client.post("/api/documents", files=files, headers={"X-API-Key": "k1"}).status_code == 200


def locked_pdf() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(200, 200)
    writer.encrypt("secret")
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


@pytest.mark.parametrize(
    ("name", "data", "reason"),
    [
        ("cut.pdf", b"%PDF-1.4 cut", "damaged"),
        ("empty.pdf", b"", "damaged"),
        ("locked.pdf", locked_pdf(), "password"),
        ("legacy.txt", b"r\xe2ma", "UTF-8"),
        ("blank.txt", b" \n ", "No readable text"),
    ],
)
def test_unreadable_upload_is_refused_and_changes_nothing(monkeypatch, settings, name, data, reason):
    client, _ = make_client(monkeypatch, settings)
    with client:
        before = client.get("/api/health").json()["documents"]
        r = client.post("/api/documents", files={"file": (name, data)})
        assert r.status_code == 422 and reason in r.json()["detail"]
        assert not (settings.data_dir / name).exists()
        assert client.get("/api/health").json()["documents"] == before
        good = client.post("/api/documents", files={"file": ("good.txt", "नवः ग्रन्थः ।".encode())})
        assert good.status_code == 200


def test_failed_replacement_keeps_the_old_document(monkeypatch, settings):
    client, _ = make_client(monkeypatch, settings)
    with client:
        assert client.post("/api/documents", files={"file": ("gita.txt", b"\xff\x00\xe2")}).status_code == 422
        hits = client.get("/api/search", params={"q": "धर्मक्षेत्रे"}).json()["passages"]
        assert hits[0]["source"] == "gita.txt"


def test_remove_document(monkeypatch, settings):
    client, engine = make_client(monkeypatch, settings)
    with client:
        r = client.delete("/api/documents/gita.txt")
        assert r.status_code == 200
        assert [d["name"] for d in r.json()["documents"]] == ["panchatantra.txt"]
        assert not (settings.data_dir / "gita.txt").exists()
        hits = client.get("/api/search", params={"q": "धर्मक्षेत्रे कुरुक्षेत्रे"}).json()["passages"]
        assert all(p["source"] != "gita.txt" for p in hits)
        assert client.delete("/api/documents/gita.txt").status_code == 404

        outside = settings.data_dir.parent / "outside.txt"
        outside.write_text("क", encoding="utf-8")
        with pytest.raises(KeyError):
            engine.remove_document("../outside.txt")
        assert outside.exists()

        assert client.delete("/api/documents/panchatantra.txt").json()["chunks"] == 0
        assert client.post("/api/ask", json={"question": "शशकः?"}).json()["mode"] == "abstained"


def test_remove_requires_key_and_is_not_open_to_other_sites(monkeypatch, settings):
    client, _ = make_client(monkeypatch, dataclasses.replace(settings, api_key="k1"))
    with client:
        assert client.get("/api/health").json()["key_required"] is True
        assert client.delete("/api/documents/gita.txt").status_code == 401
        assert (settings.data_dir / "gita.txt").exists()
        preflight = client.options(
            "/api/documents/gita.txt",
            headers={"Origin": "https://elsewhere.test", "Access-Control-Request-Method": "DELETE"},
        )
        assert preflight.status_code == 400
        assert client.delete("/api/documents/gita.txt", headers={"X-API-Key": "k1"}).status_code == 200


def test_devanagari_file_names_survive(monkeypatch, settings):
    client, _ = make_client(monkeypatch, settings)
    with client:
        r = client.post("/api/documents", files={"file": ("गीता श्लोकः.txt", "नवः ग्रन्थः ।".encode())})
        assert any(d["name"] == "गीता_श्लोकः.txt" for d in r.json()["documents"])
        assert client.delete("/api/documents/गीता_श्लोकः.txt").status_code == 200
