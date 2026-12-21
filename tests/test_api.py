from __future__ import annotations

from fastapi.testclient import TestClient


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
    import dataclasses

    client, engine = make_client(monkeypatch, dataclasses.replace(settings, api_key="k1"))
    with client:
        files = {"file": ("a.txt", "क ।".encode(), "text/plain")}
        assert client.post("/api/documents", files=files).status_code == 401
        assert client.post("/api/documents", files=files, headers={"X-API-Key": "k1"}).status_code == 200
