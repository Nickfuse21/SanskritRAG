from __future__ import annotations

import io
import json
import shutil

import httpx
import numpy as np
import pytest
from pypdf import PdfReader, PdfWriter

from sanskritrag.evaluate import run
from sanskritrag.generate import ABSTAIN_SA, Writer, validate
from sanskritrag.index import Index
from sanskritrag.ingest import Page, chunk_pages, ocr_available, read_pages
from sanskritrag.service import Engine


def test_chunks_never_cross_pages_and_keep_whole_sentences():
    pages = [Page("a.pdf", 1, "क ख ग । " * 80, "text"), Page("a.pdf", 2, "घ ङ । च छ ॥", "text")]
    chunks = chunk_pages(pages, max_chars=120)
    assert {c.page for c in chunks} == {1, 2}
    assert all(len(c.text) <= 130 for c in chunks)
    assert all(c.text.endswith(("।", "॥")) for c in chunks)


def test_index_is_incremental(settings):
    first = Index.build(settings)
    stamp = first.manifest["docs"]["gita.txt"]["indexed_at"]
    (settings.data_dir / "new.txt").write_text("नवः ग्रन्थः अत्र अस्ति ।", encoding="utf-8")
    second = Index.build(settings)
    assert second.manifest["docs"]["gita.txt"]["indexed_at"] == stamp
    assert "new.txt" in second.manifest["docs"]
    assert len(Index.load(settings.index_dir).chunks) == len(second.chunks)


def test_bad_file_in_the_folder_does_not_stop_the_rest(settings):
    (settings.data_dir / "bad.pdf").write_bytes(b"%PDF-1.4 cut")
    engine = Engine(settings)
    stats = engine.rebuild()
    assert {d["name"] for d in stats["documents"]} == {"gita.txt", "panchatantra.txt"}
    assert stats["skipped"] == [{"name": "bad.pdf", "reason": "The PDF is damaged or incomplete."}]
    assert engine.remove_document("bad.pdf")["skipped"] == []


def test_pdf_with_only_an_owner_password_is_read(tmp_path, repo_settings):
    """Publishers restrict printing this way; anyone can open the file."""
    pdf = tmp_path / "restricted.pdf"
    writer = PdfWriter()
    writer.add_page(PdfReader(str(repo_settings.data_dir / "sanskrit.pdf")).pages[0])
    writer.encrypt(user_password="", owner_password="owner", algorithm="AES-256")
    writer.write(pdf)
    assert "शंखनाद" in read_pages(pdf, ocr="never")[0].text


def test_utf16_text_files_are_read(settings):
    (settings.data_dir / "notepad.txt").write_bytes("रामः वनं गच्छति ।".encode("utf-16"))
    index = Index.build(settings)
    assert [c.text for c in index.chunks if c.source == "notepad.txt"] == ["रामः वनं गच्छति ।"]


def test_vectors_stay_aligned_when_documents_come_and_go(settings):
    class FakeEmbedder:
        model_name = "fake"

        def embed(self, texts):
            return np.array([[len(t), 1.0] for t in texts], dtype=np.float32).reshape(-1, 2)

    (settings.data_dir / "blank.txt").write_text(" ", encoding="utf-8")
    full = Index.build(settings, FakeEmbedder())
    assert full.manifest["skipped"].keys() == {"blank.txt"}
    (settings.data_dir / "gita.txt").unlink()
    index = Index.build(settings, FakeEmbedder())
    assert [v[0] for v in index.embeddings] == [len(c.text) for c in index.chunks]


@pytest.mark.skipif(not ocr_available(), reason="tesseract/pdftoppm not installed")
def test_removing_a_pdf_removes_its_page_images(settings, repo_settings):
    engine = Engine(settings)
    writer = PdfWriter()
    writer.add_page(PdfReader(str(repo_settings.data_dir / "sanskrit.pdf")).pages[0])
    out = io.BytesIO()
    writer.write(out)
    engine.add_document("page.pdf", out.getvalue())
    image = settings.index_dir / "pages" / "page-1.jpg"
    assert image.exists()
    engine.remove_document("page.pdf")
    assert not image.exists()


def test_answers_cite_and_refuse(settings):
    engine = Engine(settings)
    engine.rebuild()
    out = engine.ask("सिंहः कूपे किम् अपश्यत्?")
    assert out["mode"] == "extractive"
    assert out["cited"] and out["passages"][0]["source"] == "panchatantra.txt"
    assert "[1]" in out["answer"]

    romanized = engine.search("kurukSetre dharmakSetre")
    assert romanized["devanagari_query"] == "कुरुक्षेत्रे धर्मक्षेत्रे"
    assert romanized["passages"][0]["source"] == "gita.txt"

    none = engine.ask("What is the capital of France?")
    assert none["mode"] == "abstained"
    assert none["cited"] == []


def test_validate_drops_uncited_and_invented_citations():
    draft = validate("शशकः सिंहम् अवञ्चयत् [1]. सिंहः बलवान् आसीत्. कूपे जलम् आसीत् [7].", 2, "प्रश्नः")
    assert draft.text == "शशकः सिंहम् अवञ्चयत् [1]."
    assert draft.cited == [1] and draft.dropped == 2
    assert validate("सिंहः बलवान् आसीत्.", 2, "कः?").text == ABSTAIN_SA


def test_openai_compatible_writer(settings):
    import dataclasses

    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": "शशकः सिंहम् कूपे पातितवान् [1]."}}]})

    s = dataclasses.replace(settings, llm="openai", openai_base_url="http://llm.test/v1", openai_model="local")
    writer = Writer(s, client=httpx.Client(transport=httpx.MockTransport(handler)))
    draft = writer.write("शशकः किम् अकरोत्?", ["एकदा शशकः सिंहम् अवदत् ।"])
    assert draft.mode == "generated" and draft.cited == [1]
    assert "[1] एकदा शशकः" in seen["body"]["messages"][0]["content"]


def test_model_failure_falls_back_to_quotes(settings):
    import dataclasses

    class Broken(Writer):
        def _openai(self, prompt: str) -> str:
            raise httpx.ConnectError("down")

    s = dataclasses.replace(settings, llm="openai")
    engine = Engine(s, writer=Broken(s))
    engine.rebuild()
    out = engine.ask("सिंहः कूपे किम् अपश्यत्?")
    assert out["mode"] == "extractive_fallback"
    assert out["cited"]


def test_retrieval_quality_on_the_bundled_text(repo_settings):
    report = run(Engine(repo_settings), repo_settings.data_dir.parent / "eval" / "questions.jsonl")
    s = report["summary"]
    assert s["hit@5"] >= 0.9
    assert s["by_kind"]["sanskrit"]["hit@5"] == 1.0
    assert s["by_kind"]["romanized"]["hit@5"] == 1.0
    assert s["refused_out_of_scope"] == "3/3"


@pytest.mark.skipif(not ocr_available(), reason="tesseract/pdftoppm not installed")
def test_broken_pdf_pages_are_read_with_ocr(tmp_path, repo_settings):
    pdf = tmp_path / "s.pdf"
    shutil.copy(repo_settings.data_dir / "sanskrit.pdf", pdf)
    writer = PdfWriter()
    writer.add_page(PdfReader(str(pdf)).pages[0])
    with pdf.open("wb") as fh:
        writer.write(fh)
    pages = read_pages(pdf, ocr="auto")
    assert pages[0].method == "ocr"
    assert "मूर्खभृत्यस्य" in pages[0].text
    assert "शर्कराम्" in pages[0].text
