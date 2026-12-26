# SanskritRAG

Ask questions about Sanskrit texts in Sanskrit, Hindi, English or romanised Sanskrit. Every answer cites the page it comes from, and when the texts don't hold the answer, it says so.

![Asking in Sanskrit](docs/sa.jpg)

## Why this exists

Most Sanskrit material online is in PDFs, and much of it is unreadable to software. Devanagari fonts often have no correct Unicode map, so extracted text drops conjuncts and puts vowel signs in the wrong place. A general chatbot built on such a file answers from garbage, or from its own memory with no source.

This is what the bundled PDF's own text layer gives for its first line, next to what SanskritRAG reads:

```
text layer:   मूखŊभृȑ˟ "अरे शंखनाद, गǅापणम्, शकŊ राम् आनय ।" इित ˢभृȑम्
SanskritRAG:  मूर्खभृत्यस्य "अरे शंखनाद, गच्छापणम्, शर्कराम् आनय ।" इति स्वभृत्यम्
```

Students, teachers and researchers need three things a generic tool doesn't give them: text they can trust, a page reference for every claim, and the freedom to type `kālidāsa`, `kAlidAsa`, `kalidasa` or `कालिदास` and get the same result.

## What it does

- **Reads broken PDFs.** Each page's text layer is checked for the signs of a bad font map: missing conjuncts, stranded vowel signs, and symbols from unrelated Unicode blocks. Bad or empty pages are read with Tesseract OCR (Sanskrit, Hindi and English models), and OCR noise inside Devanagari lines is removed.
- **Searches across scripts.** All text, indexed and queried, also gets a script-independent key: it is transliterated to IAST and folded to plain letters. Devanagari, IAST, Harvard-Kyoto, ITRANS-style and loose English spellings, along with OCR vowel-length slips, all meet on that key. Character n-grams on the key also match words across sandhi and compounds.
- **Hybrid retrieval.** Three signals are fused with reciprocal rank fusion: word BM25, n-gram BM25, and multilingual sentence vectors (ONNX through fastembed, CPU only, no PyTorch).
- **Refuses when it should.** A passage has to contain enough of the question's rarer words, allowing for inflection and compounds, before anything is answered.
- **Cites every sentence.** Answers come from Gemini, from any OpenAI-compatible server (Ollama, vLLM, LM Studio, OpenAI), or, with no model at all, by quoting the best-matching sentences. A sentence that cites nothing, or cites a passage that wasn't shown, is removed. If the model is down, the system falls back to quoting.
- **Shows the page.** Every passage links to an image of the original page, and the passages can be read in Devanagari or IAST.

## How well it works

`python -m sanskritrag eval` runs 17 questions with known answer pages over `data/sanskrit.pdf`: Sanskrit, Hindi, English, IAST and Harvard-Kyoto. It also runs 3 questions the text does not cover.

| | Text layer only | With OCR (default) |
|---|---|---|
| Answered, with the right page | 47% | **82%** |
| Right page ranked first | 65% | **77%** |
| Right page in the top 5 | 94% | 94% |
| Out-of-scope questions refused | 3/3 | 3/3 |

Sanskrit, Hindi and romanised questions find their page in the top 5 every time. English questions are weakest (3 of 4). The book has no English for one of its stories, and the small multilingual vector model knows little Sanskrit. The benchmark runs in CI on every push.

## Run it

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
# OCR needs Tesseract with Sanskrit and Hindi, plus poppler:
#   Ubuntu: sudo apt install tesseract-ocr tesseract-ocr-san tesseract-ocr-hin poppler-utils
#   macOS:  brew install tesseract tesseract-lang poppler

python -m sanskritrag serve          # http://127.0.0.1:8000
```

The index for the bundled book is committed, so the app answers straight away. To add texts, drop PDFs or `.txt` files into `data/` and run `python -m sanskritrag index`, or upload them in the app. Unchanged files are not read again. A file that cannot be read (damaged, password-protected, not Unicode, or without any text) never stops the others: an upload is refused with the reason, and a file in the folder is listed as not searchable. Documents can be removed in the app, which deletes the file and everything indexed from it.

Or in Docker, with OCR included:

```bash
docker build -t sanskritrag . && docker run -p 8000:8000 --env-file .env sanskritrag
```

Command line:

```bash
python -m sanskritrag ask "शंखनादः शर्करां कथम् आनीतवान्?"
python -m sanskritrag search "bādhati bādhate"
python -m sanskritrag eval
```

## Answer writers

Copy `.env.example` to `.env` and set one of these:

| Setting | Writer |
|---|---|
| `GEMINI_API_KEY` | Gemini (`GEMINI_MODEL`, default `gemini-2.5-flash`) |
| `OPENAI_BASE_URL` (+ `OPENAI_API_KEY`, `OPENAI_MODEL`) | Any OpenAI-compatible server, local Ollama included |
| neither | Quotes the best-matching sentences with citations |

Keep keys in `.env`. It is in `.gitignore`.

## API

| Method | Path | |
|---|---|---|
| POST | `/api/ask` | `{"question": "...", "k": 5}` returns the answer, citations, passages (Devanagari and IAST), page images and per-signal ranks |
| GET | `/api/search?q=` | Passages only |
| POST | `/api/documents` | Upload a PDF or text file and re-index (needs `X-API-Key` when `SRAG_API_KEY` is set). 422 with the reason if the file cannot be read |
| DELETE | `/api/documents/{name}` | Delete a document and its passages (same key) |
| GET | `/api/health` | Documents, pages read by OCR, retrieval mode, writer |

## Configuration

| Variable | Default | |
|---|---|---|
| `SRAG_OCR` | `auto` | `auto` reads broken or empty pages with OCR; `always`; `never` |
| `SRAG_OCR_LANGS` | `san+hin+eng` | Tesseract languages |
| `SRAG_EMBED_MODEL` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | Any fastembed model, or `none` for lexical search only |
| `SRAG_DATA_DIR`, `SRAG_INDEX_DIR` | `data/`, `data/index/` | |
| `SRAG_TOP_K` | 5 | Passages per question |
| `SRAG_API_KEY` | unset | Protects uploads |

## Layout

```
sanskritrag/
  text.py       normalisation, broken-text detection, transliteration, loose keys, coverage
  ingest.py     PDF and text reading, OCR, page-bound sentence chunking, page images
  index.py      BM25 (Lucene IDF), embeddings, incremental index on disk
  retrieve.py   hybrid search and the refusal check
  generate.py   prompt, citation validation, Gemini / OpenAI-compatible / quoting writers
  service.py    the pipeline used by the API and the command line
  api.py        FastAPI app, serves web/
  evaluate.py   the retrieval benchmark (questions in eval/questions.jsonl)
web/            the reading-room interface (no build step)
tests/          31 tests, including OCR on a real broken page
```

The original project report and demo video are in `report/` and `RAG model demo video/`.
