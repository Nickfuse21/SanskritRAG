"""Answer writing with citation checks.

Whatever writes the answer (Gemini, any OpenAI-compatible server such as Ollama or
vLLM, or no model at all), every sentence must cite a passage that was actually
shown. Uncited sentences are removed; if nothing is left, the system abstains.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import httpx

from sanskritrag.config import Settings
from sanskritrag.text import DEVA, sentences, word_coverage

CITE = re.compile(r"\[(\d+)\]")
ABSTAIN_EN = "I could not find this in the indexed texts."
ABSTAIN_SA = "अनुक्रमितेषु ग्रन्थेषु उत्तरं न लब्धम्।"

PROMPT = """You answer questions about Sanskrit texts using only the numbered passages below.

Rules:
- Answer in the language of the question (Sanskrit, Hindi or English).
- End every sentence with the passage number(s) it relies on, like [1] or [2][3].
- Quote Sanskrit in Devanagari exactly as it appears in the passage when you quote.
- If the passages do not contain the answer, reply exactly: {abstain}
- Do not use outside knowledge.

Passages:
{context}

Question: {question}
Answer:"""


@dataclass
class Draft:
    text: str
    cited: list[int]
    mode: str
    dropped: int = 0


def abstain_text(question: str) -> str:
    return ABSTAIN_SA if DEVA.search(question) else ABSTAIN_EN


def build_context(passages: list[str]) -> str:
    return "\n\n".join(f"[{i}] {p}" for i, p in enumerate(passages, start=1))


def validate(text: str, n_passages: int, question: str) -> Draft:
    text = text.strip()
    abstain = abstain_text(question)
    if not text or text.rstrip(".। ") in {ABSTAIN_EN.rstrip("."), ABSTAIN_SA.rstrip("।")}:
        return Draft(abstain, [], "abstained")
    kept, cited, dropped = [], [], 0
    for sent in sentences(text) or [text]:
        nums = [int(n) for n in CITE.findall(sent)]
        valid = [n for n in nums if 1 <= n <= n_passages]
        if not valid or len(valid) != len(nums):
            dropped += 1
            continue
        kept.append(sent)
        cited.extend(n for n in valid if n not in cited)
    if not kept:
        return Draft(abstain, [], "abstained", dropped)
    return Draft(" ".join(kept), cited, "generated", dropped)


def extractive(question: str, passages: list[str], max_sentences: int = 2) -> Draft:
    """No model configured: quote the sentences that best match the question."""
    scored = []
    for i, passage in enumerate(passages[:3], start=1):
        for sent in sentences(passage):
            scored.append((word_coverage(question, sent), -i, sent, i))
    scored.sort(reverse=True)
    picked, seen = [], set()
    for s in scored:
        if s[0] < 0.3 or s[2] in seen:
            continue
        seen.add(s[2])
        picked.append(s)
        if len(picked) == max_sentences:
            break
    if not picked:
        return Draft(abstain_text(question), [], "abstained")
    picked.sort(key=lambda s: (-s[1], passages[s[3] - 1].find(s[2])))
    text = " ".join(f"{s[2]} [{s[3]}]" for s in picked)
    return Draft(text, sorted({s[3] for s in picked}), "extractive")


class Writer:
    def __init__(self, settings: Settings, client: httpx.Client | None = None) -> None:
        self.settings = settings
        self._http = client

    @property
    def name(self) -> str:
        s = self.settings
        return {"gemini": s.gemini_model, "openai": s.openai_model}.get(s.llm, "extractive")

    def _gemini(self, prompt: str) -> str:
        import os

        from google import genai

        client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        resp = client.models.generate_content(model=self.settings.gemini_model, contents=[prompt])
        return resp.text or ""

    def _openai(self, prompt: str) -> str:
        import os

        headers = {}
        if os.environ.get("OPENAI_API_KEY"):
            headers["Authorization"] = f"Bearer {os.environ['OPENAI_API_KEY']}"
        http = self._http or httpx.Client(timeout=60)
        resp = http.post(
            f"{self.settings.openai_base_url}/chat/completions",
            headers=headers,
            json={
                "model": self.settings.openai_model,
                "temperature": 0,
                "messages": [{"role": "user", "content": prompt}],
            },
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]

    def write(self, question: str, passages: list[str]) -> Draft:
        if not passages:
            return Draft(abstain_text(question), [], "abstained")
        if self.settings.llm == "none":
            return extractive(question, passages)
        prompt = PROMPT.format(abstain=abstain_text(question), context=build_context(passages), question=question)
        raw = self._gemini(prompt) if self.settings.llm == "gemini" else self._openai(prompt)
        return validate(raw, len(passages), question)
