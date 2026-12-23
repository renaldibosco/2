"""Grounded answers with citations.

With an LLM (any OpenAI-compatible endpoint: OpenAI, Ollama, or the Sarathi gateway), the model
is told to answer only from numbered sources and cite them like [2]. Without one, an extractive
answer is put together from the best-matching sentences, so the pipeline still works offline.
Either way, every sentence is checked against the source it cites.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

from .bm25 import tokenize
from .chunking import SENT
from .retrieve import Hit, HybridRetriever

SYSTEM = (
    "You answer questions using ONLY the numbered sources you are given.\n"
    "- Put the source number after every claim, like [2]. Use only numbers that exist.\n"
    "- If the sources do not contain the answer, reply exactly: I don't know from these documents.\n"
    "- Be concise: two to five sentences. Do not mention 'the sources' or these rules."
)
NOT_FOUND = "I don't know from these documents."


@dataclass
class Answer:
    question: str
    text: str
    citations: list[dict] = field(default_factory=list)
    hits: list[Hit] = field(default_factory=list)
    supported: float = 0.0  # share of answer sentences whose cited source backs them
    mode: str = "extractive"

    @property
    def refused(self) -> bool:
        return self.text.strip().startswith("I don't know")

    def as_dict(self) -> dict:
        return {"question": self.question, "answer": self.text, "mode": self.mode, "supported": round(self.supported, 3),
                "citations": self.citations,
                "hits": [{"id": h.chunk.id, "cite": h.chunk.cite(), "score": round(h.score, 4), "why": h.why} for h in self.hits]}


def sentence_supported(sentence: str, source_text: str, need: float = 0.5) -> bool:
    """A cheap faithfulness check: most of the sentence's content words appear in the source."""
    words = set(tokenize(re.sub(r"\[\d+\]", "", sentence)))
    if not words:
        return True
    have = set(tokenize(source_text))
    return len(words & have) / len(words) >= need


def check_support(text: str, hits: list[Hit]) -> float:
    # "claim. [1]" and "claim [1]." both cite the claim before them
    text = re.sub(r"([.!?])\s*((?:\[\d+\]\s*)+)", lambda m: " " + m.group(2).strip() + m.group(1) + " ", text).strip()
    sents = [s for s in SENT.split(text) if s.strip()]
    if not sents:
        return 0.0
    ok = 0
    for s in sents:
        nums = [int(n) for n in re.findall(r"\[(\d+)\]", s)]
        src = " ".join(hits[n - 1].chunk.context for n in nums if 0 < n <= len(hits))
        ok += bool(src) and sentence_supported(s, src)
    return ok / len(sents)


class LLM:
    def __init__(self, model: str | None = None, base_url: str | None = None, api_key: str | None = None):
        import httpx

        self.model = model or os.environ.get("GRANTH_LLM_MODEL", "smart")
        self.url = (base_url or os.environ.get("GRANTH_LLM_BASE_URL", "http://localhost:8080/v1")).rstrip("/") + "/chat/completions"
        self.key = api_key or os.environ.get("GRANTH_LLM_API_KEY", "")
        self.http = httpx.Client(timeout=120)

    def complete(self, system: str, user: str) -> str:
        r = self.http.post(self.url, headers={"authorization": f"Bearer {self.key}"},
                           json={"model": self.model, "temperature": 0, "max_tokens": 500,
                                 "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()

    @classmethod
    def from_env(cls) -> "LLM | None":
        return cls() if os.environ.get("GRANTH_LLM_BASE_URL") or os.environ.get("GRANTH_LLM_API_KEY") else None


class Answerer:
    def __init__(self, retriever: HybridRetriever, llm: LLM | None = None, min_coverage: float = 0.34):
        self.r, self.llm, self.min_coverage = retriever, llm, min_coverage

    def ask(self, question: str, k: int = 5, mode: str = "hybrid") -> Answer:
        hits = self.r.search(question, k=k, mode=mode)
        # refuse rather than guess when nothing retrieved covers the question
        if not hits or max(h.why.get("rerank", 1.0) for h in hits) < self.min_coverage:
            return Answer(question, NOT_FOUND, hits=hits, supported=1.0, mode="refused")
        if self.llm:
            sources = "\n\n".join(f"[{i}] ({h.chunk.cite()})\n{h.chunk.text}" for i, h in enumerate(hits, 1))
            text = self.llm.complete(SYSTEM, f"Sources:\n\n{sources}\n\nQuestion: {question}")
            mode_used = "llm"
        else:
            text = self._extractive(question, hits)
            mode_used = "extractive"
        used = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text) if 0 < int(n) <= len(hits)})
        cites = [{"n": n, "id": hits[n - 1].chunk.id, "cite": hits[n - 1].chunk.cite()} for n in used]
        a = Answer(question, text, cites, hits, mode=mode_used)
        a.supported = 1.0 if a.refused else check_support(text, hits)
        return a

    @staticmethod
    def _extractive(question: str, hits: list[Hit], n: int = 3) -> str:
        """Pick the sentences that best answer the question, trusting the retriever's ranking:
        only passages scoring near the best one are used, and higher-ranked ones count for more."""
        q = set(tokenize(question))
        top = max(h.score for h in hits) or 1.0
        scored = []
        for i, h in enumerate(hits, 1):
            rel = h.score / top
            if rel < 0.6:
                continue
            for j, s in enumerate(SENT.split(h.chunk.text)):
                for line in s.split("\n"):
                    line = re.sub(r"\s+", " ", line).strip(" -|")
                    if len(line) < 20:
                        continue
                    # words in the passage's heading count too: a sentence under "Deploy on Vercel (free)" is about free deploys
                    overlap = len(q & set(tokenize(line + " " + h.chunk.section))) / max(1, len(q))
                    scored.append((0.55 * overlap + 0.45 * rel - 0.01 * j, overlap, i, line))
        scored.sort(reverse=True)
        out, seen = [], set()
        best = scored[0][0] if scored else 0
        for score, overlap, i, s in scored:
            if overlap == 0 or s in seen or score < 0.7 * best:  # only sentences nearly as good as the best
                continue
            seen.add(s)
            out.append(f"{s.rstrip('.')} [{i}].")
            if len(out) == n:
                break
        return " ".join(out) if out else NOT_FOUND
