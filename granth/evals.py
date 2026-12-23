"""Evaluation: how well each retrieval mode finds the right passage, and how grounded the answers are.

An eval file is JSON Lines, one question each:
  {"q": "...", "source": "koshika-readme.md", "section": "Deploy on Vercel", "contains": ["Vercel"]}
  {"q": "What is the capital of Peru?", "unanswerable": true}

A retrieved chunk counts as relevant when its source matches and its heading path contains `section`.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

MODES = [("bm25", "bm25", False), ("dense", "dense", False), ("hybrid", "hybrid", False), ("hybrid + rerank", "hybrid", True)]


@dataclass
class Case:
    q: str
    source: str | None = None
    section: str | None = None
    contains: list[str] | None = None
    unanswerable: bool = False


def load_cases(path) -> list[Case]:
    out = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            out.append(Case(d["q"], d.get("source"), d.get("section"), d.get("contains"), bool(d.get("unanswerable"))))
    return out


def relevant(case: Case, chunk) -> bool:
    if case.source and chunk.source != case.source:
        return False
    return not case.section or case.section.lower() in (chunk.section or "").lower()


def retrieval_metrics(index, cases: list[Case], k: int = 5) -> dict[str, dict]:
    results = {}
    answerable = [c for c in cases if not c.unanswerable]
    for label, mode, rerank in MODES:
        h1 = h3 = hk = rr = nd = 0.0
        for c in answerable:
            hits = index.retriever.search(c.q, k=k, mode=mode, rerank=rerank)
            ranks = [i for i, h in enumerate(hits, 1) if relevant(c, h.chunk)]
            first = ranks[0] if ranks else None
            h1 += first == 1
            h3 += bool(first and first <= 3)
            hk += bool(first)
            rr += 1 / first if first else 0
            nd += sum(1 / math.log2(r + 1) for r in ranks) / sum(1 / math.log2(i + 1) for i in range(1, min(k, max(1, len(ranks))) + 1)) if ranks else 0
        n = max(1, len(answerable))
        results[label] = {"hit@1": h1 / n, "hit@3": h3 / n, f"hit@{k}": hk / n, "mrr": rr / n, f"ndcg@{k}": nd / n}
    return results


def answer_metrics(index, cases: list[Case], llm=None) -> dict:
    a = index.answerer(llm)
    contains = supported = refuse_ok = refuse_wrong = 0
    n_ans = n_un = 0
    rows = []
    for c in cases:
        ans = a.ask(c.q)
        if c.unanswerable:
            n_un += 1
            refuse_ok += ans.refused
        else:
            n_ans += 1
            refuse_wrong += ans.refused
            ok = bool(c.contains) and any(x.lower() in ans.text.lower() for x in c.contains)
            contains += ok
            supported += ans.supported
        rows.append({"q": c.q, "answer": ans.text, "supported": round(ans.supported, 2), "refused": ans.refused})
    return {"answer_has_expected": contains / max(1, n_ans), "supported_sentences": supported / max(1, n_ans),
            "refused_unanswerable": refuse_ok / max(1, n_un), "refused_answerable": refuse_wrong / max(1, n_ans),
            "mode": "llm" if a.llm else "extractive", "rows": rows}


def table(results: dict[str, dict]) -> str:
    cols = list(next(iter(results.values())).keys())
    head = "| mode | " + " | ".join(cols) + " |\n|---|" + "---:|" * len(cols)
    rows = [f"| {m} | " + " | ".join(f"{v:.2f}" for v in r.values()) + " |" for m, r in results.items()]
    return "\n".join([head, *rows])


def run_ragas(index, cases: list[Case]):  # optional: pip install ragas, and an LLM for it to judge with
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import answer_relevancy, context_precision, faithfulness
    except ImportError as e:
        raise SystemExit("Ragas is optional: pip install ragas datasets, and set an LLM for it") from e
    a = index.answerer()
    rows = {"question": [], "answer": [], "contexts": [], "ground_truth": []}
    for c in cases:
        if c.unanswerable:
            continue
        ans = a.ask(c.q)
        rows["question"].append(c.q)
        rows["answer"].append(ans.text)
        rows["contexts"].append([h.chunk.text for h in ans.hits])
        rows["ground_truth"].append(" ".join(c.contains or []))
    return evaluate(Dataset.from_dict(rows), metrics=[faithfulness, answer_relevancy, context_precision])
