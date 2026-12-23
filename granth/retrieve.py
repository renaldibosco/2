"""Hybrid retrieval: BM25 and dense vectors, fused with Reciprocal Rank Fusion, then reranked.

Why both: BM25 wins on exact names, codes and rare words ("IAM 12118", "pgvector"); dense
vectors win on paraphrase ("how do I put it online" ≈ "deploy on Vercel"). RRF fuses the two
lists by rank, not score, so neither scale has to be calibrated against the other.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from .bm25 import BM25, tokenize
from .chunking import Chunk


@dataclass
class Hit:
    chunk: Chunk
    score: float
    why: dict = field(default_factory=dict)  # ranks and scores from each stage, for debugging and evals


def rrf(rankings: list[list[str]], k: int = 60, weights: list[float] | None = None) -> dict[str, float]:
    """score(d) = Σ_lists w / (k + rank(d)); rank starts at 1."""
    weights = weights or [1.0] * len(rankings)
    out: dict[str, float] = {}
    for w, ranking in zip(weights, rankings):
        for r, cid in enumerate(ranking, 1):
            out[cid] = out.get(cid, 0.0) + w / (k + r)
    return out


class LexicalReranker:
    """A light reranker with no model: rewards chunks that cover more of the query's distinct
    terms, have them close together, and match a phrase from the query in their heading."""

    name = "lexical"

    def score(self, query: str, chunks: list[Chunk]) -> list[float]:
        q = list(dict.fromkeys(tokenize(query)))
        out = []
        for c in chunks:
            words = tokenize(c.context)
            pos: dict[str, list[int]] = {}
            for i, w in enumerate(words):
                pos.setdefault(w, []).append(i)
            found = [t for t in q if t in pos]
            coverage = len(found) / max(1, len(q))
            # proximity: found terms close together count for more. One word on its own proves little,
            # so a single match earns proximity only when the query is a single word.
            if len(found) > 1:
                firsts = sorted(pos[t][0] for t in found)
                span = len(found) / max(len(found), firsts[-1] - firsts[0] + 1)
            else:
                span = 1.0 if found and len(q) == 1 else 0.0
            head = sum(1 for t in q if t in tokenize(c.section)) / max(1, len(q))
            out.append(coverage * 0.6 + span * 0.25 + head * 0.15)
        return out


class CrossEncoderReranker:
    """A trained cross-encoder (pip install sentence-transformers), e.g. BAAI/bge-reranker-base."""

    name = "cross-encoder"

    def __init__(self, model: str = "BAAI/bge-reranker-base"):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model)

    def score(self, query: str, chunks: list[Chunk]) -> list[float]:
        return [float(s) for s in self.model.predict([(query, c.context) for c in chunks])]


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], embedder, store, bm25: BM25, reranker=None):
        self.chunks = {c.id: c for c in chunks}
        self.embedder, self.store, self.bm25 = embedder, store, bm25
        self.order = [c.id for c in chunks]  # BM25 row i is chunk self.order[i]
        self.reranker = reranker if reranker is not None else LexicalReranker()

    def search(self, query: str, k: int = 5, mode: str = "hybrid", candidates: int = 30, rerank: bool = True,
               mmr: float = 0.0) -> list[Hit]:
        why: dict[str, dict] = {}
        lists, weights = [], []
        if mode in ("bm25", "hybrid"):
            ranked = [self.order[i] for i, _ in self.bm25.top(query, candidates)]
            for r, cid in enumerate(ranked, 1):
                why.setdefault(cid, {})["bm25_rank"] = r
            lists.append(ranked); weights.append(1.0)
        if mode in ("dense", "hybrid"):
            qv = self.embedder.embed([query])[0]
            dense = self.store.search(qv, candidates)
            ranked = [cid for cid, s in dense if s > 0.05]
            for r, (cid, s) in enumerate(dense, 1):
                why.setdefault(cid, {}).update(dense_rank=r, dense_sim=round(s, 4))
            lists.append(ranked); weights.append(1.0)
        fused = rrf(lists, weights=weights)
        pool = sorted(fused, key=lambda c: -fused[c])[:candidates]
        hits = [Hit(self.chunks[c], fused[c], {**why.get(c, {}), "rrf": round(fused[c], 5)}) for c in pool if c in self.chunks]
        if rerank and self.reranker and hits:
            scores = self.reranker.score(query, [h.chunk for h in hits])
            # keep the fusion as a tie-breaker, so reranking refines rather than replaces it
            top = max(h.score for h in hits)
            for h, s in zip(hits, scores):
                h.why["rerank"] = round(s, 4)
                h.score = s + 0.25 * h.score / top
            hits.sort(key=lambda h: -h.score)
        if mmr and len(hits) > k:
            hits = self._mmr(query, hits, k, mmr)
        return hits[:k]

    def _mmr(self, query: str, hits: list[Hit], k: int, lam: float) -> list[Hit]:
        """Maximal Marginal Relevance: trade a little relevance for not repeating the same passage."""
        vecs = self.embedder.embed([h.chunk.context for h in hits])
        base = np.array([h.score for h in hits]); base = base / (base.max() or 1)
        chosen: list[int] = []
        while len(chosen) < k:
            best, best_i = -1e9, None
            for i in range(len(hits)):
                if i in chosen:
                    continue
                red = max((float(vecs[i] @ vecs[j]) for j in chosen), default=0.0)
                s = (1 - lam) * base[i] - lam * red
                if s > best:
                    best, best_i = s, i
            chosen.append(best_i)
        return [hits[i] for i in chosen]


def snippet(text: str, n: int = 220) -> str:
    t = re.sub(r"\s+", " ", text).strip()
    return t if len(t) <= n else t[:n].rsplit(" ", 1)[0] + "…"
