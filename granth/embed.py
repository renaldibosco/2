"""Embedders. All return L2-normalised float32 rows, so a dot product is cosine similarity.

lsa       no downloads, no keys: TF-IDF on word and character n-grams, reduced with SVD on
          this corpus. It catches synonyms that co-occur and spelling variants; fine for a demo
          and for tests, not a replacement for a trained model.
st        sentence-transformers, e.g. BAAI/bge-small-en-v1.5 (pip install sentence-transformers)
openai    any OpenAI-compatible /embeddings endpoint, including the Sarathi gateway
"""
from __future__ import annotations

import math
import os
import re
from collections import Counter

import numpy as np

from .bm25 import tokenize


def _norm(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    return (m / np.maximum(n, 1e-9)).astype(np.float32)


class LSAEmbedder:
    name = "lsa"

    def __init__(self, dim: int = 256):
        self.dim = dim
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray | None = None
        self.proj: np.ndarray | None = None

    @staticmethod
    def _features(text: str) -> list[str]:
        words = tokenize(text)
        grams = [f"#{a}_{b}" for a, b in zip(words, words[1:])]
        chars = []
        for w in words:
            w = f"<{w}>"
            chars += [w[i:i + 4] for i in range(max(1, len(w) - 3))]
        return words + grams + chars

    def fit(self, texts: list[str]) -> None:
        df = Counter()
        feats = [Counter(self._features(t)) for t in texts]
        for f in feats:
            df.update(f.keys())
        keep = [t for t, c in df.items() if c >= 1]
        self.vocab = {t: i for i, t in enumerate(keep)}
        n = len(texts)
        self.idf = np.array([math.log((1 + n) / (1 + df[t])) + 1 for t in keep], dtype=np.float32)
        x = self._tfidf(feats)
        k = max(2, min(self.dim, min(x.shape) - 1))
        # SVD of the document-term matrix: the top right singular vectors are the "topics".
        # Projecting onto them (x · V_k) gives U·S for the corpus itself: big topics weigh more.
        _, _, vt = np.linalg.svd(x, full_matrices=False)
        self.proj = vt[:k].T.astype(np.float32)

    def _tfidf(self, feats: list[Counter]) -> np.ndarray:
        x = np.zeros((len(feats), len(self.vocab)), dtype=np.float32)
        for r, f in enumerate(feats):
            for t, c in f.items():
                j = self.vocab.get(t)
                if j is not None:
                    x[r, j] = (1 + math.log(c)) * self.idf[j]
        return _norm(x)

    def embed(self, texts: list[str]) -> np.ndarray:
        if self.proj is None:
            raise RuntimeError("fit the LSA embedder on the corpus first")
        return _norm(self._tfidf([Counter(self._features(t)) for t in texts]) @ self.proj)

    def state(self) -> dict:
        return {"dim": self.dim, "vocab": self.vocab, "idf": self.idf, "proj": self.proj}

    @classmethod
    def from_state(cls, s: dict) -> "LSAEmbedder":
        e = cls(int(s["dim"]))
        e.vocab, e.idf, e.proj = dict(s["vocab"]), np.asarray(s["idf"]), np.asarray(s["proj"])
        return e


class SentenceTransformerEmbedder:
    name = "st"

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5"):
        from sentence_transformers import SentenceTransformer

        self.model_name = model
        self.model = SentenceTransformer(model)

    def fit(self, texts):  # nothing to learn
        pass

    def embed(self, texts: list[str]) -> np.ndarray:
        return _norm(np.asarray(self.model.encode(texts, normalize_embeddings=True)))


class OpenAIEmbedder:
    name = "openai"

    def __init__(self, model: str = "text-embedding-3-small", base_url: str | None = None, api_key: str | None = None):
        import httpx

        self.model = model
        self.url = (base_url or os.environ.get("GRANTH_EMBED_BASE_URL", "https://api.openai.com/v1")).rstrip("/") + "/embeddings"
        self.key = api_key or os.environ.get("GRANTH_EMBED_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
        self.http = httpx.Client(timeout=60)

    def fit(self, texts):
        pass

    def embed(self, texts: list[str]) -> np.ndarray:
        out = []
        for i in range(0, len(texts), 96):
            r = self.http.post(self.url, headers={"authorization": f"Bearer {self.key}"},
                               json={"model": self.model, "input": texts[i:i + 96]})
            r.raise_for_status()
            out += [d["embedding"] for d in sorted(r.json()["data"], key=lambda d: d["index"])]
        return _norm(np.asarray(out, dtype=np.float32))


def make_embedder(kind: str = "lsa", **kw):
    kind = kind or os.environ.get("GRANTH_EMBEDDER", "lsa")
    if kind == "lsa":
        return LSAEmbedder(**kw)
    if kind == "st":
        return SentenceTransformerEmbedder(**kw)
    if kind == "openai":
        return OpenAIEmbedder(**kw)
    raise ValueError(f"unknown embedder {kind!r}: lsa, st or openai")

