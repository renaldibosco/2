"""The index: documents → chunks → BM25 + vectors, saved to a folder and loaded back."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .answer import LLM, Answerer
from .bm25 import BM25
from .chunking import Chunk, chunk_document
from .documents import Document, load
from .embed import LSAEmbedder, make_embedder
from .retrieve import HybridRetriever
from .stores import MemoryStore, make_store


class Index:
    def __init__(self, embedder_kind: str = "lsa", store_kind: str = "memory", store_url: str | None = None,
                 max_tokens: int = 220):
        self.embedder_kind, self.store_kind, self.store_url, self.max_tokens = embedder_kind, store_kind, store_url, max_tokens
        self.docs: dict[str, dict] = {}
        self.chunks: list[Chunk] = []
        self.embedder = make_embedder(embedder_kind)
        self.store = MemoryStore()
        self.bm25 = BM25()
        self._retriever: HybridRetriever | None = None

    # ---- building
    def add(self, doc: Document) -> int:
        if doc.id in self.docs:
            return 0
        new = chunk_document(doc, self.max_tokens)
        self.docs[doc.id] = {"id": doc.id, "source": doc.source, "title": doc.title, "chunks": len(new)}
        self.chunks += new
        self._retriever = None
        return len(new)

    def add_paths(self, paths) -> int:
        n = 0
        for p in paths:
            p = Path(p)
            files = sorted(x for x in p.rglob("*") if x.suffix.lower() in {".md", ".txt", ".html", ".htm", ".pdf", ".docx"}) if p.is_dir() else [p]
            for f in files:
                n += self.add(load(f))
        return n

    def remove(self, doc_id: str) -> bool:
        if doc_id not in self.docs:
            return False
        del self.docs[doc_id]
        self.chunks = [c for c in self.chunks if c.doc_id != doc_id]
        self._retriever = None
        return True

    def build(self) -> None:
        texts = [c.context for c in self.chunks]
        self.bm25 = BM25()
        self.bm25.add(texts)
        if texts:
            self.embedder.fit(texts)
            vecs = self.embedder.embed(texts)
            self.store = make_store(self.store_kind, vecs.shape[1], self.store_url)
            self.store.upsert([c.id for c in self.chunks], vecs)
        self._retriever = HybridRetriever(self.chunks, self.embedder, self.store, self.bm25)

    @property
    def retriever(self) -> HybridRetriever:
        if self._retriever is None:
            self.build()
        return self._retriever

    def answerer(self, llm: LLM | None = None) -> Answerer:
        return Answerer(self.retriever, llm if llm is not None else LLM.from_env())

    # ---- saving (JSON + numpy, no pickle)
    def save(self, folder: str | Path) -> None:
        f = Path(folder)
        f.mkdir(parents=True, exist_ok=True)
        self.retriever  # make sure it is built
        meta = {"embedder": self.embedder_kind, "store": self.store_kind, "max_tokens": self.max_tokens,
                "docs": list(self.docs.values()), "chunks": [asdict(c) for c in self.chunks]}
        (f / "index.json").write_text(json.dumps(meta, ensure_ascii=False))
        arrays = {}
        if isinstance(self.store, MemoryStore):
            arrays["vecs"] = self.store.vecs
        if isinstance(self.embedder, LSAEmbedder) and self.embedder.proj is not None:
            st = self.embedder.state()
            arrays["lsa_idf"], arrays["lsa_proj"] = st["idf"], st["proj"]
            (f / "lsa_vocab.json").write_text(json.dumps(st["vocab"], ensure_ascii=False))
        np.savez_compressed(f / "arrays.npz", **arrays)

    @classmethod
    def open(cls, folder: str | Path, store_url: str | None = None) -> "Index":
        f = Path(folder)
        meta = json.loads((f / "index.json").read_text())
        ix = cls(meta["embedder"], meta["store"], store_url, meta["max_tokens"])
        ix.docs = {d["id"]: d for d in meta["docs"]}
        ix.chunks = [Chunk(**c) for c in meta["chunks"]]
        arrays = np.load(f / "arrays.npz")
        ix.bm25 = BM25()
        ix.bm25.add([c.context for c in ix.chunks])
        if meta["embedder"] == "lsa" and "lsa_proj" in arrays:
            ix.embedder = LSAEmbedder.from_state({"dim": arrays["lsa_proj"].shape[1],
                                                  "vocab": json.loads((f / "lsa_vocab.json").read_text()),
                                                  "idf": arrays["lsa_idf"], "proj": arrays["lsa_proj"]})
        if meta["store"] == "memory" and "vecs" in arrays:
            ix.store = MemoryStore()
            ix.store.upsert([c.id for c in ix.chunks], arrays["vecs"])
        else:
            ix.store = make_store(meta["store"], 0, store_url)  # the database already holds the vectors
        ix._retriever = HybridRetriever(ix.chunks, ix.embedder, ix.store, ix.bm25)
        return ix
