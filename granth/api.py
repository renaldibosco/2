"""HTTP API: upload documents, ask questions, see why each passage was chosen."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from pydantic import BaseModel

from .documents import from_text, load
from .index import Index


class Query(BaseModel):
    question: str
    k: int = 5
    mode: str = "hybrid"  # bm25 | dense | hybrid


class TextDoc(BaseModel):
    text: str
    source: str = "pasted.md"


def create_app(index: Index | None = None, folder: str | None = None) -> FastAPI:
    folder = folder or os.environ.get("GRANTH_INDEX", ".granth")
    if index is None:
        index = Index.open(folder) if (Path(folder) / "index.json").exists() else Index()
    app = FastAPI(title="Granth RAG", version="1.0.0")
    app.state.index = index

    def persist():
        index.build()
        index.save(folder)

    @app.get("/health")
    def health():
        return {"ok": True, "documents": len(index.docs), "chunks": len(index.chunks)}

    @app.get("/documents")
    def documents():
        return list(index.docs.values())

    @app.post("/documents")
    async def upload(file: UploadFile):
        suffix = Path(file.filename or "upload.txt").suffix.lower()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / Path(file.filename or f"upload{suffix}").name
            p.write_bytes(await file.read())
            try:
                doc = load(p)
            except ValueError as e:
                raise HTTPException(415, str(e)) from e
        n = index.add(doc)
        persist()
        return {"id": doc.id, "source": doc.source, "chunks": n, "duplicate": n == 0}

    @app.post("/documents/text")
    def add_text(body: TextDoc):
        doc = from_text(body.text, body.source)
        n = index.add(doc)
        persist()
        return {"id": doc.id, "chunks": n, "duplicate": n == 0}

    @app.delete("/documents/{doc_id}")
    def delete(doc_id: str):
        if not index.remove(doc_id):
            raise HTTPException(404, "no such document")
        persist()
        return {"deleted": doc_id}

    @app.post("/query")
    def query(q: Query):
        if not index.chunks:
            raise HTTPException(409, "add a document first")
        if q.mode not in ("bm25", "dense", "hybrid"):
            raise HTTPException(422, "mode is bm25, dense or hybrid")
        return index.answerer().ask(q.question, k=q.k, mode=q.mode).as_dict()

    return app
