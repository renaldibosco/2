"""Vector stores. MemoryStore is the default and what the tests use; PgVector and Qdrant
hold the same rows in a database for corpora that outgrow memory."""
from __future__ import annotations

import json

import numpy as np


class MemoryStore:
    """Rows in a numpy matrix: exact cosine search, which is fast to ~100k chunks."""

    def __init__(self):
        self.ids: list[str] = []
        self.vecs = np.zeros((0, 0), dtype=np.float32)

    def upsert(self, ids: list[str], vecs: np.ndarray) -> None:
        keep = [i for i, x in enumerate(self.ids) if x not in set(ids)]
        old = self.vecs[keep] if len(self.ids) else np.zeros((0, vecs.shape[1]), dtype=np.float32)
        self.ids = [self.ids[i] for i in keep] + list(ids)
        self.vecs = np.vstack([old, vecs]).astype(np.float32)

    def delete(self, ids: set[str]) -> None:
        keep = [i for i, x in enumerate(self.ids) if x not in ids]
        self.ids = [self.ids[i] for i in keep]
        self.vecs = self.vecs[keep]

    def search(self, q: np.ndarray, k: int) -> list[tuple[str, float]]:
        if not self.ids:
            return []
        sims = self.vecs @ q.astype(np.float32)
        order = np.argsort(-sims)[:k]
        return [(self.ids[i], float(sims[i])) for i in order]


class PgVectorStore:
    """PostgreSQL with the pgvector extension. Needs: pip install "psycopg[binary]".

    Uses an HNSW index with cosine distance; `<=>` is pgvector's cosine-distance operator."""

    def __init__(self, dsn: str, dim: int, table: str = "granth_chunks"):
        import psycopg

        self.table, self.dim = table, dim
        self.conn = psycopg.connect(dsn, autocommit=True)
        with self.conn.cursor() as c:
            c.execute("CREATE EXTENSION IF NOT EXISTS vector")
            c.execute(f"CREATE TABLE IF NOT EXISTS {table} (id text PRIMARY KEY, embedding vector({dim}))")
            c.execute(f"CREATE INDEX IF NOT EXISTS {table}_hnsw ON {table} USING hnsw (embedding vector_cosine_ops)")

    @staticmethod
    def _lit(v: np.ndarray) -> str:
        return "[" + ",".join(f"{x:.6f}" for x in v) + "]"

    def upsert(self, ids, vecs):
        with self.conn.cursor() as c:
            c.executemany(f"INSERT INTO {self.table} (id, embedding) VALUES (%s, %s::vector) "
                          f"ON CONFLICT (id) DO UPDATE SET embedding = EXCLUDED.embedding",
                          [(i, self._lit(v)) for i, v in zip(ids, vecs)])

    def delete(self, ids):
        with self.conn.cursor() as c:
            c.execute(f"DELETE FROM {self.table} WHERE id = ANY(%s)", (list(ids),))

    def search(self, q, k):
        with self.conn.cursor() as c:
            c.execute(f"SELECT id, 1 - (embedding <=> %s::vector) FROM {self.table} ORDER BY embedding <=> %s::vector LIMIT %s",
                      (self._lit(q), self._lit(q), k))
            return [(r[0], float(r[1])) for r in c.fetchall()]


class QdrantStore:
    """Qdrant over its HTTP API (no client library needed). Point ids are derived from chunk ids."""

    def __init__(self, url: str, dim: int, collection: str = "granth"):
        import httpx

        self.url, self.col, self.http = url.rstrip("/"), collection, httpx.Client(timeout=30)
        r = self.http.get(f"{self.url}/collections/{collection}")
        if r.status_code == 404:
            self.http.put(f"{self.url}/collections/{collection}",
                          json={"vectors": {"size": dim, "distance": "Cosine"}}).raise_for_status()

    @staticmethod
    def _pid(chunk_id: str) -> int:
        import hashlib
        return int(hashlib.sha1(chunk_id.encode()).hexdigest()[:15], 16)

    def upsert(self, ids, vecs):
        pts = [{"id": self._pid(i), "vector": v.tolist(), "payload": {"chunk": i}} for i, v in zip(ids, vecs)]
        self.http.put(f"{self.url}/collections/{self.col}/points?wait=true", json={"points": pts}).raise_for_status()

    def delete(self, ids):
        self.http.post(f"{self.url}/collections/{self.col}/points/delete?wait=true",
                       json={"points": [self._pid(i) for i in ids]}).raise_for_status()

    def search(self, q, k):
        r = self.http.post(f"{self.url}/collections/{self.col}/points/search",
                           json={"vector": q.tolist(), "limit": k, "with_payload": True})
        r.raise_for_status()
        return [(p["payload"]["chunk"], float(p["score"])) for p in r.json()["result"]]


def make_store(kind: str, dim: int, url: str | None = None):
    if kind == "memory":
        return MemoryStore()
    if kind == "pgvector":
        return PgVectorStore(url, dim)
    if kind == "qdrant":
        return QdrantStore(url, dim)
    raise ValueError(f"unknown store {kind!r}: memory, pgvector or qdrant")


def dumps_ids(ids) -> str:
    return json.dumps(list(ids))
