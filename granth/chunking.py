"""Structure-aware chunking.

Chunks follow the document's own shape: a chunk never spans two sections, code and tables
stay whole where they fit, long paragraphs split at sentence ends, and each chunk carries
its heading path ("Koshika > Deploy on Vercel") so retrieval and citations know where it is.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .documents import Document

SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
WORD = re.compile(r"\w+", re.UNICODE)


def n_tokens(text: str) -> int:
    """Close enough to a BPE count for sizing chunks: words plus a little for punctuation."""
    return int(len(WORD.findall(text)) * 1.3) + 1


@dataclass
class Chunk:
    id: str
    doc_id: str
    source: str
    title: str
    section: str
    text: str
    page: int | None = None
    kind: str = "text"

    @property
    def context(self) -> str:
        """What gets embedded and searched: the heading path makes short chunks findable."""
        return f"{self.section}\n{self.text}" if self.section else self.text

    def cite(self) -> str:
        where = self.section or self.title
        return f"{self.source} › {where}" + (f" (p. {self.page})" if self.page else "")


def _split_long(text: str, max_tokens: int) -> list[str]:
    if n_tokens(text) <= max_tokens:
        return [text]
    out, cur = [], ""
    for s in SENT.split(text):
        if cur and n_tokens(cur + " " + s) > max_tokens:
            out.append(cur.strip())
            cur = s
        else:
            cur = f"{cur} {s}" if cur else s
    if cur.strip():
        out.append(cur.strip())
    # a single sentence longer than the limit: cut it by words
    final = []
    for piece in out:
        if n_tokens(piece) <= max_tokens * 1.5:
            final.append(piece)
            continue
        words, step = piece.split(), int(max_tokens / 1.3)
        final += [" ".join(words[i:i + step]) for i in range(0, len(words), step)]
    return final


def chunk_document(doc: Document, max_tokens: int = 220, overlap_sentences: int = 1) -> list[Chunk]:
    chunks: list[Chunk] = []
    groups: list[tuple[str, int | None, list]] = []
    # group consecutive blocks with the same heading path and page
    for b in doc.blocks:
        key = (" › ".join(b.headings), b.page)
        if groups and (groups[-1][0], groups[-1][1]) == key:
            groups[-1][2].append(b)
        else:
            groups.append((key[0], key[1], [b]))

    for section, page, blocks in groups:
        cur, cur_kind = [], "text"
        def emit():
            if cur:
                text = "\n\n".join(cur).strip()
                if text:
                    chunks.append(Chunk(f"{doc.id}:{len(chunks)}", doc.id, doc.source, doc.title, section, text, page, cur_kind))
        for b in blocks:
            pieces = [b.text] if b.kind in ("code", "table") and n_tokens(b.text) <= max_tokens * 1.6 else _split_long(b.text, max_tokens)
            for piece in pieces:
                if cur and n_tokens("\n\n".join(cur + [piece])) > max_tokens:
                    emit()
                    # carry the last sentence over, so an idea split at a boundary is still findable
                    tail = SENT.split(cur[-1])[-overlap_sentences:] if overlap_sentences and cur_kind == "text" else []
                    cur = [" ".join(tail)] if tail and n_tokens(" ".join(tail)) < max_tokens / 3 else []
                cur.append(piece)
                cur_kind = b.kind if len(cur) == 1 else ("text" if cur_kind != b.kind else cur_kind)
        emit()
    return chunks
