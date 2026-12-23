"""Loading files into Documents: plain text plus the structure a good chunker needs
(headings, pages), from Markdown, text, HTML, PDF and Word files."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Block:
    """A run of text with the heading path above it, and its page when the source has pages."""
    text: str
    headings: list[str] = field(default_factory=list)
    page: int | None = None
    kind: str = "text"  # text | code | table


@dataclass
class Document:
    id: str
    source: str
    title: str
    blocks: list[Block]

    @property
    def text(self) -> str:
        return "\n\n".join(b.text for b in self.blocks)


def doc_id(source: str, text: str) -> str:
    return hashlib.sha1(f"{source}\n{text}".encode()).hexdigest()[:12]


HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


def clean_md(text: str) -> str:
    """Markdown to plain words: drop images and badges, keep link text, drop emphasis marks."""
    text = re.sub(r"\[!\[[^\]]*\]\([^)]*\)\]\([^)]*\)", "", text)    # linked badges
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)                    # images
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)                # links -> their text
    text = re.sub(r"<[^>]+>", " ", text)                                   # inline html
    text = re.sub(r"(\*\*|__|`)", "", text)
    text = re.sub(r"(?<!\w)[*_](\S[^*_]*\S)[*_](?!\w)", r"\1", text)
    return re.sub(r"[ \t]+", " ", text).strip()


def table_rows(text: str) -> str:
    """A Markdown table as one readable sentence per row: 'Bench: Microbe ID; What it does: ...'.
    A table with an empty header row reads its first cell as each row's label instead."""
    cells = [[clean_md(c) for c in line.strip().strip("|").split("|")] for line in text.splitlines() if line.strip().startswith("|")]
    is_sep = lambda r: any(c.strip() for c in r) and all(re.fullmatch(r":?-+:?", c.strip()) for c in r if c.strip())
    if not cells:
        return clean_md(text)
    header = cells[0] if any(c.strip() for c in cells[0]) and not is_sep(cells[0]) else None
    body = [r for r in cells[1:] if not is_sep(r) and any(c.strip() for c in r)]
    out = []
    for r in body:
        if header:
            parts = [f"{h}: {c}" if h else c for h, c in zip(header, r) if c]
            line = "; ".join(parts)
        else:
            label, rest = r[0], [c for c in r[1:] if c]
            line = f"{label}: {'; '.join(rest)}" if label and rest else "; ".join(c for c in r if c)
        out.append(line.rstrip(".") + ".")
    return "\n".join(out)


def parse_markdown(text: str) -> list[Block]:
    blocks, path, buf, in_code, code = [], [], [], False, []

    def flush():
        para = "\n".join(buf).strip()
        if para:
            is_table = para.lstrip().startswith("|")
            text = table_rows(para) if is_table else clean_md(para)
            if text:
                blocks.append(Block(text, list(path), kind="table" if is_table else "text"))
        buf.clear()

    for line in text.splitlines():
        if line.strip().startswith("```"):
            if in_code:
                blocks.append(Block("\n".join(code), list(path), kind="code"))
                code.clear()
            else:
                flush()
            in_code = not in_code
            continue
        if in_code:
            code.append(line)
            continue
        m = HEADING.match(line)
        if m:
            flush()
            level = len(m.group(1))
            title = re.sub(r"[*_`]|!\[.*?\]\(.*?\)|\[(.*?)\]\(.*?\)", r"\1", m.group(2)).strip()
            path = path[: level - 1] + [title]
            continue
        if not line.strip():
            flush()
        else:
            buf.append(line)
    flush()
    return blocks


def parse_html(html: str) -> list[Block]:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    for t in soup(["script", "style", "nav", "footer"]):
        t.decompose()
    blocks, path = [], []
    for el in soup.find_all(["h1", "h2", "h3", "h4", "p", "li", "pre", "td"]):
        text = el.get_text(" ", strip=True)
        if not text:
            continue
        if el.name in ("h1", "h2", "h3", "h4"):
            level = int(el.name[1])
            path = path[: level - 1] + [text]
        else:
            blocks.append(Block(text, list(path), kind="code" if el.name == "pre" else "text"))
    return blocks


def parse_pdf(path: Path) -> list[Block]:
    from pypdf import PdfReader

    blocks = []
    for i, page in enumerate(PdfReader(str(path)).pages, 1):
        text = page.extract_text() or ""
        for para in re.split(r"\n\s*\n", text):
            para = re.sub(r"[ \t]+", " ", para).strip()
            if para:
                blocks.append(Block(para, [], page=i))
    return blocks


def parse_docx(path: Path) -> list[Block]:
    import docx

    blocks, heads = [], []
    for p in docx.Document(str(path)).paragraphs:
        text = p.text.strip()
        if not text:
            continue
        style = (p.style.name or "").lower()
        if style.startswith("heading"):
            level = int(re.sub(r"\D", "", style) or 1)
            heads = heads[: level - 1] + [text]
        else:
            blocks.append(Block(text, list(heads)))
    return blocks


def load(path: str | Path) -> Document:
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix in (".md", ".markdown"):
        blocks = parse_markdown(p.read_text(encoding="utf-8"))
    elif suffix in (".html", ".htm"):
        blocks = parse_html(p.read_text(encoding="utf-8"))
    elif suffix == ".pdf":
        blocks = parse_pdf(p)
    elif suffix == ".docx":
        blocks = parse_docx(p)
    elif suffix in (".txt", ".rst", ""):
        blocks = [Block(b.strip()) for b in re.split(r"\n\s*\n", p.read_text(encoding="utf-8")) if b.strip()]
    else:
        raise ValueError(f"can't read {p.name}: use .md, .txt, .html, .pdf or .docx")
    title = next((b.headings[0] for b in blocks if b.headings), p.stem.replace("-", " ").replace("_", " "))
    text = "\n".join(b.text for b in blocks)
    return Document(id=doc_id(p.name, text), source=p.name, title=title, blocks=blocks)


def from_text(text: str, source: str = "pasted", markdown: bool = True) -> Document:
    blocks = parse_markdown(text) if markdown else [Block(t) for t in re.split(r"\n\s*\n", text) if t.strip()]
    title = next((b.headings[0] for b in blocks if b.headings), source)
    return Document(id=doc_id(source, text), source=source, title=title, blocks=blocks)
