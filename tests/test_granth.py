import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from granth.answer import Answerer
from granth.api import create_app
from granth.bm25 import BM25, tokenize
from granth.chunking import chunk_document, n_tokens
from granth.documents import from_text, load
from granth.evals import answer_metrics, load_cases, retrieval_metrics
from granth.index import Index
from granth.retrieve import rrf

HERE = Path(__file__).parent.parent / "examples"


@pytest.fixture(scope="module")
def index():
    ix = Index()
    ix.add_paths([HERE / "docs"])
    ix.build()
    return ix


def test_markdown_keeps_heading_paths_and_code_whole():
    doc = from_text("# Guide\n\nIntro text here.\n\n## Install\n\n```bash\npip install x\nx --run\n```\n\n## Use\n\nRun it daily.")
    chunks = chunk_document(doc)
    by_section = {c.section: c for c in chunks}
    assert set(by_section) == {"Guide", "Guide › Install", "Guide › Use"}
    assert by_section["Guide › Install"].kind == "code" and "x --run" in by_section["Guide › Install"].text
    assert by_section["Guide › Use"].cite() == "pasted › Guide › Use"


def test_long_paragraphs_split_at_sentences():
    para = " ".join(f"Sentence number {i} talks about primers and PCR." for i in range(80))
    chunks = chunk_document(from_text("# T\n\n" + para), max_tokens=60)
    assert len(chunks) > 5
    assert all(n_tokens(c.text) <= 90 for c in chunks)
    assert all(c.text.rstrip().endswith(".") for c in chunks)
    assert len({c.id for c in chunks}) == len(chunks)


def test_bm25_prefers_rare_matching_terms():
    b = BM25()
    b.add(["the cat sat on the mat", "a primer anneals at 60 degrees", "cats and dogs and cats"])
    top = b.top("primer anneal temperature", 3)
    assert top[0][0] == 1
    assert b.idf("primer") > b.idf("cat")
    assert tokenize("The Cats are SITTING") == ["cat", "sitting"]


def test_rrf_rewards_agreement():
    fused = rrf([["a", "b", "c"], ["b", "a", "d"]])
    assert max(fused, key=fused.get) in ("a", "b") and fused["a"] == pytest.approx(fused["b"])
    assert fused["b"] > fused["c"] > 0 and fused["d"] < fused["a"]


def test_hybrid_retrieval_finds_the_right_sections(index):
    cases = load_cases(HERE / "eval.jsonl")
    res = retrieval_metrics(index, cases)
    best = res["hybrid + rerank"]
    assert best["hit@5"] >= 0.85, res
    assert best["mrr"] >= 0.6, res
    # fusion should not be worse than the weaker single method
    assert res["hybrid"]["hit@5"] >= min(res["bm25"]["hit@5"], res["dense"]["hit@5"])


def test_answers_are_cited_and_grounded(index):
    a = index.answerer(llm=None).ask("Which region should the Supabase project be created in?")
    assert "Mumbai" in a.text
    assert a.citations and "Turn on accounts" in a.citations[0]["cite"]
    assert a.supported == 1.0


def test_refuses_when_the_documents_do_not_say(index):
    for q in ["Who won the cricket world cup final?", "What is a good recipe for sourdough bread?"]:
        a = index.answerer(llm=None).ask(q)
        assert a.refused, (q, a.text)


def test_answer_metrics_on_the_eval_set(index):
    m = answer_metrics(index, load_cases(HERE / "eval.jsonl"))
    assert m["mode"] == "extractive"
    assert m["answer_has_expected"] >= 0.7 and m["supported_sentences"] >= 0.9
    assert m["refused_unanswerable"] >= 0.66 and m["refused_answerable"] <= 0.15


def test_llm_answers_are_checked_against_their_citations(index):
    class FakeLLM:
        def complete(self, system, user):
            assert "Question:" in user and "[1]" in user and "ONLY the numbered sources" in system
            return "Create the Supabase project in the Mumbai region [1]. It also brews excellent coffee for you [2]."
    a = Answerer(index.retriever, FakeLLM()).ask("Which region should the Supabase project be created in?")
    assert a.mode == "llm" and [c["n"] for c in a.citations] == [1, 2]
    assert a.supported == 0.5  # the made-up second sentence is caught


def test_save_and_open_give_the_same_results(index, tmp_path):
    index.save(tmp_path / "ix")
    again = Index.open(tmp_path / "ix")
    q = "How do I put Koshika online for free?"
    assert [h.chunk.id for h in index.retriever.search(q)] == [h.chunk.id for h in again.retriever.search(q)]


def test_loaders(tmp_path):
    (tmp_path / "a.html").write_text("<h1>Lab</h1><p>Autoclave at 121 C for 15 minutes.</p><script>x()</script>")
    (tmp_path / "b.txt").write_text("First paragraph.\n\nSecond paragraph about agarose.")
    h, t = load(tmp_path / "a.html"), load(tmp_path / "b.txt")
    assert h.blocks[0].headings == ["Lab"] and "121" in h.text and "x()" not in h.text
    assert len(t.blocks) == 2
    docx = pytest.importorskip("docx")
    d = docx.Document(); d.add_heading("Buffers", 1); d.add_paragraph("TAE is Tris-acetate-EDTA."); d.save(tmp_path / "c.docx")
    c = load(tmp_path / "c.docx")
    assert c.blocks[0].headings == ["Buffers"] and "TAE" in c.text
    with pytest.raises(ValueError):
        load(tmp_path / "x.xyz")


def test_api(tmp_path):
    app = create_app(index=Index(), folder=str(tmp_path / "ix"))
    with TestClient(app) as c:
        assert c.post("/query", json={"question": "anything"}).status_code == 409
        r = c.post("/documents/text", json={"text": "# Gel\n\nUse 1% agarose for fragments from 500 bp to 10 kb.\n\n## Stain\n\nStain with ethidium bromide or a safer dye.", "source": "gel.md"})
        assert r.status_code == 200 and r.json()["chunks"] == 2
        assert c.post("/documents/text", json={"text": "# Gel\n\nUse 1% agarose for fragments from 500 bp to 10 kb.\n\n## Stain\n\nStain with ethidium bromide or a safer dye.", "source": "gel.md"}).json()["duplicate"]
        out = c.post("/query", json={"question": "What agarose percentage for 500 bp to 10 kb?", "k": 2}).json()
        assert "1%" in out["answer"] and out["citations"][0]["cite"].startswith("gel.md")
        assert c.post("/query", json={"question": "x", "mode": "nope"}).status_code == 422
        doc_id = c.get("/documents").json()[0]["id"]
        assert c.delete(f"/documents/{doc_id}").status_code == 200 and c.get("/health").json()["chunks"] == 0
        files = c.post("/documents", files={"file": ("notes.txt", b"PCR needs primers, dNTPs and a polymerase.")})
        assert files.status_code == 200 and files.json()["chunks"] == 1
