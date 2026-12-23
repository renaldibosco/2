"""granth ingest | ask | search | eval | serve"""
from __future__ import annotations

import argparse
import json
import os
import sys
import textwrap

from .evals import answer_metrics, load_cases, retrieval_metrics, run_ragas, table
from .index import Index
from .retrieve import snippet


def main(argv=None):
    p = argparse.ArgumentParser(prog="granth", description="RAG with hybrid search and cited answers")
    p.add_argument("--index", default=os.environ.get("GRANTH_INDEX", ".granth"), help="index folder (default .granth)")
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("ingest", help="add files or folders"); i.add_argument("paths", nargs="+")
    i.add_argument("--embedder", default=os.environ.get("GRANTH_EMBEDDER", "lsa"), choices=["lsa", "st", "openai"])
    a = sub.add_parser("ask", help="answer a question with citations"); a.add_argument("question"); a.add_argument("-k", type=int, default=5)
    s = sub.add_parser("search", help="show the passages a question retrieves"); s.add_argument("question")
    s.add_argument("--mode", default="hybrid", choices=["bm25", "dense", "hybrid"]); s.add_argument("-k", type=int, default=5)
    e = sub.add_parser("eval", help="score retrieval and answers"); e.add_argument("cases"); e.add_argument("-k", type=int, default=5)
    e.add_argument("--ragas", action="store_true", help="also run Ragas (needs ragas and an LLM)")
    v = sub.add_parser("serve", help="run the HTTP API"); v.add_argument("--port", type=int, default=8000)
    args = p.parse_args(argv)

    if args.cmd == "ingest":
        try:
            ix = Index.open(args.index)
        except FileNotFoundError:
            ix = Index(args.embedder)
        n = ix.add_paths(args.paths)
        ix.build(); ix.save(args.index)
        print(f"added {n} chunks · {len(ix.docs)} documents, {len(ix.chunks)} chunks in {args.index}")
        return
    if args.cmd == "serve":
        import uvicorn
        from .api import create_app
        uvicorn.run(create_app(folder=args.index), host="0.0.0.0", port=args.port)
        return
    try:
        ix = Index.open(args.index)
    except FileNotFoundError:
        sys.exit(f"no index in {args.index}: run `granth ingest <files>` first")
    if args.cmd == "ask":
        ans = ix.answerer().ask(args.question, k=args.k)
        print(textwrap.fill(ans.text, 100))
        for c in ans.citations:
            print(f"  [{c['n']}] {c['cite']}")
        print(f"  ({ans.mode}; {ans.supported:.0%} of sentences backed by their source)")
    elif args.cmd == "search":
        for n, h in enumerate(ix.retriever.search(args.question, k=args.k, mode=args.mode), 1):
            print(f"{n}. {h.chunk.cite()}  score {h.score:.3f}  {json.dumps(h.why)}")
            print("   " + snippet(h.chunk.text))
    elif args.cmd == "eval":
        cases = load_cases(args.cases)
        print(f"{len(cases)} questions\n\nRetrieval")
        print(table(retrieval_metrics(ix, cases, args.k)))
        am = answer_metrics(ix, cases)
        print(f"\nAnswers ({am['mode']})")
        for k in ("answer_has_expected", "supported_sentences", "refused_unanswerable", "refused_answerable"):
            print(f"  {k:24} {am[k]:.2f}")
        if args.ragas:
            print(run_ragas(ix, cases))


if __name__ == "__main__":
    main()
