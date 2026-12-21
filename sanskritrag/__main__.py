"""Command line: python -m sanskritrag {index,ask,search,eval,serve}."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from sanskritrag.config import ROOT


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(prog="sanskritrag")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_index = sub.add_parser("index", help="index every PDF/text file in the data folder")
    p_index.add_argument("--force", action="store_true", help="re-read files even if unchanged")
    p_ask = sub.add_parser("ask", help="answer a question with citations")
    p_ask.add_argument("question")
    p_search = sub.add_parser("search", help="show the passages a question retrieves")
    p_search.add_argument("query")
    p_eval = sub.add_parser("eval", help="retrieval accuracy on the question set")
    p_eval.add_argument("--file", default=str(ROOT / "eval" / "questions.jsonl"))
    p_serve = sub.add_parser("serve", help="run the web app and API")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args(argv)

    if args.cmd == "serve":
        import uvicorn

        uvicorn.run("sanskritrag.api:app", host=args.host, port=args.port)
        return 0

    from sanskritrag.service import Engine

    engine = Engine()
    if args.cmd == "index":
        print(json.dumps(engine.rebuild(force=args.force), ensure_ascii=False, indent=2))
    elif args.cmd == "search":
        for p in engine.search(args.query)["passages"]:
            print(f"[{p['n']}] {p['source']} p.{p['page']}  score={p['score']}  {p['text'][:160]}")
    elif args.cmd == "ask":
        out = engine.ask(args.question)
        print(out["answer"], "\n")
        for p in out["passages"]:
            mark = "*" if p["n"] in out["cited"] else " "
            print(f"{mark}[{p['n']}] {p['source']} p.{p['page']}: {p['text'][:140]}")
    elif args.cmd == "eval":
        from sanskritrag.evaluate import run

        report = run(engine, Path(args.file))
        print(json.dumps(report["summary"], indent=2))
        return 0 if report["summary"]["hit@5"] >= 0.8 else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
