"""Command-line interface.

    python app.py ingest docs/                    # build the index
    python app.py ask "How do I home the axes?"   # one question
    python app.py chat --backend claude           # interactive chat
"""
import argparse
import sys
from pathlib import Path

from rag_agent import BM25Index, load_documents, make_backend

INDEX_PATH = Path(".rag_index.json")


def load_index() -> BM25Index:
    if not INDEX_PATH.exists():
        sys.exit("No index yet - run:  python app.py ingest docs/")
    return BM25Index.load(INDEX_PATH)


def main() -> None:
    p = argparse.ArgumentParser(description="RAG agent over your documents")
    sub = p.add_subparsers(dest="cmd", required=True)

    ing = sub.add_parser("ingest", help="index a folder of .txt/.md/.pdf files")
    ing.add_argument("folder")
    ing.add_argument("--chunk-size", type=int, default=120)
    ing.add_argument("--overlap", type=int, default=30)

    for name in ("ask", "chat"):
        sp = sub.add_parser(name)
        sp.add_argument("--backend", choices=["claude", "ollama", "offline"], default="offline")
        sp.add_argument("--model", default=None)
        sp.add_argument("--quiet", action="store_true", help="hide retrieval trace")
        if name == "ask":
            sp.add_argument("question")

    args = p.parse_args()

    if args.cmd == "ingest":
        chunks = load_documents(args.folder, args.chunk_size, args.overlap)
        BM25Index(chunks).save(INDEX_PATH)
        files = len({c.source for c in chunks})
        print(f"Indexed {len(chunks)} chunks from {files} files -> {INDEX_PATH}")
        return

    bot = make_backend(args.backend, load_index(), args.model)
    trace = None if args.quiet else (lambda s: print(f"  · {s}"))

    if args.cmd == "ask":
        print(bot.ask(args.question, trace))
        return

    print(f"Chatting with the '{args.backend}' backend. Type /reset to clear history, /quit to exit.")
    while True:
        try:
            q = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q in {"/quit", "/exit"}:
            break
        if q == "/reset":
            bot.reset()
            print("History cleared.")
            continue
        if q:
            print(f"bot> {bot.ask(q, trace)}")


if __name__ == "__main__":
    main()
