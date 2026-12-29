import argparse
import asyncio

from askdocs.eval import run_eval
from askdocs.generate import answer_question_async
from askdocs.ingest import ingest_folder_async


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="askdocs",
        description="Ask questions over local Markdown/text docs with hybrid RAG.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # askdocs ingest <folder>
    ingest_p = subparsers.add_parser("ingest", help="Chunk and embed documents")
    ingest_p.add_argument("folder", nargs="?", default="docs", help="Folder to ingest")
    ingest_p.add_argument("--db", default="askdocs.db", help="SQLite database path")

    # askdocs ask "<question>"
    ask_p = subparsers.add_parser("ask", help="Ask a question over ingested docs")
    ask_p.add_argument("question", help="Question to answer")
    ask_p.add_argument("--db", default="askdocs.db", help="SQLite database path")
    ask_p.add_argument(
        "--top-k", type=int, default=5, help="Number of chunks to retrieve"
    )

    # askdocs eval
    eval_p = subparsers.add_parser("eval", help="Run retrieval and generation evals")
    eval_p.add_argument("--golden", default="evals/golden.csv", help="Golden CSV path")
    eval_p.add_argument("--out", default="evals/results.csv", help="Output results CSV")
    eval_p.add_argument("--db", default="askdocs.db", help="SQLite database path")

    args = parser.parse_args()

    if args.command == "ingest":
        count = asyncio.run(ingest_folder_async(folder=args.folder, db_path=args.db))
        print(f"Ingested {count} chunks into {args.db}")
    elif args.command == "ask":
        result = asyncio.run(
            answer_question_async(args.question, db_path=args.db, top_k=args.top_k)
        )
        print(f"\nAnswer:\n{result.answer}\n")
        print(
            f"Citations: {', '.join(result.citations) if result.citations else 'None'}"
        )
    elif args.command == "eval":
        asyncio.run(
            run_eval(golden_path=args.golden, results_path=args.out, db_path=args.db)
        )


if __name__ == "__main__":
    main()
