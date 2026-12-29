import asyncio
import csv
from collections.abc import Awaitable, Callable
from pathlib import Path

import numpy as np

from askdocs.embed import EMBED_MODEL, embed_texts_async
from askdocs.generate import answer_question_async, fetch_chunks
from askdocs.llm import call_llm_async
from askdocs.retrieve import search_bm25, search_hybrid_async, search_vector_async

JUDGE_SYSTEM_PROMPT = (
    "You are a strict faithfulness evaluator. Given Context and an Answer, "
    "determine whether every claim in the Answer is directly supported by the Context. "
    "Reply with ONLY 'yes' or 'no'."
)


def compute_retrieval_metrics(
    hits: list[tuple[str, float]], expected_doc: str
) -> tuple[float, float]:
    """Returns (recall_at_k, reciprocal_rank) for a single answerable query."""
    for rank, (chunk_id, _) in enumerate(hits, start=1):
        doc_part = chunk_id.split("#", 1)[0]
        doc_name = doc_part.split(":", 1)[1] if ":" in doc_part else doc_part
        if doc_name == expected_doc:
            return 1.0, 1.0 / rank
    return 0.0, 0.0


async def judge_faithfulness(answer: str, context: str) -> bool:
    prompt = f"Context:\n{context}\n\nAnswer:\n{answer}\n\nIs the answer supported by the context? (yes/no):"
    verdict = await call_llm_async(
        user_prompt=prompt, system_prompt=JUDGE_SYSTEM_PROMPT
    )
    return verdict.strip().lower().startswith("yes")


def _read_golden_rows(golden_path: str | Path) -> list[dict[str, str]]:
    with Path(golden_path).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _write_results(
    results_path: str | Path, detailed_rows: list[dict[str, object]]
) -> None:
    Path(results_path).parent.mkdir(parents=True, exist_ok=True)
    with Path(results_path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(detailed_rows[0].keys()))
        writer.writeheader()
        writer.writerows(detailed_rows)


async def run_eval(
    golden_path: str | Path = "evals/golden.csv",
    results_path: str | Path = "evals/results.csv",
    db_path: str | Path = "askdocs.db",
    top_k: int = 5,
    embed_fn: Callable[[list[str]], Awaitable[list[np.ndarray]]] = embed_texts_async,
    embed_model: str = EMBED_MODEL,
) -> dict[str, dict[str, float]]:
    rows = await asyncio.to_thread(_read_golden_rows, golden_path)

    metrics = {
        "bm25": {"recall": 0.0, "mrr": 0.0},
        "vector": {"recall": 0.0, "mrr": 0.0},
        "hybrid": {"recall": 0.0, "mrr": 0.0},
    }
    answerable_count = 0
    valid_citations_count = 0
    faithful_count = 0
    detailed_rows = []

    for i, row in enumerate(rows, start=1):
        question = row["question"]
        expected_doc = row["expected_doc"].strip()
        is_answerable = expected_doc != "NONE" and expected_doc != ""

        print(f"[{i}/{len(rows)}] Evaluating: {question}")

        bm25_hits = search_bm25(question, db_path=db_path, top_k=top_k)
        vec_hits = await search_vector_async(
            question,
            db_path=db_path,
            top_k=top_k,
            embed_fn=embed_fn,
            embed_model=embed_model,
        )
        hybrid_hits = await search_hybrid_async(
            question,
            db_path=db_path,
            top_k=top_k,
            embed_fn=embed_fn,
            embed_model=embed_model,
        )

        if is_answerable:
            answerable_count += 1
            for mode, mode_hits in [
                ("bm25", bm25_hits),
                ("vector", vec_hits),
                ("hybrid", hybrid_hits),
            ]:
                rec, rr = compute_retrieval_metrics(mode_hits, expected_doc)
                metrics[mode]["recall"] += rec
                metrics[mode]["mrr"] += rr

        gen = await answer_question_async(
            question,
            db_path=db_path,
            top_k=top_k,
            embed_fn=embed_fn,
            embed_model=embed_model,
        )

        # Check citation validity & abstain behavior
        if is_answerable:
            citations_ok = len(gen.citations) > 0 and all(
                cid in gen.retrieved_ids for cid in gen.citations
            )
            chunk_map = fetch_chunks(gen.citations, db_path=db_path)
            cited_text = "\n\n".join(chunk_map.values())
            faithful = (
                await judge_faithfulness(gen.answer, cited_text)
                if cited_text
                else False
            )
        else:
            citations_ok = len(gen.citations) == 0 and "not found" in gen.answer.lower()
            faithful = citations_ok

        if citations_ok:
            valid_citations_count += 1
        if faithful:
            faithful_count += 1

        detailed_rows.append(
            {
                "question": question,
                "expected_doc": expected_doc,
                "bm25_top1": bm25_hits[0][0] if bm25_hits else "",
                "vector_top1": vec_hits[0][0] if vec_hits else "",
                "hybrid_top1": hybrid_hits[0][0] if hybrid_hits else "",
                "answer": gen.answer,
                "citations": ";".join(gen.citations),
                "citations_valid": citations_ok,
                "faithful": faithful,
            }
        )

    total = len(rows)
    for mode_metrics in metrics.values():
        mode_metrics["recall"] /= max(answerable_count, 1)
        mode_metrics["mrr"] /= max(answerable_count, 1)

    metrics["generation"] = {
        "citation_validity": valid_citations_count / max(total, 1),
        "faithfulness": faithful_count / max(total, 1),
    }

    await asyncio.to_thread(_write_results, results_path, detailed_rows)

    print(
        f"\n=== Retrieval Comparison (k={top_k}, n={answerable_count} answerable) ==="
    )
    print(f"{'Mode':<10} {'Recall@' + str(top_k):<12} {'MRR':<10}")
    for mode in ["bm25", "vector", "hybrid"]:
        print(
            f"{mode:<10} {metrics[mode]['recall']:<12.3f} {metrics[mode]['mrr']:<10.3f}"
        )
    print(f"\n=== Generation Quality (n={total} total) ===")
    print(f"Citation Validity: {metrics['generation']['citation_validity']:.3f}")
    print(f"Faithfulness:      {metrics['generation']['faithfulness']:.3f}")

    return metrics
