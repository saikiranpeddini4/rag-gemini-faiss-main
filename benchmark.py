
"""Benchmark five chunking strategies using the existing hybrid RAG retriever.

Metrics:
- Keyword Coverage Hit@5: custom expected-term coverage proxy.
- Section Precision@5: fraction of retrieved chunks matching a relevant section.
- Section Recall@5: fraction of expected relevant sections retrieved.
- Section MRR@5: reciprocal rank of the first relevant retrieved chunk.

Note:
Section-based metrics are approximate. They use text markers rather than
manually annotated chunk-level relevance judgments.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import tempfile
import time

from dataclasses import replace
from pathlib import Path

from rag.config import Settings, BASE_DIR
from rag.gemini_client import GeminiClient
from rag.pipeline import IngestionPipeline
from rag.retrieval import CrossEncoderReranker, HybridRetriever
from rag.store import VectorStore


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

STRATEGIES = [
    "fixed",
    "recursive",
    "token",
    "markdown",
    "semantic",
]

TOP_K = 5

SUMMARY_FIELDS = [
    "strategy",
    "chunks",
    "avg_chunk_chars",
    "min_chunk_chars",
    "max_chunk_chars",
    "ingestion_seconds",
    "avg_retrieval_ms",
    "keyword_hits",
    "questions",
    "keyword_hit_at_5_percent",
    "avg_precision_at_5",
    "avg_recall_at_5",
    "avg_mrr_at_5",
]

DETAIL_FIELDS = [
    "strategy",
    "question",
    "expected_terms",
    "relevant_sections",
    "keyword_hit",
    "precision_at_5",
    "recall_at_5",
    "mrr_at_5",
    "relevant_sections_retrieved",
    "retrieval_ms",
    "retrieved_chunk_ids",
]


# ---------------------------------------------------------------------------
# Section markers for the sample RAG overview document
# ---------------------------------------------------------------------------

SECTION_MARKERS = {
    "introduction": [
        "retrieval-augmented generation overview",
        "retrieval-augmented generation, or rag",
        "external knowledge source",
        "reduces hallucinations",
        "relevant passages",
    ],
    "chunking": [
        "chunking strategies",
        "fixed-size chunking",
        "semantic chunking",
        "breakpoint",
        "topic has probably changed",
    ],
    "faiss": [
        "vector search with faiss",
        "faiss is a library",
        "flat inner-product index",
        "approximate indexes",
        "dense vectors",
    ],
    "hybrid": [
        "hybrid retrieval",
        "bm25 is a classic",
        "reciprocal rank fusion",
        "keyword-ranking function",
        "dense embeddings",
    ],
    "evaluation": [
        "evaluation",
        "retrieval quality is measured",
        "mean reciprocal rank",
        "faithfulness to the retrieved context",
        "answer quality",
    ],
}


# ---------------------------------------------------------------------------
# Text utilities
# ---------------------------------------------------------------------------

def tokenize(text: str) -> set[str]:
    """Convert text into a set of lowercase word tokens."""
    return set(re.findall(r"\w+", text.lower()))


def is_hit(hits, expected_terms: list[str]) -> bool:
    """Check whether a retrieved chunk covers at least 60% of expected terms.

    This is a custom keyword-coverage proxy, not a standard IR Hit@5 metric.
    """
    expected = set()

    for term in expected_terms:
        expected.update(tokenize(term))

    if not expected:
        return False

    for hit in hits:
        chunk_words = tokenize(hit.chunk.text)
        matched = expected.intersection(chunk_words)

        if len(matched) / len(expected) >= 0.60:
            return True

    return False


def detect_sections(text: str) -> set[str]:
    """Identify source sections represented by a retrieved chunk."""
    normalized = text.lower()
    sections = set()

    for section, markers in SECTION_MARKERS.items():
        if any(marker in normalized for marker in markers):
            sections.add(section)

    return sections


def evaluate_retrieval(
    hits,
    relevant_sections: list[str],
) -> dict:
    """Calculate section-based Precision@5, Recall@5 and MRR@5.

    A retrieved chunk is considered relevant if it contains a marker
    associated with at least one expected section.

    Recall measures how many distinct expected sections were retrieved.
    """
    relevant = set(relevant_sections)

    if not relevant:
        raise ValueError(
            "At least one relevant section is required."
        )

    retrieved_sections = [
        detect_sections(hit.chunk.text)
        for hit in hits
    ]

    relevant_ranks = [
        rank
        for rank, sections in enumerate(retrieved_sections, start=1)
        if sections.intersection(relevant)
    ]

    relevant_retrieved = set()

    for sections in retrieved_sections:
        relevant_retrieved.update(
            sections.intersection(relevant)
        )

    precision = len(relevant_ranks) / TOP_K

    recall = (
        len(relevant_retrieved) / len(relevant)
    )

    mrr = (
        1.0 / relevant_ranks[0]
        if relevant_ranks else 0.0
    )

    return {
        "precision_at_5": round(precision, 4),
        "recall_at_5": round(recall, 4),
        "mrr_at_5": round(mrr, 4),
        "relevant_sections_retrieved": "; ".join(
            sorted(relevant_retrieved)
        ),
    }


# ---------------------------------------------------------------------------
# Question loading and validation
# ---------------------------------------------------------------------------

def load_questions(path: Path) -> list[dict]:
    """Load and validate benchmark questions from JSON."""
    with open(path, "r", encoding="utf-8") as file:
        questions = json.load(file)

    if not isinstance(questions, list) or not questions:
        raise ValueError(
            "Benchmark questions must be a non-empty JSON list."
        )

    for index, item in enumerate(questions, start=1):
        if not isinstance(item, dict):
            raise ValueError(
                f"Question {index} must be a JSON object."
            )

        question = item.get("question")

        if not isinstance(question, str) or not question.strip():
            raise ValueError(
                f"Question {index} needs a non-empty question."
            )

        terms = item.get("expected_terms")

        if not isinstance(terms, list) or not terms:
            raise ValueError(
                f"Question {index} needs a non-empty expected_terms list."
            )

        if not all(
            isinstance(term, str) and term.strip()
            for term in terms
        ):
            raise ValueError(
                f"Question {index} has invalid expected_terms."
            )

        sections = item.get("relevant_sections")

        if not isinstance(sections, list) or not sections:
            raise ValueError(
                f"Question {index} needs non-empty relevant_sections."
            )

        if not all(
            isinstance(section, str)
            for section in sections
        ):
            raise ValueError(
                f"Question {index} has invalid relevant_sections."
            )

        unknown = set(sections) - set(SECTION_MARKERS)

        if unknown:
            raise ValueError(
                f"Question {index} contains unknown sections: "
                f"{sorted(unknown)}"
            )

    return questions


# ---------------------------------------------------------------------------
# CSV utilities
# ---------------------------------------------------------------------------

def write_csv(
    path: Path,
    fieldnames: list[str],
    rows: list[dict],
) -> None:
    """Write benchmark results to a CSV file."""
    with open(
        path,
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# Benchmark execution
# ---------------------------------------------------------------------------

def run_benchmark(
    document: Path,
    questions: list[dict],
    base_settings: Settings,
    output_dir: Path,
) -> tuple[list[dict], list[dict]]:
    """Run all five chunking strategies and compare their results."""

    client = GeminiClient(base_settings)

    # Create one shared Cross-Encoder wrapper for all strategies.
    # Its model is loaded lazily on the first reranking request.
    # This avoids loading the same model five separate times.
    shared_reranker = None

    if base_settings.reranker_enabled:
        shared_reranker = CrossEncoderReranker(
            base_settings.reranker_model
        )

    summary_rows = []
    detail_rows = []

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    for strategy in STRATEGIES:

        print("\n" + "=" * 65)
        print(f"Benchmarking: {strategy.upper()}")
        print("=" * 65)

        # Use a separate temporary index for each strategy.
        # The actual project knowledge base remains untouched.
        with tempfile.TemporaryDirectory(
            prefix=f"rag_benchmark_{strategy}_"
        ) as temporary_directory:

            settings = replace(
                base_settings,
                data_dir=Path(temporary_directory),
                chunking_strategy=strategy,
                top_k=TOP_K,
            )

            store = VectorStore(
                settings.index_dir,
                settings.embed_dim,
            )

            try:
                pipeline = IngestionPipeline(
                    store,
                    client,
                    settings,
                )

                # ---------------------- ingestion ----------------------

                start_time = time.perf_counter()

                result = pipeline.ingest_path(
                    document,
                    name=document.name,
                    force=True,
                )

                ingestion_seconds = (
                    time.perf_counter() - start_time
                )

                if result.status != "ingested":
                    raise RuntimeError(
                        f"{strategy} ingestion failed: "
                        f"{result.status}"
                    )

                print(
                    f"Chunks created: {result.n_chunks}"
                )

                print(
                    f"Ingestion time: "
                    f"{ingestion_seconds:.3f} seconds"
                )

                # ---------------------- chunk statistics ----------------------

                texts = [
                    text
                    for _, text in store.all_texts()
                ]

                chunk_lengths = [
                    len(text)
                    for text in texts
                ]

                if chunk_lengths:
                    average_chunk_chars = (
                        sum(chunk_lengths) / len(chunk_lengths)
                    )

                    minimum_chunk_chars = min(chunk_lengths)
                    maximum_chunk_chars = max(chunk_lengths)

                else:
                    average_chunk_chars = 0
                    minimum_chunk_chars = 0
                    maximum_chunk_chars = 0

                # ---------------------- retrieval ----------------------

                retriever = HybridRetriever(
                    store,
                    client,
                    settings,
                    reranker=shared_reranker,
                )

                keyword_hits = 0

                precisions = []
                recalls = []
                reciprocal_ranks = []
                retrieval_times = []

                for question_data in questions:

                    question = question_data["question"]

                    expected_terms = question_data[
                        "expected_terms"
                    ]

                    relevant_sections = question_data[
                        "relevant_sections"
                    ]

                    start_time = time.perf_counter()

                    hits = retriever.retrieve(
                        question,
                        top_k=TOP_K,
                        alpha=settings.alpha,
                        fusion=settings.fusion,
                    )

                    retrieval_ms = (
                        time.perf_counter() - start_time
                    ) * 1000

                    retrieval_times.append(retrieval_ms)

                    # Keyword coverage proxy
                    keyword_hit = is_hit(
                        hits,
                        expected_terms,
                    )

                    if keyword_hit:
                        keyword_hits += 1

                    # Section-based retrieval metrics
                    metrics = evaluate_retrieval(
                        hits,
                        relevant_sections,
                    )

                    precisions.append(
                        metrics["precision_at_5"]
                    )

                    recalls.append(
                        metrics["recall_at_5"]
                    )

                    reciprocal_ranks.append(
                        metrics["mrr_at_5"]
                    )

                    retrieved_ids = [
                        hit.chunk.chunk_idx
                        for hit in hits
                    ]

                    detail_rows.append({
                        "strategy": strategy,
                        "question": question,
                        "expected_terms": "; ".join(
                            expected_terms
                        ),
                        "relevant_sections": "; ".join(
                            relevant_sections
                        ),
                        "keyword_hit": int(keyword_hit),
                        "precision_at_5": metrics[
                            "precision_at_5"
                        ],
                        "recall_at_5": metrics[
                            "recall_at_5"
                        ],
                        "mrr_at_5": metrics[
                            "mrr_at_5"
                        ],
                        "relevant_sections_retrieved": metrics[
                            "relevant_sections_retrieved"
                        ],
                        "retrieval_ms": round(
                            retrieval_ms,
                            2,
                        ),
                        "retrieved_chunk_ids": "; ".join(
                            map(str, retrieved_ids)
                        ),
                    })

                    print(
                        f"  Question: {question[:65]}"
                    )

                    print(
                        f"    Keyword hit: "
                        f"{'YES' if keyword_hit else 'NO'}"
                    )

                    print(
                        f"    Precision@5: "
                        f"{metrics['precision_at_5']:.2f} | "
                        f"Recall@5: "
                        f"{metrics['recall_at_5']:.2f} | "
                        f"MRR@5: "
                        f"{metrics['mrr_at_5']:.2f}"
                    )

                # ---------------------- aggregate results ----------------------

                total_questions = len(questions)

                keyword_hit_rate = (
                    keyword_hits / total_questions
                    if total_questions else 0.0
                )

                average_retrieval_ms = (
                    sum(retrieval_times) / len(retrieval_times)
                    if retrieval_times else 0.0
                )

                average_precision = (
                    sum(precisions) / len(precisions)
                    if precisions else 0.0
                )

                average_recall = (
                    sum(recalls) / len(recalls)
                    if recalls else 0.0
                )

                average_mrr = (
                    sum(reciprocal_ranks) /
                    len(reciprocal_ranks)
                    if reciprocal_ranks else 0.0
                )

                summary_rows.append({
                    "strategy": strategy,
                    "chunks": len(chunk_lengths),
                    "avg_chunk_chars": round(
                        average_chunk_chars,
                        2,
                    ),
                    "min_chunk_chars": minimum_chunk_chars,
                    "max_chunk_chars": maximum_chunk_chars,
                    "ingestion_seconds": round(
                        ingestion_seconds,
                        3,
                    ),
                    "avg_retrieval_ms": round(
                        average_retrieval_ms,
                        2,
                    ),
                    "keyword_hits": keyword_hits,
                    "questions": total_questions,
                    "keyword_hit_at_5_percent": round(
                        keyword_hit_rate * 100,
                        2,
                    ),
                    "avg_precision_at_5": round(
                        average_precision,
                        4,
                    ),
                    "avg_recall_at_5": round(
                        average_recall,
                        4,
                    ),
                    "avg_mrr_at_5": round(
                        average_mrr,
                        4,
                    ),
                })

                print("\nStrategy summary:")
                print(
                    f"  Keyword Coverage Hit@5: "
                    f"{keyword_hit_rate * 100:.2f}%"
                )
                print(
                    f"  Average Precision@5: "
                    f"{average_precision:.4f}"
                )
                print(
                    f"  Average Recall@5: "
                    f"{average_recall:.4f}"
                )
                print(
                    f"  Average MRR@5: "
                    f"{average_mrr:.4f}"
                )

            finally:
                store.close()

    # -----------------------------------------------------------------------
    # Save CSV reports
    # -----------------------------------------------------------------------

    summary_path = output_dir / "benchmark_results.csv"
    details_path = output_dir / "benchmark_details.csv"

    write_csv(
        summary_path,
        SUMMARY_FIELDS,
        summary_rows,
    )

    write_csv(
        details_path,
        DETAIL_FIELDS,
        detail_rows,
    )

    print("\n" + "=" * 65)
    print("BENCHMARK COMPLETED")
    print("=" * 65)

    print(f"\nSummary CSV: {summary_path}")
    print(f"Details CSV: {details_path}")

    # -----------------------------------------------------------------------
    # Compare strategies
    # -----------------------------------------------------------------------

    if summary_rows:

        highest_keyword_rate = max(
            row["keyword_hit_at_5_percent"]
            for row in summary_rows
        )

        winners = [
            row["strategy"]
            for row in summary_rows
            if row["keyword_hit_at_5_percent"]
            == highest_keyword_rate
        ]

        print("\nKeyword Coverage Hit@5 comparison:")

        for row in summary_rows:
            print(
                f"  {row['strategy']:10} "
                f"{row['keyword_hit_at_5_percent']:6.2f}%"
            )

        if len(winners) == 1:
            print(
                f"\nHighest Keyword Coverage Hit@5: "
                f"{winners[0]} "
                f"({highest_keyword_rate:.2f}%)"
            )
        else:
            print(
                f"\nTie for highest Keyword Coverage Hit@5: "
                f"{', '.join(winners)} "
                f"({highest_keyword_rate:.2f}%)"
            )

    return summary_rows, detail_rows


# ---------------------------------------------------------------------------
# Command-line entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compare five RAG chunking strategies "
            "using hybrid FAISS + BM25 retrieval."
        )
    )

    parser.add_argument(
        "--file",
        required=True,
        help="Path to the document to benchmark.",
    )

    parser.add_argument(
        "--questions",
        default=str(
            BASE_DIR / "benchmark_questions.json"
        ),
        help="Path to the benchmark questions JSON file.",
    )

    args = parser.parse_args()

    document = Path(args.file)
    questions_path = Path(args.questions)

    if not document.is_file():
        raise FileNotFoundError(
            f"Benchmark document not found: {document}"
        )

    if not questions_path.is_file():
        raise FileNotFoundError(
            f"Questions file not found: {questions_path}"
        )

    print("Loading benchmark questions...")

    questions = load_questions(
        questions_path
    )

    print(
        f"Loaded {len(questions)} benchmark questions."
    )

    print(
        f"Document: {document.name}"
    )

    settings = Settings.from_env()

    retrieval_mode = (
        "Hybrid FAISS + BM25 + Cross-Encoder reranking"
        if settings.reranker_enabled
        else "Hybrid FAISS + BM25"
    )

    print(
        f"Retrieval: {retrieval_mode}, top-{TOP_K}"
    )

    run_benchmark(
        document=document,
        questions=questions,
        base_settings=settings,
        output_dir=BASE_DIR,
    )


if __name__ == "__main__":
    main()
