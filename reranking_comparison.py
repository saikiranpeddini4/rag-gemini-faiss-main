
import csv
import statistics
from collections import defaultdict
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

BEFORE_DETAILS = BASE_DIR / "benchmark_details_before_reranking.csv"
AFTER_DETAILS = BASE_DIR / "benchmark_details_optimized_reranking.csv"

BEFORE_SUMMARY = BASE_DIR / "benchmark_results_before_reranking.csv"
AFTER_SUMMARY = BASE_DIR / "benchmark_results_optimized_reranking.csv"

REPORT_FILE = BASE_DIR / "reranking_comparison_report.md"
CSV_REPORT = BASE_DIR / "reranking_comparison.csv"


def read_csv(path):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path.name}")

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def number(row, field):
    return float(row[field])


def average(values):
    return statistics.mean(values) if values else 0.0


def median(values):
    return statistics.median(values) if values else 0.0


def compare():
    before_details = read_csv(BEFORE_DETAILS)
    after_details = read_csv(AFTER_DETAILS)

    before_summary = read_csv(BEFORE_SUMMARY)
    after_summary = read_csv(AFTER_SUMMARY)

    before_by_strategy = {
        row["strategy"]: row for row in before_summary
    }
    after_by_strategy = {
        row["strategy"]: row for row in after_summary
    }

    before_questions = {
        (row["strategy"], row["question"]): row
        for row in before_details
    }
    after_questions = {
        (row["strategy"], row["question"]): row
        for row in after_details
    }

    common_keys = sorted(
        set(before_questions) & set(after_questions)
    )

    if not common_keys:
        raise ValueError(
            "No matching strategy/question pairs were found."
        )

    changed = 0
    total = len(common_keys)

    per_strategy = defaultdict(
        lambda: {
            "total": 0,
            "changed": 0,
            "before_times": [],
            "after_times": [],
        }
    )

    for key in common_keys:
        before = before_questions[key]
        after = after_questions[key]

        before_ids = before["retrieved_chunk_ids"].strip()
        after_ids = after["retrieved_chunk_ids"].strip()

        strategy = key[0]
        stats = per_strategy[strategy]
        stats["total"] += 1

        if before_ids != after_ids:
            changed += 1
            stats["changed"] += 1

        stats["before_times"].append(
            number(before, "retrieval_ms")
        )
        stats["after_times"].append(
            number(after, "retrieval_ms")
        )

    report_lines = [
        "# Cross-Encoder Reranking: Before vs After",
        "",
        "This report compares hybrid FAISS + BM25 retrieval "
        "without reranking against the optimized version "
        "with Cross-Encoder reranking.",
        "",
        "## 1. Summary metrics",
        "",
        "| Strategy | Precision Before | Precision After | "
        "Recall Before | Recall After | MRR Before | "
        "MRR After |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    comparison_rows = []

    for strategy in sorted(
        set(before_by_strategy) & set(after_by_strategy)
    ):
        before = before_by_strategy[strategy]
        after = after_by_strategy[strategy]

        precision_before = number(
            before, "avg_precision_at_5"
        )
        precision_after = number(
            after, "avg_precision_at_5"
        )

        recall_before = number(before, "avg_recall_at_5")
        recall_after = number(after, "avg_recall_at_5")

        mrr_before = number(before, "avg_mrr_at_5")
        mrr_after = number(after, "avg_mrr_at_5")

        stats = per_strategy[strategy]

        before_times = stats["before_times"]
        after_times = stats["after_times"]

        comparison_rows.append({
            "strategy": strategy,
            "precision_before": precision_before,
            "precision_after": precision_after,
            "precision_change": precision_after - precision_before,
            "recall_before": recall_before,
            "recall_after": recall_after,
            "recall_change": recall_after - recall_before,
            "mrr_before": mrr_before,
            "mrr_after": mrr_after,
            "mrr_change": mrr_after - mrr_before,
            "avg_latency_before_ms": average(before_times),
            "avg_latency_after_ms": average(after_times),
            "median_latency_before_ms": median(before_times),
            "median_latency_after_ms": median(after_times),
            "rankings_changed": stats["changed"],
            "questions_compared": stats["total"],
        })

        report_lines.append(
            f"| {strategy} | {precision_before:.3f} | "
            f"{precision_after:.3f} | {recall_before:.3f} | "
            f"{recall_after:.3f} | {mrr_before:.3f} | "
            f"{mrr_after:.3f} |"
        )

    changed_percent = changed / total * 100

    all_before_times = [
        number(row, "retrieval_ms")
        for key, row in before_questions.items()
        if key in common_keys
    ]

    all_after_times = [
        number(row, "retrieval_ms")
        for key, row in after_questions.items()
        if key in common_keys
    ]

    report_lines.extend([
        "",
        "## 2. Ranking changes",
        "",
        f"- Questions compared: {total}",
        f"- Rankings changed: {changed}",
        f"- Percentage of rankings changed: {changed_percent:.2f}%",
        "",
        "A changed ranking means the order of retrieved chunk IDs "
        "was different. It does not automatically mean relevance "
        "improved.",
        "",
        "## 3. Retrieval latency",
        "",
        "| Measurement | Before (ms) | After (ms) |",
        "|---|---:|---:|",
        f"| Average | {average(all_before_times):.2f} | "
        f"{average(all_after_times):.2f} |",
        f"| Median | {median(all_before_times):.2f} | "
        f"{median(all_after_times):.2f} |",
        "",
        "Note: The first Cross-Encoder retrieval may include model "
        "initialization time. The median helps show typical "
        "per-question latency, while the average includes "
        "initialization overhead.",
        "",
        "## 4. Per-strategy ranking and latency details",
        "",
        "| Strategy | Changed / Total | "
        "Average Before (ms) | Average After (ms) | "
        "Median Before (ms) | Median After (ms) |",
        "|---|---:|---:|---:|---:|---:|",
    ])

    for strategy in sorted(per_strategy):
        stats = per_strategy[strategy]

        report_lines.append(
            f"| {strategy} | {stats['changed']} / {stats['total']} | "
            f"{average(stats['before_times']):.2f} | "
            f"{average(stats['after_times']):.2f} | "
            f"{median(stats['before_times']):.2f} | "
            f"{median(stats['after_times']):.2f} |"
        )

    report_lines.extend([
        "",
        "## 5. Interpretation",
        "",
        "- Precision@5 measures the precision metric used by this "
        "project's benchmark.",
        "- Recall@5 measures the fraction of expected relevant "
        "sections retrieved.",
        "- MRR@5 measures how highly the first relevant result "
        "appears in the ranking.",
        "- Ranking changes show that reranking altered retrieval "
        "order, not necessarily that every change was beneficial.",
        "- Results are preliminary because this benchmark uses "
        "a small sample document and a limited question set.",
        "",
        "## 6. Experimental conclusion",
        "",
        "Cross-Encoder reranking is implemented as an optional "
        "second-stage ranking component after hybrid retrieval. "
        "Its effectiveness should be evaluated using larger "
        "documents and manually verified relevance labels before "
        "making broad performance claims.",
        "",
    ])

    REPORT_FILE.write_text(
        "\n".join(report_lines),
        encoding="utf-8",
    )

    if comparison_rows:
        with CSV_REPORT.open(
            "w", encoding="utf-8", newline=""
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=list(comparison_rows[0].keys()),
            )
            writer.writeheader()
            writer.writerows(comparison_rows)

    print("Comparison report generated successfully.")
    print(f"Markdown report: {REPORT_FILE.name}")
    print(f"CSV report: {CSV_REPORT.name}")
    print(f"Questions compared: {total}")
    print(f"Rankings changed: {changed}/{total}")
    print(f"Changed rankings: {changed_percent:.2f}%")
    print(
        f"Average latency before: "
        f"{average(all_before_times):.2f} ms"
    )
    print(
        f"Average latency after: "
        f"{average(all_after_times):.2f} ms"
    )
    print(
        f"Median latency before: "
        f"{median(all_before_times):.2f} ms"
    )
    print(
        f"Median latency after: "
        f"{median(all_after_times):.2f} ms"
    )


if __name__ == "__main__":
    compare()
