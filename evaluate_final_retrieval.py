"""Evaluate the four retrieval systems on the manually reviewed 40-query pool.

Run from the project root:
    python evaluate_final_retrieval.py

Inputs expected under data/evaluation/:
    final_annotation_sheet_ai_judged.csv
    final_pool_key.jsonl
    final_bm25_results.jsonl
    final_dense_results.jsonl
    final_hybrid_results.jsonl
    final_reranked_results.jsonl

Outputs are written under data/evaluation/.
"""

from __future__ import annotations

import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
EVAL_DIR = BASE_DIR / "data" / "evaluation"

ANNOTATION_FILE = EVAL_DIR / "final_annotation_sheet_ai_judged.csv"
POOL_KEY_FILE = EVAL_DIR / "final_pool_key.jsonl"

RESULT_FILES = {
    "BM25": EVAL_DIR / "final_bm25_results.jsonl",
    "Dense HNSW": EVAL_DIR / "final_dense_results.jsonl",
    "Hybrid RRF": EVAL_DIR / "final_hybrid_results.jsonl",
    "Hybrid RRF + Reranker": EVAL_DIR / "final_reranked_results.jsonl",
}

EXPECTED_QUERY_COUNT = 40
EXPECTED_ANNOTATION_PAIRS = 548
TOP_K = 5
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 20261227

# Names used inside final_pool_key.jsonl.
KEY_SYSTEM_NAMES = {
    "BM25": "bm25",
    "Dense HNSW": "dense_hnsw",
    "Hybrid RRF": "hybrid_rrf",
    "Hybrid RRF + Reranker": "hybrid_rrf_reranker",
}

OUTPUT_BY_QUERY = EVAL_DIR / "final_metrics_by_query.csv"
OUTPUT_SUMMARY = EVAL_DIR / "final_metrics_summary.csv"
OUTPUT_BY_TYPE = EVAL_DIR / "final_metrics_by_query_type.csv"
OUTPUT_BOOTSTRAP = EVAL_DIR / "final_paired_bootstrap_comparisons.csv"
OUTPUT_REPORT = EVAL_DIR / "final_metrics_report.json"


# ============================================================
# 2. FILE READERS AND BASIC VALIDATION
# ============================================================

def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path.name}, line {line_number}: {exc}"
                ) from exc
            if not isinstance(item, dict):
                raise ValueError(
                    f"Expected a JSON object in {path.name}, line {line_number}."
                )
            records.append(item)
    return records


def load_annotations() -> dict[tuple[str, str], dict[str, Any]]:
    if not ANNOTATION_FILE.exists():
        raise FileNotFoundError(
            f"Annotation file not found: {ANNOTATION_FILE}\n"
            "Save the reviewed CSV using the exact filename shown above."
        )

    annotations: dict[tuple[str, str], dict[str, Any]] = {}
    query_types: dict[str, str] = {}

    with ANNOTATION_FILE.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required_columns = {
            "candidate_id", "query_id", "query_type", "relevance_grade"
        }
        missing = required_columns - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Annotation CSV is missing columns: {sorted(missing)}")

        for line_number, row in enumerate(reader, start=2):
            query_id = str(row["query_id"]).strip()
            candidate_id = str(row["candidate_id"]).strip()
            query_type = str(row["query_type"]).strip()
            raw_grade = str(row["relevance_grade"]).strip()

            if not query_id or not candidate_id or not query_type:
                raise ValueError(
                    f"Missing query/candidate/type at CSV line {line_number}."
                )
            if raw_grade not in {"0", "1", "2"}:
                raise ValueError(
                    f"Invalid or blank relevance grade {raw_grade!r} "
                    f"at CSV line {line_number}; expected 0, 1, or 2."
                )

            pair = (query_id, candidate_id)
            if pair in annotations:
                raise ValueError(f"Duplicate annotation pair: {pair}")

            if query_id in query_types and query_types[query_id] != query_type:
                raise ValueError(f"Inconsistent query_type for {query_id}.")
            query_types[query_id] = query_type

            annotations[pair] = {
                "grade": int(raw_grade),
                "query_type": query_type,
            }

    if len(annotations) != EXPECTED_ANNOTATION_PAIRS:
        raise ValueError(
            f"Expected {EXPECTED_ANNOTATION_PAIRS} annotation pairs, "
            f"found {len(annotations)}."
        )
    if len(query_types) != EXPECTED_QUERY_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_QUERY_COUNT} queries, found {len(query_types)}."
        )

    return annotations


def load_pool_key() -> dict[tuple[str, str], dict[str, Any]]:
    records = read_jsonl(POOL_KEY_FILE)
    key: dict[tuple[str, str], dict[str, Any]] = {}

    for record in records:
        query_id = str(record.get("query_id", "")).strip()
        candidate_id = str(record.get("candidate_id", "")).strip()
        arxiv_id = str(record.get("arxiv_id", "")).strip()
        sources = record.get("sources")

        if not query_id or not candidate_id or not arxiv_id:
            raise ValueError(f"Invalid pool-key record: {record}")
        if not isinstance(sources, dict):
            raise ValueError(f"Missing sources mapping for {query_id}/{candidate_id}.")

        pair = (query_id, candidate_id)
        if pair in key:
            raise ValueError(f"Duplicate pool-key pair: {pair}")
        key[pair] = {"arxiv_id": arxiv_id, "sources": sources}

    if len(key) != EXPECTED_ANNOTATION_PAIRS:
        raise ValueError(
            f"Expected {EXPECTED_ANNOTATION_PAIRS} pool-key pairs, found {len(key)}."
        )
    return key


def load_result_ranks() -> dict[str, dict[str, dict[str, int]]]:
    """Return system -> query_id -> arxiv_id -> rank."""
    all_ranks: dict[str, dict[str, dict[str, int]]] = {}

    for display_name, path in RESULT_FILES.items():
        records = read_jsonl(path)
        by_query: dict[str, dict[str, int]] = {}

        for record in records:
            query_id = str(record.get("query_id", "")).strip()
            if not query_id or query_id in by_query:
                raise ValueError(
                    f"Missing or duplicate query_id in {path.name}: {query_id!r}"
                )
            results = record.get("results")
            if not isinstance(results, list):
                raise ValueError(f"Missing results list for {query_id} in {path.name}.")

            ranks: dict[str, int] = {}
            for item in results:
                arxiv_id = str(item.get("arxiv_id", "")).strip()
                raw_rank = item.get("rerank_rank", item.get("rank"))
                if not arxiv_id or raw_rank is None:
                    raise ValueError(
                        f"Invalid result item in {path.name}, query {query_id}: {item}"
                    )
                rank = int(raw_rank)
                if arxiv_id in ranks:
                    raise ValueError(
                        f"Duplicate paper {arxiv_id} in {display_name}/{query_id}."
                    )
                ranks[arxiv_id] = rank
            by_query[query_id] = ranks

        if len(by_query) != EXPECTED_QUERY_COUNT:
            raise ValueError(
                f"Expected {EXPECTED_QUERY_COUNT} queries in {path.name}; "
                f"found {len(by_query)}."
            )
        all_ranks[display_name] = by_query

    return all_ranks


# ============================================================
# 3. CROSS-CHECK ANNOTATIONS, PRIVATE KEY, AND RESULT FILES
# ============================================================

def validate_inputs(
    annotations: dict[tuple[str, str], dict[str, Any]],
    pool_key: dict[tuple[str, str], dict[str, Any]],
    result_ranks: dict[str, dict[str, dict[str, int]]],
) -> list[str]:
    if set(annotations) != set(pool_key):
        missing_key = sorted(set(annotations) - set(pool_key))[:5]
        missing_annotation = sorted(set(pool_key) - set(annotations))[:5]
        raise ValueError(
            "Annotation CSV and private pool key do not contain the same pairs. "
            f"Missing from key: {missing_key}; missing from CSV: {missing_annotation}"
        )

    query_ids = sorted({query_id for query_id, _ in annotations})
    if len(query_ids) != EXPECTED_QUERY_COUNT:
        raise ValueError("Unexpected query count after loading annotations.")

    for display_name, key_name in KEY_SYSTEM_NAMES.items():
        ranks_by_query = result_ranks[display_name]
        if set(ranks_by_query) != set(query_ids):
            raise ValueError(f"Query IDs do not match in result file for {display_name}.")

        appearances_per_query: Counter[str] = Counter()
        for (query_id, candidate_id), key_record in pool_key.items():
            source_rank = key_record["sources"].get(key_name)
            if source_rank is None:
                continue
            source_rank = int(source_rank)
            if not 1 <= source_rank <= TOP_K:
                raise ValueError(
                    f"Unexpected {display_name} pool rank {source_rank} "
                    f"for {query_id}/{candidate_id}; expected 1-{TOP_K}."
                )

            arxiv_id = key_record["arxiv_id"]
            actual_rank = ranks_by_query[query_id].get(arxiv_id)
            if actual_rank != source_rank:
                raise ValueError(
                    f"Pool-key rank mismatch for {display_name}, "
                    f"{query_id}/{candidate_id}/{arxiv_id}: "
                    f"key={source_rank}, results file={actual_rank}."
                )
            appearances_per_query[query_id] += 1

        bad = {
            query_id: count
            for query_id, count in appearances_per_query.items()
            if count != TOP_K
        }
        if bad:
            raise ValueError(
                f"Expected exactly {TOP_K} pooled candidates from {display_name} "
                f"for every query. Mismatches: {bad}"
            )

    return query_ids


# ============================================================
# 4. METRIC CALCULATIONS
# ============================================================

def dcg_at_k(grades: list[int], k: int) -> float:
    """DCG with gain=2^grade-1 and log2(rank+1) discount."""
    total = 0.0
    for rank, grade in enumerate(grades[:k], start=1):
        gain = (2 ** grade) - 1
        total += gain / math.log2(rank + 1)
    return total


def calculate_query_metrics(
    query_id: str,
    query_type: str,
    annotations: dict[tuple[str, str], dict[str, Any]],
    pool_key: dict[tuple[str, str], dict[str, Any]],
) -> dict[str, dict[str, float | int]]:
    query_pairs = [pair for pair in annotations if pair[0] == query_id]
    grades_by_candidate = {
        candidate_id: annotations[(query_id, candidate_id)]["grade"]
        for _, candidate_id in query_pairs
    }

    total_relevant = sum(grade > 0 for grade in grades_by_candidate.values())
    if total_relevant == 0:
        raise ValueError(f"No judged relevant candidates for {query_id}.")

    ideal_grades = sorted(grades_by_candidate.values(), reverse=True)
    ideal_dcg = dcg_at_k(ideal_grades, TOP_K)
    if ideal_dcg <= 0:
        raise ValueError(f"IDCG@{TOP_K} is zero for {query_id}.")

    metrics: dict[str, dict[str, float | int]] = {}

    for display_name, key_name in KEY_SYSTEM_NAMES.items():
        ranked_items: list[tuple[int, int]] = []

        for (pair_query_id, candidate_id), key_record in pool_key.items():
            if pair_query_id != query_id:
                continue
            rank = key_record["sources"].get(key_name)
            if rank is not None:
                ranked_items.append((int(rank), grades_by_candidate[candidate_id]))

        ranked_items.sort(key=lambda item: item[0])
        if len(ranked_items) != TOP_K:
            raise ValueError(
                f"{display_name}/{query_id} has {len(ranked_items)} pooled results, "
                f"expected {TOP_K}."
            )

        top_grades = [grade for _, grade in ranked_items]
        relevant_hits = sum(grade > 0 for grade in top_grades)

        reciprocal_rank = 0.0
        for rank, grade in ranked_items:
            if grade > 0:
                reciprocal_rank = 1.0 / rank
                break

        recall = relevant_hits / total_relevant
        ndcg = dcg_at_k(top_grades, TOP_K) / ideal_dcg

        metrics[display_name] = {
            "judged_relevant_in_pool": total_relevant,
            "relevant_hits_at_5": relevant_hits,
            "recall_at_5": recall,
            "mrr_at_5": reciprocal_rank,
            "ndcg_at_5": ndcg,
        }

    return metrics


# ============================================================
# 5. BOOTSTRAP CONFIDENCE INTERVALS FOR PAIRED DIFFERENCES
# ============================================================

def percentile(sorted_values: list[float], p: float) -> float:
    """Linearly interpolated percentile; p must be between 0 and 1."""
    if not sorted_values:
        raise ValueError("Cannot calculate percentile of an empty list.")
    position = (len(sorted_values) - 1) * p
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    fraction = position - lower
    return sorted_values[lower] * (1 - fraction) + sorted_values[upper] * fraction


def paired_bootstrap_comparisons(
    per_query_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    systems = list(KEY_SYSTEM_NAMES)
    metric_names = ["recall_at_5", "mrr_at_5", "ndcg_at_5"]
    query_ids = sorted({row["query_id"] for row in per_query_rows})
    row_lookup = {
        (row["query_id"], row["system"]): row
        for row in per_query_rows
    }

    rng = random.Random(BOOTSTRAP_SEED)
    comparisons: list[dict[str, Any]] = []

    for index_a in range(len(systems)):
        for index_b in range(index_a + 1, len(systems)):
            system_a = systems[index_a]
            system_b = systems[index_b]

            for metric in metric_names:
                paired_differences = [
                    float(row_lookup[(query_id, system_a)][metric])
                    - float(row_lookup[(query_id, system_b)][metric])
                    for query_id in query_ids
                ]

                observed_delta = mean(paired_differences)
                bootstrap_deltas = []
                for _ in range(BOOTSTRAP_REPLICATES):
                    sampled = [
                        rng.choice(paired_differences)
                        for _ in range(len(paired_differences))
                    ]
                    bootstrap_deltas.append(mean(sampled))

                bootstrap_deltas.sort()
                ci_low = percentile(bootstrap_deltas, 0.025)
                ci_high = percentile(bootstrap_deltas, 0.975)

                comparisons.append({
                    "system_a": system_a,
                    "system_b": system_b,
                    "metric": metric,
                    "delta_a_minus_b": observed_delta,
                    "ci_95_low": ci_low,
                    "ci_95_high": ci_high,
                    "ci_excludes_zero": (ci_low > 0 or ci_high < 0),
                    "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                    "queries_resampled": len(query_ids),
                })

    return comparisons


# ============================================================
# 6. WRITE RESULTS
# ============================================================

def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    print("EVALUATING FINAL 40-QUERY RETRIEVAL BENCHMARK")
    print("Loading manually reviewed relevance labels...")

    annotations = load_annotations()
    pool_key = load_pool_key()
    result_ranks = load_result_ranks()

    query_ids = validate_inputs(annotations, pool_key, result_ranks)
    print(f"Validated {len(query_ids)} queries and {len(annotations)} judged pairs.")
    print("Verified every private-key rank against the original retrieval outputs.")

    per_query_rows: list[dict[str, Any]] = []
    query_types = {
        query_id: next(
            annotations[(query_id, candidate_id)]["query_type"]
            for qid, candidate_id in annotations
            if qid == query_id
        )
        for query_id in query_ids
    }

    for query_id in query_ids:
        metrics_by_system = calculate_query_metrics(
            query_id, query_types[query_id], annotations, pool_key
        )
        for system, metrics in metrics_by_system.items():
            per_query_rows.append({
                "query_id": query_id,
                "query_type": query_types[query_id],
                "system": system,
                **metrics,
            })

    metric_names = ["recall_at_5", "mrr_at_5", "ndcg_at_5"]
    systems = list(KEY_SYSTEM_NAMES)
    summary_rows = []
    for system in systems:
        rows = [row for row in per_query_rows if row["system"] == system]
        summary_rows.append({
            "system": system,
            "queries": len(rows),
            "mean_recall_at_5": mean(float(row["recall_at_5"]) for row in rows),
            "mean_mrr_at_5": mean(float(row["mrr_at_5"]) for row in rows),
            "mean_ndcg_at_5": mean(float(row["ndcg_at_5"]) for row in rows),
        })

    type_rows = []
    query_type_values = sorted(set(query_types.values()))
    for query_type in query_type_values:
        for system in systems:
            rows = [
                row for row in per_query_rows
                if row["query_type"] == query_type and row["system"] == system
            ]
            type_rows.append({
                "query_type": query_type,
                "system": system,
                "queries": len(rows),
                "mean_recall_at_5": mean(float(row["recall_at_5"]) for row in rows),
                "mean_mrr_at_5": mean(float(row["mrr_at_5"]) for row in rows),
                "mean_ndcg_at_5": mean(float(row["ndcg_at_5"]) for row in rows),
            })

    comparisons = paired_bootstrap_comparisons(per_query_rows)

    write_csv(
        OUTPUT_BY_QUERY,
        per_query_rows,
        [
            "query_id", "query_type", "system", "judged_relevant_in_pool",
            "relevant_hits_at_5", "recall_at_5", "mrr_at_5", "ndcg_at_5",
        ],
    )
    write_csv(
        OUTPUT_SUMMARY,
        summary_rows,
        [
            "system", "queries", "mean_recall_at_5", "mean_mrr_at_5",
            "mean_ndcg_at_5",
        ],
    )
    write_csv(
        OUTPUT_BY_TYPE,
        type_rows,
        [
            "query_type", "system", "queries", "mean_recall_at_5",
            "mean_mrr_at_5", "mean_ndcg_at_5",
        ],
    )
    write_csv(
        OUTPUT_BOOTSTRAP,
        comparisons,
        [
            "system_a", "system_b", "metric", "delta_a_minus_b",
            "ci_95_low", "ci_95_high", "ci_excludes_zero",
            "bootstrap_replicates", "queries_resampled",
        ],
    )

    grade_counts = Counter(
        annotations[pair]["grade"] for pair in annotations
    )
    report = {
        "evaluation": "Final 40-query retrieval benchmark",
        "annotation_status": "AI-assisted labels manually reviewed by the researcher",
        "query_count": len(query_ids),
        "judged_query_paper_pairs": len(annotations),
        "relevance_grade_counts": {
            str(grade): grade_counts.get(grade, 0) for grade in (0, 1, 2)
        },
        "systems": systems,
        "metrics": {
            "recall_at_5": (
                "Relevant documents in a system's top 5 divided by all judged "
                "relevant documents in that query's pooled annotation set. "
                "This is pooled Recall@5, not exhaustive corpus recall."
            ),
            "mrr_at_5": "Reciprocal rank of the first relevant result in the top 5; zero if none.",
            "ndcg_at_5": "Graded nDCG@5 using gain=2^relevance_grade-1 and log2(rank+1) discount.",
        },
        "pooling": {
            "approach": "Top 5 results from each of four systems, deduplicated within each query.",
            "limitation": (
                "The judged pool is incomplete: relevant papers outside the four top-5 "
                "lists were not judged. Recall therefore refers only to the pooled judged set."
            ),
        },
        "paired_bootstrap": {
            "replicates": BOOTSTRAP_REPLICATES,
            "confidence_interval": "95% percentile interval",
            "seed": BOOTSTRAP_SEED,
            "interpretation": (
                "A 95% interval excluding zero indicates evidence of a difference "
                "under this paired bootstrap analysis; an interval including zero "
                "is inconclusive, not proof that systems are equal."
            ),
        },
        "summary": summary_rows,
        "paired_comparisons": comparisons,
    }
    with OUTPUT_REPORT.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)

    print("\n========== FINAL RETRIEVAL METRICS ==========")
    print(f"Judged query-paper pairs: {len(annotations)}")
    print(f"Grade counts: {dict(sorted(grade_counts.items()))}")
    print("\nMacro-averaged metrics across 40 queries:")
    for row in summary_rows:
        print(
            f"{row['system']:<24} "
            f"Recall@5={row['mean_recall_at_5']:.4f}  "
            f"MRR@5={row['mean_mrr_at_5']:.4f}  "
            f"nDCG@5={row['mean_ndcg_at_5']:.4f}"
        )

    print("\nFiles created:")
    for path in (
        OUTPUT_BY_QUERY, OUTPUT_SUMMARY, OUTPUT_BY_TYPE,
        OUTPUT_BOOTSTRAP, OUTPUT_REPORT,
    ):
        print(path)
    print("\nSUCCESS: Final retrieval evaluation completed.")


if __name__ == "__main__":
    main()
