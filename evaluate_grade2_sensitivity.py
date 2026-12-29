#!/usr/bin/env python3
"""
Run a relevance-threshold sensitivity analysis for the 40-query retrieval benchmark.

The script recalculates the original pooled relevance metrics (grades 1+2 count
as relevant) and a stricter sensitivity analysis (only grade 2 counts as
relevant). It reads the blinded annotation CSV and private pool key.

Run from the RAG project root:
    python evaluate_grade2_sensitivity.py

Expected inputs under data/evaluation/:
    final_annotation_sheet_ai_judged.csv
    final_pool_key.jsonl
    final_metrics_by_query.csv   (optional validation against the original run)

Outputs:
    data/evaluation/grade2_sensitivity/
        grade2_sensitivity_by_query.csv
        grade2_sensitivity_summary.csv
        grade2_sensitivity_paired_bootstrap.csv
        grade2_sensitivity_report.json

Metric definitions:
- Original Recall/MRR: grades 1 and 2 are relevant.
- Strict Recall/MRR: only grade 2 is relevant.
- Original nDCG: graded gain = 2^grade - 1.
- Strict nDCG: binary gain = 1 for grade 2, otherwise 0.
- Recall denominator: all relevant judged candidates in that query's pooled set.
  This is pooled recall, not recall over the full 644,004-paper corpus.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
EVAL_DIR = BASE_DIR / "data" / "evaluation"

DEFAULT_ANNOTATION_FILE = EVAL_DIR / "final_annotation_sheet_ai_judged.csv"
DEFAULT_POOL_KEY_FILE = EVAL_DIR / "final_pool_key.jsonl"
ORIGINAL_METRICS_FILE = EVAL_DIR / "final_metrics_by_query.csv"

OUTPUT_DIR = EVAL_DIR / "grade2_sensitivity"
TOP_K = 5
EXPECTED_QUERY_COUNT = 40
EXPECTED_PAIRS = 548
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 20261227

SYSTEMS = {
    "BM25": "bm25",
    "Dense HNSW": "dense_hnsw",
    "Hybrid RRF": "hybrid_rrf",
    "Hybrid RRF + Reranker": "hybrid_rrf_reranker",
}

THRESHOLDS = {
    "pooled_grade_1_or_2": {
        "description": "Grades 1 and 2 count as relevant",
        "is_relevant": lambda grade: grade > 0,
        "gain": lambda grade: float((2 ** grade) - 1),
        "ideal_sort_key": lambda grade: grade,
    },
    "strict_grade_2_only": {
        "description": "Only grade 2 counts as relevant",
        "is_relevant": lambda grade: grade == 2,
        "gain": lambda grade: 1.0 if grade == 2 else 0.0,
        "ideal_sort_key": lambda grade: 1 if grade == 2 else 0,
    },
}

METRICS = ["recall_at_5", "mrr_at_5", "ndcg_at_5"]


# ---------------------------------------------------------------------
# Input readers
# ---------------------------------------------------------------------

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


def load_annotations(path: Path) -> tuple[
    dict[tuple[str, str], dict[str, Any]], dict[str, str]
]:
    if not path.exists():
        raise FileNotFoundError(f"Annotation CSV not found: {path}")

    annotations: dict[tuple[str, str], dict[str, Any]] = {}
    query_types: dict[str, str] = {}

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"candidate_id", "query_id", "query_type", "relevance_grade"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Annotation CSV missing columns: {sorted(missing)}")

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
                    f"Invalid relevance grade {raw_grade!r} at line {line_number}."
                )

            pair = (query_id, candidate_id)
            if pair in annotations:
                raise ValueError(f"Duplicate annotation pair: {pair}")

            if query_id in query_types and query_types[query_id] != query_type:
                raise ValueError(f"Inconsistent query type for {query_id}.")

            query_types[query_id] = query_type
            annotations[pair] = {
                "grade": int(raw_grade),
                "query_type": query_type,
            }

    if len(annotations) != EXPECTED_PAIRS:
        raise ValueError(
            f"Expected {EXPECTED_PAIRS} annotation pairs; found {len(annotations)}."
        )
    if len(query_types) != EXPECTED_QUERY_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_QUERY_COUNT} queries; found {len(query_types)}."
        )

    return annotations, query_types


def load_pool_key(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    records = read_jsonl(path)
    pool_key: dict[tuple[str, str], dict[str, Any]] = {}

    for record in records:
        query_id = str(record.get("query_id", "")).strip()
        candidate_id = str(record.get("candidate_id", "")).strip()
        arxiv_id = str(record.get("arxiv_id", "")).strip()
        sources = record.get("sources")

        if not query_id or not candidate_id or not arxiv_id:
            raise ValueError(f"Invalid pool-key record: {record}")
        if not isinstance(sources, dict):
            raise ValueError(f"Missing sources mapping: {query_id}/{candidate_id}")

        pair = (query_id, candidate_id)
        if pair in pool_key:
            raise ValueError(f"Duplicate pool-key pair: {pair}")

        clean_sources: dict[str, int] = {}
        for system_key, raw_rank in sources.items():
            if system_key not in SYSTEMS.values():
                raise ValueError(
                    f"Unknown system key {system_key!r} in {query_id}/{candidate_id}."
                )
            try:
                rank = int(raw_rank)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid rank for {query_id}/{candidate_id}/{system_key}."
                ) from exc
            if not 1 <= rank <= TOP_K:
                raise ValueError(
                    f"Rank {rank} outside 1-{TOP_K} for "
                    f"{query_id}/{candidate_id}/{system_key}."
                )
            clean_sources[system_key] = rank

        pool_key[pair] = {
            "arxiv_id": arxiv_id,
            "sources": clean_sources,
        }

    if len(pool_key) != EXPECTED_PAIRS:
        raise ValueError(
            f"Expected {EXPECTED_PAIRS} pool-key pairs; found {len(pool_key)}."
        )
    return pool_key


# ---------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------

def validate_inputs(
    annotations: dict[tuple[str, str], dict[str, Any]],
    query_types: dict[str, str],
    pool_key: dict[tuple[str, str], dict[str, Any]],
) -> list[str]:
    if set(annotations) != set(pool_key):
        missing_key = sorted(set(annotations) - set(pool_key))[:5]
        missing_csv = sorted(set(pool_key) - set(annotations))[:5]
        raise ValueError(
            "Annotation CSV and private pool key do not match. "
            f"Missing in key: {missing_key}; missing in CSV: {missing_csv}"
        )

    query_ids = sorted(query_types)
    if len(query_ids) != EXPECTED_QUERY_COUNT:
        raise ValueError("Unexpected query count.")

    # Validate that every system contributes precisely ranks 1, 2, 3, 4, 5
    # for every query, with no duplicate paper occupying multiple ranks.
    for display_name, key_name in SYSTEMS.items():
        for query_id in query_ids:
            ranked: list[tuple[int, str]] = []
            for (qid, candidate_id), record in pool_key.items():
                if qid != query_id:
                    continue
                rank = record["sources"].get(key_name)
                if rank is not None:
                    ranked.append((rank, record["arxiv_id"]))

            ranked.sort()
            ranks = [rank for rank, _ in ranked]
            arxiv_ids = [arxiv_id for _, arxiv_id in ranked]

            if ranks != [1, 2, 3, 4, 5]:
                raise ValueError(
                    f"{display_name}/{query_id}: expected ranks 1-5 exactly; "
                    f"found {ranks}."
                )
            if len(set(arxiv_ids)) != TOP_K:
                raise ValueError(
                    f"{display_name}/{query_id}: duplicate arXiv ID in top five."
                )

    return query_ids


# ---------------------------------------------------------------------
# Metric calculations
# ---------------------------------------------------------------------

def dcg_at_k(grades: list[int], gain_function, k: int = TOP_K) -> float:
    score = 0.0
    for rank, grade in enumerate(grades[:k], start=1):
        score += gain_function(grade) / math.log2(rank + 1)
    return score


def calculate_metrics_for_query(
    query_id: str,
    annotations: dict[tuple[str, str], dict[str, Any]],
    pool_key: dict[tuple[str, str], dict[str, Any]],
    threshold_name: str,
) -> list[dict[str, Any]]:
    config = THRESHOLDS[threshold_name]
    is_relevant = config["is_relevant"]
    gain_function = config["gain"]

    query_grades = {
        candidate_id: annotations[(qid, candidate_id)]["grade"]
        for qid, candidate_id in annotations
        if qid == query_id
    }
    query_type = next(
        annotations[(query_id, candidate_id)]["query_type"]
        for candidate_id in query_grades
    )

    total_relevant = sum(is_relevant(grade) for grade in query_grades.values())
    if total_relevant == 0:
        raise ValueError(
            f"{query_id} has zero relevant pooled candidates under "
            f"{threshold_name}; Recall/IDCG would be undefined."
        )

    ideal_grades = sorted(
        query_grades.values(),
        key=config["ideal_sort_key"],
        reverse=True,
    )
    ideal_dcg = dcg_at_k(ideal_grades, gain_function)
    if ideal_dcg <= 0:
        raise ValueError(f"IDCG@5 is zero for {query_id}/{threshold_name}.")

    rows: list[dict[str, Any]] = []

    for display_name, key_name in SYSTEMS.items():
        ranked: list[tuple[int, int]] = []
        for (qid, candidate_id), record in pool_key.items():
            if qid != query_id:
                continue
            rank = record["sources"].get(key_name)
            if rank is not None:
                ranked.append((rank, query_grades[candidate_id]))

        ranked.sort(key=lambda item: item[0])
        if len(ranked) != TOP_K:
            raise ValueError(
                f"{display_name}/{query_id}: expected {TOP_K} results; "
                f"found {len(ranked)}."
            )

        top_grades = [grade for _, grade in ranked]
        relevant_hits = sum(is_relevant(grade) for grade in top_grades)

        reciprocal_rank = 0.0
        for rank, grade in ranked:
            if is_relevant(grade):
                reciprocal_rank = 1.0 / rank
                break

        rows.append({
            "relevance_definition": threshold_name,
            "query_id": query_id,
            "query_type": query_type,
            "system": display_name,
            "judged_relevant_in_pool": total_relevant,
            "relevant_hits_at_5": relevant_hits,
            "recall_at_5": relevant_hits / total_relevant,
            "mrr_at_5": reciprocal_rank,
            "ndcg_at_5": (
                dcg_at_k(top_grades, gain_function) / ideal_dcg
            ),
        })

    return rows


# ---------------------------------------------------------------------
# Bootstrap comparisons
# ---------------------------------------------------------------------

def percentile(values: list[float], probability: float) -> float:
    values = sorted(values)
    position = (len(values) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return values[lower]
    fraction = position - lower
    return values[lower] * (1 - fraction) + values[upper] * fraction


def paired_bootstrap(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    query_ids = sorted({row["query_id"] for row in rows})
    lookup = {
        (row["relevance_definition"], row["query_id"], row["system"]): row
        for row in rows
    }

    rng = random.Random(BOOTSTRAP_SEED)
    comparisons: list[dict[str, Any]] = []

    # Run original definition first so its results reproduce the original
    # evaluator's seeded bootstrap stream. Then continue the same RNG stream
    # for the strict sensitivity analysis.
    for threshold_name in THRESHOLDS:
        for index_a, system_a in enumerate(SYSTEMS):
            for system_b in list(SYSTEMS)[index_a + 1:]:
                for metric in METRICS:
                    differences = [
                        float(lookup[(threshold_name, query_id, system_a)][metric])
                        - float(lookup[(threshold_name, query_id, system_b)][metric])
                        for query_id in query_ids
                    ]
                    observed = mean(differences)

                    bootstrap_differences = []
                    for _ in range(BOOTSTRAP_REPLICATES):
                        sample = [
                            rng.choice(differences)
                            for _ in range(len(differences))
                        ]
                        bootstrap_differences.append(mean(sample))

                    low = percentile(bootstrap_differences, 0.025)
                    high = percentile(bootstrap_differences, 0.975)

                    comparisons.append({
                        "relevance_definition": threshold_name,
                        "system_a": system_a,
                        "system_b": system_b,
                        "metric": metric,
                        "delta_a_minus_b": observed,
                        "ci_95_low": low,
                        "ci_95_high": high,
                        "ci_excludes_zero": low > 0 or high < 0,
                        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                        "queries_resampled": len(query_ids),
                    })

    return comparisons


# ---------------------------------------------------------------------
# Optional validation against original per-query output
# ---------------------------------------------------------------------

def validate_original_metrics(
    original_file: Path,
    rows: list[dict[str, Any]],
) -> str:
    if not original_file.exists():
        return (
            "Not checked: final_metrics_by_query.csv was not found. "
            "The sensitivity analysis still uses the validated pool-key ranks."
        )

    expected: dict[tuple[str, str], dict[str, Any]] = {}
    with original_file.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {
            "query_id", "system", "judged_relevant_in_pool",
            "relevant_hits_at_5", "recall_at_5", "mrr_at_5", "ndcg_at_5",
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"Original per-query metrics file missing columns: {sorted(missing)}"
            )
        for row in reader:
            key = (row["query_id"], row["system"])
            if key in expected:
                raise ValueError(f"Duplicate row in original metrics file: {key}")
            expected[key] = row

    recomputed = {
        (row["query_id"], row["system"]): row
        for row in rows
        if row["relevance_definition"] == "pooled_grade_1_or_2"
    }

    if set(expected) != set(recomputed):
        raise ValueError(
            "Original per-query metrics do not contain the same query/system rows."
        )

    numeric_fields = [
        "judged_relevant_in_pool", "relevant_hits_at_5",
        "recall_at_5", "mrr_at_5", "ndcg_at_5",
    ]
    for key, old in expected.items():
        new = recomputed[key]
        for field in numeric_fields:
            old_value = float(old[field])
            new_value = float(new[field])
            if not math.isclose(old_value, new_value, rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError(
                    f"Recomputed original metric mismatch at {key}/{field}: "
                    f"old={old_value}, new={new_value}"
                )

    return (
        "Passed: recomputed grade-1-or-2 metrics match the original "
        "final_metrics_by_query.csv to numerical precision."
    )


# ---------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------

def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare original and strict grade-2-only retrieval metrics."
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        default=DEFAULT_ANNOTATION_FILE,
        help="Path to final_annotation_sheet_ai_judged.csv",
    )
    parser.add_argument(
        "--pool-key",
        type=Path,
        default=DEFAULT_POOL_KEY_FILE,
        help="Path to final_pool_key.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory for sensitivity-analysis outputs",
    )
    args = parser.parse_args()

    print("RETRIEVAL RELEVANCE SENSITIVITY ANALYSIS")
    print("Original: grades 1 and 2 relevant")
    print("Strict:   only grade 2 relevant")
    print(f"Top K: {TOP_K}")
    print(f"Bootstrap replicates: {BOOTSTRAP_REPLICATES}")

    annotations, query_types = load_annotations(args.annotations)
    pool_key = load_pool_key(args.pool_key)
    query_ids = validate_inputs(annotations, query_types, pool_key)

    grade_counts = Counter(item["grade"] for item in annotations.values())
    print(f"\nValidated {len(query_ids)} queries.")
    print(f"Validated {len(annotations)} annotation pairs and pool-key pairs.")
    print(f"Grade counts: {dict(sorted(grade_counts.items()))}")

    grade_2_share = grade_counts[2] / len(annotations)
    print(
        f"Grade-2-only relevant share: {grade_counts[2]}/{len(annotations)} "
        f"({grade_2_share:.2%})"
    )

    rows: list[dict[str, Any]] = []
    for threshold_name in THRESHOLDS:
        for query_id in query_ids:
            rows.extend(
                calculate_metrics_for_query(
                    query_id, annotations, pool_key, threshold_name
                )
            )

    original_validation = validate_original_metrics(
        ORIGINAL_METRICS_FILE, rows
    )
    print(f"Original-metric cross-check: {original_validation}")

    summary_rows: list[dict[str, Any]] = []
    for threshold_name in THRESHOLDS:
        for system in SYSTEMS:
            system_rows = [
                row for row in rows
                if row["relevance_definition"] == threshold_name
                and row["system"] == system
            ]
            summary_rows.append({
                "relevance_definition": threshold_name,
                "system": system,
                "queries": len(system_rows),
                "mean_recall_at_5": mean(
                    row["recall_at_5"] for row in system_rows
                ),
                "mean_mrr_at_5": mean(
                    row["mrr_at_5"] for row in system_rows
                ),
                "mean_ndcg_at_5": mean(
                    row["ndcg_at_5"] for row in system_rows
                ),
            })

    comparison_rows = paired_bootstrap(rows)

    summary_lookup = {
        (row["relevance_definition"], row["system"]): row
        for row in summary_rows
    }
    side_by_side_rows: list[dict[str, Any]] = []
    for system in SYSTEMS:
        original = summary_lookup[("pooled_grade_1_or_2", system)]
        strict = summary_lookup[("strict_grade_2_only", system)]
        side_by_side_rows.append({
            "system": system,
            "recall_at_5_grade_1_or_2": original["mean_recall_at_5"],
            "recall_at_5_grade_2_only": strict["mean_recall_at_5"],
            "mrr_at_5_grade_1_or_2": original["mean_mrr_at_5"],
            "mrr_at_5_grade_2_only": strict["mean_mrr_at_5"],
            "ndcg_at_5_grade_1_or_2": original["mean_ndcg_at_5"],
            "ndcg_at_5_grade_2_only": strict["mean_ndcg_at_5"],
        })

    args.output_dir.mkdir(parents=True, exist_ok=True)

    by_query_file = args.output_dir / "grade2_sensitivity_by_query.csv"
    summary_file = args.output_dir / "grade2_sensitivity_summary.csv"
    side_by_side_file = args.output_dir / "grade2_sensitivity_side_by_side.csv"
    bootstrap_file = args.output_dir / "grade2_sensitivity_paired_bootstrap.csv"
    report_file = args.output_dir / "grade2_sensitivity_report.json"

    write_csv(
        by_query_file,
        rows,
        [
            "relevance_definition", "query_id", "query_type", "system",
            "judged_relevant_in_pool", "relevant_hits_at_5",
            "recall_at_5", "mrr_at_5", "ndcg_at_5",
        ],
    )
    write_csv(
        summary_file,
        summary_rows,
        [
            "relevance_definition", "system", "queries",
            "mean_recall_at_5", "mean_mrr_at_5", "mean_ndcg_at_5",
        ],
    )
    write_csv(
        side_by_side_file,
        side_by_side_rows,
        [
            "system",
            "recall_at_5_grade_1_or_2", "recall_at_5_grade_2_only",
            "mrr_at_5_grade_1_or_2", "mrr_at_5_grade_2_only",
            "ndcg_at_5_grade_1_or_2", "ndcg_at_5_grade_2_only",
        ],
    )
    write_csv(
        bootstrap_file,
        comparison_rows,
        [
            "relevance_definition", "system_a", "system_b", "metric",
            "delta_a_minus_b", "ci_95_low", "ci_95_high", "ci_excludes_zero",
            "bootstrap_replicates", "queries_resampled",
        ],
    )

    report = {
        "title": "Relevance-threshold sensitivity analysis",
        "query_count": len(query_ids),
        "judged_query_paper_pairs": len(annotations),
        "grade_counts": {
            str(grade): grade_counts.get(grade, 0) for grade in (0, 1, 2)
        },
        "grade_2_share": grade_2_share,
        "definitions": {
            "pooled_grade_1_or_2": {
                "relevant": "Grades 1 and 2",
                "ndcg_gain": "2^grade - 1",
                "recall_denominator": (
                    "All grade-1 and grade-2 papers in the judged pool for that query."
                ),
            },
            "strict_grade_2_only": {
                "relevant": "Grade 2 only",
                "ndcg_gain": "1 for grade 2; 0 for grades 0 and 1",
                "recall_denominator": (
                    "All grade-2 papers in the judged pool for that query."
                ),
            },
        },
        "pooling_limitation": (
            "Both definitions use the same pooled set: top five from each of four "
            "retrieval systems, deduplicated within query. The strict threshold does "
            "not correct incomplete pooling or the fact that the pool is composed "
            "of candidates retrieved by the evaluated systems."
        ),
        "annotation_provenance": (
            "AI-assisted relevance labels as recorded in the supplied CSV. "
            "The CSV does not contain a separate human-review grade field, "
            "so this analysis does not independently establish human review status."
        ),
        "original_metrics_cross_check": original_validation,
        "bootstrap": {
            "replicates": BOOTSTRAP_REPLICATES,
            "seed": BOOTSTRAP_SEED,
            "method": "Paired query-level percentile bootstrap",
            "confidence_interval": "95%",
            "interpretation": (
                "An interval excluding zero indicates evidence of a difference "
                "under this bootstrap analysis. An interval containing or touching "
                "zero is inconclusive, not proof of equivalence."
            ),
        },
        "summary": summary_rows,
        "paired_comparisons": comparison_rows,
    }

    with report_file.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)

    print("\n========== SENSITIVITY RESULTS ==========")
    for threshold_name in THRESHOLDS:
        print(f"\n{THRESHOLDS[threshold_name]['description']}:")
        for row in summary_rows:
            if row["relevance_definition"] != threshold_name:
                continue
            print(
                f"{row['system']:<24} "
                f"Recall@5={row['mean_recall_at_5']:.4f}  "
                f"MRR@5={row['mean_mrr_at_5']:.4f}  "
                f"nDCG@5={row['mean_ndcg_at_5']:.4f}"
            )

    print("\nFiles created:")
    for path in (
        by_query_file, summary_file, side_by_side_file,
        bootstrap_file, report_file,
    ):
        print(path)
    print("\nSUCCESS: Sensitivity analysis completed.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\nERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
