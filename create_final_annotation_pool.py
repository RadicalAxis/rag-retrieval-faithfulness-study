import csv
import json
import random
from collections import defaultdict
from pathlib import Path


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
EVAL_DIR = BASE_DIR / "data" / "evaluation"

QUERY_FILE = EVAL_DIR / "final_queries.jsonl"

INPUT_FILES = {
    "bm25": EVAL_DIR / "final_bm25_results.jsonl",
    "dense_hnsw": EVAL_DIR / "final_dense_results.jsonl",
    "hybrid_rrf": EVAL_DIR / "final_hybrid_results.jsonl",
    "hybrid_rrf_reranker": EVAL_DIR / "final_reranked_results.jsonl",
}

ANNOTATION_FILE = EVAL_DIR / "final_annotation_sheet.csv"
POOL_KEY_FILE = EVAL_DIR / "final_pool_key.jsonl"
SUMMARY_FILE = EVAL_DIR / "final_pool_summary.json"

EXPECTED_QUERY_COUNT = 40
TOP_K_PER_SYSTEM = 5
RANDOM_SEED = 20261227

CSV_COLUMNS = [
    "candidate_id",
    "query_id",
    "query_type",
    "query",
    "title",
    "abstract",
    "relevance_grade",
    "notes",
]


# ============================================================
# 2. JSONL READER
# ============================================================

def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

    records = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path}, line {line_number}: {exc}"
                ) from exc
            if not isinstance(record, dict):
                raise ValueError(
                    f"Expected JSON object in {path}, line {line_number}"
                )
            records.append(record)
    return records


# ============================================================
# 3. VALIDATE QUERY SET AND RETRIEVAL OUTPUTS
# ============================================================

def load_query_set() -> dict[str, dict]:
    records = read_jsonl(QUERY_FILE)
    if len(records) != EXPECTED_QUERY_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_QUERY_COUNT} final queries; found {len(records)}"
        )

    queries = {}
    for record in records:
        required = {"query_id", "query_type", "query"}
        missing = required - set(record)
        if missing:
            raise ValueError(f"Final query is missing fields: {missing}")

        query_id = str(record["query_id"]).strip()
        if not query_id or query_id in queries:
            raise ValueError(f"Empty or duplicate query ID: {query_id!r}")

        queries[query_id] = {
            "query_type": str(record["query_type"]).strip(),
            "query": str(record["query"]).strip(),
        }

    if any(not q["query_type"] or not q["query"] for q in queries.values()):
        raise ValueError("A final query has an empty type or text.")

    return queries


def load_retrieval_outputs(expected_query_ids: set[str]) -> dict[str, dict]:
    outputs = {}

    for system, path in INPUT_FILES.items():
        records = read_jsonl(path)
        record_map = {}

        for record in records:
            query_id = str(record.get("query_id", "")).strip()
            if not query_id:
                raise ValueError(f"Missing query_id in {path}")
            if query_id in record_map:
                raise ValueError(f"Duplicate {query_id} records in {path}")
            if record.get("method") is None:
                raise ValueError(f"Missing method field in {path} for {query_id}")
            if not isinstance(record.get("results"), list):
                raise ValueError(f"Missing results list in {path} for {query_id}")
            if len(record["results"]) < TOP_K_PER_SYSTEM:
                raise ValueError(
                    f"{system} has fewer than {TOP_K_PER_SYSTEM} results for {query_id}"
                )
            record_map[query_id] = record

        found_ids = set(record_map)
        if found_ids != expected_query_ids:
            missing = sorted(expected_query_ids - found_ids)
            unexpected = sorted(found_ids - expected_query_ids)
            raise ValueError(
                f"Query IDs in {system} do not match final query set. "
                f"Missing={missing[:5]}, unexpected={unexpected[:5]}"
            )

        outputs[system] = record_map
        print(f"{system}: validated {len(record_map)} query records.")

    return outputs


# ============================================================
# 4. BUILD DEDUPLICATED POOL FROM TOP FIVE PER SYSTEM
# ============================================================

def get_result_rank(result: dict, system: str) -> int:
    if system == "hybrid_rrf_reranker":
        rank = result.get("rerank_rank", result.get("rank"))
    else:
        rank = result.get("rank", result.get("rerank_rank"))

    if rank is None:
        raise ValueError(f"Missing rank in {system} result: {result}")
    return int(rank)


def build_pools(
    queries: dict[str, dict],
    retrieval_outputs: dict[str, dict],
) -> dict[str, dict]:
    pools = {}

    for query_id in sorted(queries):
        candidates = {}

        for system, records_by_query in retrieval_outputs.items():
            record = records_by_query[query_id]
            result_list = record["results"][:TOP_K_PER_SYSTEM]

            for result in result_list:
                paper_id = str(result.get("arxiv_id", "")).strip()
                title = result.get("title")
                abstract = result.get("abstract")

                if not paper_id:
                    raise ValueError(
                        f"Missing arxiv_id in {system} result for {query_id}"
                    )
                if not isinstance(title, str) or not title.strip():
                    raise ValueError(
                        f"Missing title for {paper_id} in {system}"
                    )
                if not isinstance(abstract, str) or not abstract.strip():
                    raise ValueError(
                        f"Missing abstract for {paper_id} in {system}"
                    )

                rank = get_result_rank(result, system)

                if paper_id not in candidates:
                    candidates[paper_id] = {
                        "title": title.strip(),
                        "abstract": abstract.strip(),
                        "sources": {},
                    }
                else:
                    existing = candidates[paper_id]
                    if existing["title"] != title.strip():
                        raise ValueError(
                            f"Inconsistent titles for {paper_id} in {query_id}"
                        )
                    # All systems should refer to the same corpus abstract.
                    if existing["abstract"] != abstract.strip():
                        raise ValueError(
                            f"Inconsistent abstracts for {paper_id} in {query_id}"
                        )

                candidates[paper_id]["sources"][system] = rank

        pools[query_id] = candidates

    return pools


# ============================================================
# 5. CREATE BLINDED CSV AND PRIVATE POOL KEY
# ============================================================

def write_annotation_files(
    queries: dict[str, dict],
    pools: dict[str, dict],
):
    # Never overwrite a previous annotation sheet or key.
    for path in (ANNOTATION_FILE, POOL_KEY_FILE, SUMMARY_FILE):
        if path.exists():
            raise FileExistsError(
                f"Output already exists: {path}. "
                "Move/rename it before regenerating the pool; do not overwrite annotations."
            )

    rng = random.Random(RANDOM_SEED)
    annotation_rows = []
    pool_key_records = []
    per_query_summary = {}

    for query_id in sorted(pools):
        candidates = pools[query_id]
        paper_ids = list(candidates.keys())
        rng.shuffle(paper_ids)

        for index, paper_id in enumerate(paper_ids, start=1):
            candidate_id = f"{query_id}_C{index:03d}"
            candidate = candidates[paper_id]

            # Blinded annotation row: no arXiv ID or retrieval-system names.
            annotation_rows.append({
                "candidate_id": candidate_id,
                "query_id": query_id,
                "query_type": queries[query_id]["query_type"],
                "query": queries[query_id]["query"],
                "title": candidate["title"],
                "abstract": candidate["abstract"],
                "relevance_grade": "",
                "notes": "",
            })

            # Private key: keep this separate from the annotation sheet.
            pool_key_records.append({
                "query_id": query_id,
                "candidate_id": candidate_id,
                "arxiv_id": paper_id,
                "sources": candidate["sources"],
                "title": candidate["title"],
            })

        source_counts = {
            system: TOP_K_PER_SYSTEM for system in INPUT_FILES
        }
        overlap_removed = (
            sum(source_counts.values()) - len(candidates)
        )

        per_query_summary[query_id] = {
            "candidates_before_deduplication": sum(source_counts.values()),
            "unique_candidates_to_annotate": len(candidates),
            "duplicate_candidate_appearances_removed": overlap_removed,
        }

    # Shuffle rows globally while retaining query IDs and question text.
    rng.shuffle(annotation_rows)

    with ANNOTATION_FILE.open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(annotation_rows)

    with POOL_KEY_FILE.open("w", encoding="utf-8") as file:
        for record in pool_key_records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    total_candidates = len(annotation_rows)
    unique_papers_across_queries = len({
        record["arxiv_id"] for record in pool_key_records
    })
    total_before_dedup = (
        EXPECTED_QUERY_COUNT * len(INPUT_FILES) * TOP_K_PER_SYSTEM
    )

    summary = {
        "evaluation_set": "final 40-query set",
        "query_count": len(queries),
        "retrieval_systems": list(INPUT_FILES.keys()),
        "top_k_per_system": TOP_K_PER_SYSTEM,
        "candidate_query_pairs_before_deduplication": total_before_dedup,
        "unique_candidate_query_pairs_to_annotate": total_candidates,
        "duplicate_candidate_appearances_removed": total_before_dedup - total_candidates,
        "unique_arxiv_papers_across_all_queries": unique_papers_across_queries,
        "random_seed": RANDOM_SEED,
        "annotation_policy": "Blind within query; source systems and arXiv IDs excluded from CSV.",
        "relevance_rubric": {
            "0": "Not relevant",
            "1": "Partially relevant",
            "2": "Directly relevant",
        },
        "per_query": per_query_summary,
    }

    with SUMMARY_FILE.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)

    return summary


# ============================================================
# 6. MAIN
# ============================================================

def main():
    print("BUILDING FINAL 40-QUERY ANNOTATION POOL")

    queries = load_query_set()
    print("Final queries validated:", len(queries))

    retrieval_outputs = load_retrieval_outputs(set(queries))
    pools = build_pools(queries, retrieval_outputs)

    summary = write_annotation_files(queries, pools)

    print("\n========== FINAL POOL SUMMARY ==========")
    print("Queries:", summary["query_count"])
    print("Retrieval systems:", len(summary["retrieval_systems"]))
    print(
        "Candidate appearances before deduplication:",
        summary["candidate_query_pairs_before_deduplication"],
    )
    print(
        "Unique candidate-query pairs to annotate:",
        summary["unique_candidate_query_pairs_to_annotate"],
    )
    print(
        "Duplicate appearances removed:",
        summary["duplicate_candidate_appearances_removed"],
    )
    print(
        "Unique arXiv papers across all queries:",
        summary["unique_arxiv_papers_across_all_queries"],
    )

    counts = [
        item["unique_candidates_to_annotate"]
        for item in summary["per_query"].values()
    ]
    print("Candidates per query - minimum:", min(counts))
    print("Candidates per query - maximum:", max(counts))
    print("Candidates per query - average:", round(sum(counts) / len(counts), 2))

    print("\nFiles created:")
    print(ANNOTATION_FILE)
    print(POOL_KEY_FILE)
    print(SUMMARY_FILE)
    print("\nSUCCESS: Final blinded annotation pool created.")


if __name__ == "__main__":
    main()
