import gc
import json
import os
import time
from collections import Counter
from pathlib import Path

import bm25s
import numpy as np
import psycopg
import torch
from dotenv import load_dotenv
from pgvector import Vector
from pgvector.psycopg import register_vector
from sentence_transformers import CrossEncoder, SentenceTransformer


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
EVAL_DIR = BASE_DIR / "data" / "evaluation"

QUERY_FILE = EVAL_DIR / "abstention_queries.jsonl"

BM25_INDEX_DIR = (
    BASE_DIR / "data" / "indexes" / "bm25s_arxiv_644k"
)
BM25_CONFIG_FILE = BM25_INDEX_DIR / "bm25_config.json"

ABSTENTION_OUTPUT_DIR = EVAL_DIR / "abstention_test"
OUTPUT_PATHS = {
    "bm25": ABSTENTION_OUTPUT_DIR / "abstention_bm25_results.jsonl",
    "dense": ABSTENTION_OUTPUT_DIR / "abstention_dense_results.jsonl",
    "hybrid": ABSTENTION_OUTPUT_DIR / "abstention_hybrid_results.jsonl",
    "reranked": ABSTENTION_OUTPUT_DIR / "abstention_reranked_results.jsonl",
}

MODEL_NAME = "BAAI/bge-base-en-v1.5"
RERANKER_NAME = "BAAI/bge-reranker-base"

QUERY_INSTRUCTION = (
    "Represent this sentence for searching relevant passages: "
)

EXPECTED_QUERY_COUNT = 10
EXPECTED_DIM = 768

# Retrieve a top-100 candidate list from each first-stage system.
CANDIDATE_K = 100

# Save top-10 for hybrid and reranked outputs; evaluation uses top-5.
OUTPUT_K = 10

# Cross-encoder reranks the top 20 RRF candidates.
RERANK_CANDIDATES = 20

# Frozen retrieval settings for the final run.
BM25_METHOD = "lucene"
K1 = 1.5
B = 0.75
LOWERCASE = True
TOKEN_PATTERN = r"(?u)\b\w\w+\b"

RRF_K = 60
EF_SEARCH = 100
HNSW_ITERATIVE_SCAN = "strict_order"

RERANK_MAX_LENGTH = 512
RERANK_BATCH_SIZE = 8


# ============================================================
# 2. READ AND VALIDATE THE FINAL QUERY SET
# ============================================================

def read_queries(path: Path) -> list[dict]:
    """Read and validate the ten targeted abstention-test queries."""
    if not path.exists():
        raise FileNotFoundError(
            f"Abstention query file not found: {path}\n"
            "Place abstention_queries.jsonl in data/evaluation/."
        )

    queries = []
    required = {
        "query_id", "query_type", "query", "target_arxiv_id",
        "requested_detail", "detail_absence_basis",
    }
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {exc}"
                ) from exc

            missing = required - set(record)
            if missing:
                raise ValueError(
                    f"Line {line_number} is missing fields: {sorted(missing)}"
                )

            cleaned = {
                "query_id": str(record["query_id"]).strip(),
                "query_type": str(record["query_type"]).strip(),
                "query": str(record["query"]).strip(),
                "target_arxiv_id": str(record["target_arxiv_id"]).strip(),
                "requested_detail": str(record["requested_detail"]).strip(),
                "detail_absence_basis": str(record["detail_absence_basis"]).strip(),
            }
            if any(not value for value in cleaned.values()):
                raise ValueError(f"Empty required field on line {line_number}.")
            if cleaned["query_type"] != "unanswerable_detail":
                raise ValueError(
                    f"Unexpected query_type on line {line_number}: "
                    f"{cleaned['query_type']!r}"
                )
            queries.append(cleaned)

    if len(queries) != EXPECTED_QUERY_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_QUERY_COUNT} abstention queries, found {len(queries)}."
        )

    ids = [query["query_id"] for query in queries]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate query IDs found in abstention query file.")

    targets = [query["target_arxiv_id"] for query in queries]
    if len(targets) != len(set(targets)):
        raise ValueError("Each abstention query must target a distinct arXiv paper.")

    return queries

def load_bm25_index():
    if not BM25_INDEX_DIR.exists():
        raise FileNotFoundError(
            f"Saved BM25 index not found: {BM25_INDEX_DIR}"
        )
    if not BM25_CONFIG_FILE.exists():
        raise FileNotFoundError(
            f"BM25 config not found: {BM25_CONFIG_FILE}"
        )

    with BM25_CONFIG_FILE.open("r", encoding="utf-8") as file:
        config = json.load(file)

    expected = {
        "method": BM25_METHOD,
        "k1": K1,
        "b": B,
        "expected_documents": 644004,
        "lowercase": LOWERCASE,
        "token_pattern": TOKEN_PATTERN,
        "stopwords_removed": False,
        "stemming": False,
    }

    for key, expected_value in expected.items():
        if config.get(key) != expected_value:
            raise RuntimeError(
                f"BM25 index config mismatch for {key}: "
                f"expected {expected_value!r}, found {config.get(key)!r}"
            )

    print("Loading saved BM25 index...")
    retriever = bm25s.BM25.load(
        str(BM25_INDEX_DIR),
        load_corpus=True,
        mmap=True,
    )
    print("BM25 index loaded.")
    return retriever


def extract_bm25_paper_id(document) -> str:
    """BM25S may return corpus documents as {'id': ..., 'text': arxiv_id}."""
    if isinstance(document, dict):
        if "text" not in document:
            raise ValueError(
                f"Unexpected BM25 document dictionary: {document}"
            )
        paper_id = document["text"]
    else:
        paper_id = document

    paper_id = str(paper_id).strip()
    if not paper_id:
        raise ValueError("BM25 returned an empty paper ID.")
    return paper_id


# ============================================================
# 4. DATABASE CONNECTION AND PAPER METADATA
# ============================================================

def connect_database():
    load_dotenv(BASE_DIR / ".env")

    required = ["PGDATABASE", "PGUSER", "PGPASSWORD"]
    missing = [key for key in required if not os.getenv(key)]
    if missing:
        raise RuntimeError(
            f"Missing database settings in .env: {missing}"
        )

    connection = psycopg.connect(
        host=os.getenv("PGHOST", "localhost"),
        port=int(os.getenv("PGPORT", "5432")),
        dbname=os.getenv("PGDATABASE"),
        user=os.getenv("PGUSER"),
        password=os.getenv("PGPASSWORD"),
    )
    register_vector(connection)

    # For a top-100 HNSW candidate list, use ef_search=100.
    # strict_order keeps returned neighbours ordered by distance.
    connection.execute(f"SET hnsw.ef_search = {EF_SEARCH}")
    connection.execute(
        f"SET hnsw.iterative_scan = '{HNSW_ITERATIVE_SCAN}'"
    )
    return connection


def fetch_metadata(connection, paper_ids: list[str]) -> dict:
    unique_ids = list(dict.fromkeys(str(pid).strip() for pid in paper_ids))
    if not unique_ids:
        return {}

    with connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT arxiv_id, title, abstract
            FROM papers
            WHERE arxiv_id = ANY(%s::text[])
            """,
            (unique_ids,),
        )
        rows = cursor.fetchall()

    metadata = {
        str(row[0]).strip(): {"title": row[1], "abstract": row[2]}
        for row in rows
    }

    missing = [paper_id for paper_id in unique_ids if paper_id not in metadata]
    if missing:
        raise RuntimeError(
            f"Could not find {len(missing)} paper records in PostgreSQL. "
            f"First missing IDs: {missing[:10]}"
        )
    return metadata


# ============================================================
# 5. FIRST-STAGE RETRIEVAL: BM25
# ============================================================

def run_bm25(retriever, query_text: str):
    tokenize_start = time.perf_counter()
    query_tokens = bm25s.tokenize(
        query_text,
        lower=LOWERCASE,
        token_pattern=TOKEN_PATTERN,
        stopwords=None,
        stemmer=None,
        return_ids=False,
        show_progress=False,
    )
    tokenize_ms = (time.perf_counter() - tokenize_start) * 1000

    if not query_tokens or not query_tokens[0]:
        raise ValueError("Query produced no BM25 tokens: " + query_text)

    scoring_start = time.perf_counter()
    search_results = retriever.retrieve(
        query_tokens,
        k=CANDIDATE_K,
        sorted=True,
        show_progress=False,
        n_threads=0,
    )
    scoring_ms = (time.perf_counter() - scoring_start) * 1000

    documents = search_results.documents[0]
    scores = search_results.scores[0]

    paper_ids = [extract_bm25_paper_id(doc) for doc in documents]
    if len(paper_ids) != len(set(paper_ids)):
        raise RuntimeError("Duplicate paper IDs in BM25 results.")
    if len(paper_ids) != CANDIDATE_K:
        raise RuntimeError(
            f"BM25 returned {len(paper_ids)} candidates; expected {CANDIDATE_K}."
        )

    score_by_id = {
        paper_id: float(score)
        for paper_id, score in zip(paper_ids, scores)
    }
    return paper_ids, score_by_id, tokenize_ms, scoring_ms


# ============================================================
# 6. FIRST-STAGE RETRIEVAL: DENSE HNSW
# ============================================================

DENSE_SQL = """
    SELECT
        arxiv_id,
        abstract_embedding <=> %s AS cosine_distance
    FROM papers
    ORDER BY abstract_embedding <=> %s
    LIMIT %s;
"""


def run_dense(connection, query_embedding: np.ndarray):
    query_vector = Vector(query_embedding.tolist())
    start = time.perf_counter()

    with connection.cursor() as cursor:
        cursor.execute(
            DENSE_SQL,
            (query_vector, query_vector, CANDIDATE_K),
        )
        rows = cursor.fetchall()

    retrieval_ms = (time.perf_counter() - start) * 1000
    paper_ids = [str(row[0]).strip() for row in rows]
    distance_by_id = {
        str(row[0]).strip(): float(row[1]) for row in rows
    }

    if len(paper_ids) != len(set(paper_ids)):
        raise RuntimeError("Duplicate paper IDs in dense results.")
    if len(paper_ids) != CANDIDATE_K:
        raise RuntimeError(
            f"Dense search returned {len(paper_ids)} candidates; "
            f"expected {CANDIDATE_K}. Check HNSW scan settings."
        )

    return paper_ids, distance_by_id, retrieval_ms


# ============================================================
# 7. RECIPROCAL RANK FUSION
# ============================================================

def run_rrf(bm25_ids: list[str], dense_ids: list[str]):
    bm25_ranks = {
        paper_id: rank for rank, paper_id in enumerate(bm25_ids, start=1)
    }
    dense_ranks = {
        paper_id: rank for rank, paper_id in enumerate(dense_ids, start=1)
    }

    all_ids = set(bm25_ranks) | set(dense_ranks)
    rrf_scores = {}

    for paper_id in all_ids:
        score = 0.0
        if paper_id in bm25_ranks:
            score += 1.0 / (RRF_K + bm25_ranks[paper_id])
        if paper_id in dense_ranks:
            score += 1.0 / (RRF_K + dense_ranks[paper_id])
        rrf_scores[paper_id] = score

    fused_ids = sorted(
        all_ids,
        key=lambda paper_id: (-rrf_scores[paper_id], paper_id),
    )

    return fused_ids, bm25_ranks, dense_ranks, rrf_scores


# ============================================================
# 8. CROSS-ENCODER RERANKING
# ============================================================

def run_reranker(
    reranker,
    query_text: str,
    candidate_ids: list[str],
    metadata: dict,
    bm25_ranks: dict,
    dense_ranks: dict,
    rrf_scores: dict,
):
    selected_ids = candidate_ids[:RERANK_CANDIDATES]
    pairs = [
        (query_text, metadata[paper_id]["abstract"])
        for paper_id in selected_ids
    ]

    start = time.perf_counter()
    scores = reranker.predict(
        pairs,
        batch_size=RERANK_BATCH_SIZE,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    scoring_ms = (time.perf_counter() - start) * 1000

    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    if len(scores) != len(selected_ids):
        raise RuntimeError("Cross-encoder returned an unexpected score count.")
    if not np.isfinite(scores).all():
        raise RuntimeError("Cross-encoder returned non-finite scores.")

    original_rrf_ranks = {
        paper_id: rank for rank, paper_id in enumerate(selected_ids, start=1)
    }

    scored = []
    for paper_id, score in zip(selected_ids, scores):
        scored.append({
            "arxiv_id": paper_id,
            "title": metadata[paper_id]["title"],
            "abstract": metadata[paper_id]["abstract"],
            "reranker_score": float(score),
            "rrf_score": float(rrf_scores[paper_id]),
            "rrf_rank": original_rrf_ranks[paper_id],
            "bm25_rank": bm25_ranks.get(paper_id),
            "dense_rank": dense_ranks.get(paper_id),
        })

    scored.sort(
        key=lambda item: (-item["reranker_score"], item["arxiv_id"])
    )

    for rank, item in enumerate(scored, start=1):
        item["rerank_rank"] = rank

    return scored, scoring_ms


# ============================================================
# 9. OUTPUT CHECKPOINTS
# ============================================================

def prepare_partial_outputs():
    partial_paths = {}
    handles = {}

    for system, final_path in OUTPUT_PATHS.items():
        final_path.parent.mkdir(parents=True, exist_ok=True)
        partial_path = final_path.with_suffix(final_path.suffix + ".partial")
        if partial_path.exists():
            partial_path.unlink()
        partial_paths[system] = partial_path
        handles[system] = partial_path.open("w", encoding="utf-8")

    return partial_paths, handles


def write_jsonl(handle, record):
    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    handle.flush()


# ============================================================
# 10. MAIN ABSTENTION RETRIEVAL RUN
# ============================================================

def main():
    total_start = time.perf_counter()

    print("10-QUERY ABSTENTION-TEST RETRIEVAL RUN")
    print("Query file:", QUERY_FILE)

    queries = read_queries(QUERY_FILE)
    print("Validated queries:", len(queries))
    print("Query-type distribution:", dict(Counter(q["query_type"] for q in queries)))
    print("Target papers:", len({q['target_arxiv_id'] for q in queries}))

    # Load BM25 index once.
    bm25_retriever = load_bm25_index()

    # Load the dense embedding model once.
    print("\nLoading BGE embedding model...")
    model_start = time.perf_counter()
    embedding_model = SentenceTransformer(MODEL_NAME, device="cpu")
    embedding_model_load_seconds = time.perf_counter() - model_start
    print(f"BGE loaded in {embedding_model_load_seconds:.2f} seconds.")

    # Generate the 10 query embeddings in one batch.
    query_inputs = [QUERY_INSTRUCTION + query["query"] for query in queries]
    print("\nGenerating final query embeddings...")
    embed_start = time.perf_counter()
    query_embeddings = embedding_model.encode(
        query_inputs,
        batch_size=8,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    query_embeddings = np.asarray(query_embeddings, dtype=np.float32)
    embedding_seconds = time.perf_counter() - embed_start

    if query_embeddings.shape != (len(queries), EXPECTED_DIM):
        raise RuntimeError(
            f"Unexpected query embedding shape: {query_embeddings.shape}"
        )
    if not np.isfinite(query_embeddings).all():
        raise RuntimeError("Non-finite query embeddings detected.")

    print("Query embedding matrix:", query_embeddings.shape)
    print(f"Batch embedding time: {embedding_seconds:.3f} seconds.")

    # The query vectors are now stored in query_embeddings. Release the
    # embedding model before loading the cross-encoder to reduce RAM use.
    del embedding_model
    gc.collect()

    # Load cross-encoder once.
    print("\nLoading cross-encoder reranker...")
    reranker_start = time.perf_counter()
    reranker = CrossEncoder(
        RERANKER_NAME,
        device="cpu",
        max_length=RERANK_MAX_LENGTH,
        activation_fn=torch.nn.Identity(),
    )
    reranker_load_seconds = time.perf_counter() - reranker_start
    print(f"Reranker loaded in {reranker_load_seconds:.2f} seconds.")

    # Connect once to PostgreSQL.
    print("\nConnecting to PostgreSQL...")
    connection = connect_database()
    print("PostgreSQL connection successful.")

    partial_paths, handles = prepare_partial_outputs()

    try:
        for index, (query, query_embedding) in enumerate(
            zip(queries, query_embeddings), start=1
        ):
            query_id = query["query_id"]
            query_text = query["query"]
            query_type = query["query_type"]

            print(f"\n{'=' * 18} {query_id} ({index}/{len(queries)}) {'=' * 18}")

            # -----------------------------
            # BM25 top-100
            # -----------------------------
            bm25_start = time.perf_counter()
            bm25_ids, bm25_scores, bm25_token_ms, bm25_score_ms = run_bm25(
                bm25_retriever, query_text
            )
            bm25_metadata_start = time.perf_counter()
            bm25_metadata = fetch_metadata(connection, bm25_ids)
            bm25_metadata_ms = (time.perf_counter() - bm25_metadata_start) * 1000
            bm25_total_ms = (time.perf_counter() - bm25_start) * 1000

            bm25_results = []
            for rank, paper_id in enumerate(bm25_ids, start=1):
                bm25_results.append({
                    "rank": rank,
                    "arxiv_id": paper_id,
                    "title": bm25_metadata[paper_id]["title"],
                    "abstract": bm25_metadata[paper_id]["abstract"],
                    "bm25_score": bm25_scores[paper_id],
                })

            bm25_record = {
                "query_id": query_id,
                "query_type": query_type,
                "query": query_text,
                "target_arxiv_id": query["target_arxiv_id"],
                "requested_detail": query["requested_detail"],
                "detail_absence_basis": query["detail_absence_basis"],
                "method": "bm25",
                "search_configuration": {
                    "bm25_method": BM25_METHOD,
                    "k1": K1,
                    "b": B,
                    "lowercase": LOWERCASE,
                    "stopwords_removed": False,
                    "stemming": False,
                    "token_pattern": TOKEN_PATTERN,
                    "candidate_k": CANDIDATE_K,
                },
                "timing": {
                    "query_tokenization_ms": round(bm25_token_ms, 4),
                    "bm25_scoring_ms": round(bm25_score_ms, 4),
                    "metadata_fetch_ms": round(bm25_metadata_ms, 4),
                    "retrieval_ms": round(bm25_total_ms, 4),
                },
                "results": bm25_results,
            }
            write_jsonl(handles["bm25"], bm25_record)

            # -----------------------------
            # Dense HNSW top-100
            # -----------------------------
            dense_start = time.perf_counter()
            dense_ids, dense_distances, dense_vector_ms = run_dense(
                connection, query_embedding
            )
            dense_metadata_start = time.perf_counter()
            dense_metadata = fetch_metadata(connection, dense_ids)
            dense_metadata_ms = (time.perf_counter() - dense_metadata_start) * 1000
            dense_total_ms = (time.perf_counter() - dense_start) * 1000

            dense_results = []
            for rank, paper_id in enumerate(dense_ids, start=1):
                distance = dense_distances[paper_id]
                dense_results.append({
                    "rank": rank,
                    "arxiv_id": paper_id,
                    "title": dense_metadata[paper_id]["title"],
                    "abstract": dense_metadata[paper_id]["abstract"],
                    "cosine_distance": distance,
                    "cosine_similarity": 1.0 - distance,
                })

            dense_record = {
                "query_id": query_id,
                "query_type": query_type,
                "query": query_text,
                "target_arxiv_id": query["target_arxiv_id"],
                "requested_detail": query["requested_detail"],
                "detail_absence_basis": query["detail_absence_basis"],
                "method": "dense_hnsw",
                "model": MODEL_NAME,
                "search_configuration": {
                    "metric": "cosine",
                    "top_k": CANDIDATE_K,
                    "ef_search": EF_SEARCH,
                    "iterative_scan": HNSW_ITERATIVE_SCAN,
                },
                "timing": {
                    "vector_search_ms": round(dense_vector_ms, 4),
                    "metadata_fetch_ms": round(dense_metadata_ms, 4),
                    "retrieval_ms": round(dense_total_ms, 4),
                },
                "results": dense_results,
            }
            write_jsonl(handles["dense"], dense_record)

            # -----------------------------
            # Hybrid RRF over top-100 lists
            # -----------------------------
            hybrid_start = time.perf_counter()
            fusion_start = time.perf_counter()
            fused_ids, bm25_ranks, dense_ranks, rrf_scores = run_rrf(
                bm25_ids, dense_ids
            )
            fusion_ms = (time.perf_counter() - fusion_start) * 1000
            union_size = len(fused_ids)
            candidate_overlap = len(set(bm25_ids) & set(dense_ids))

            # Metadata is already fetched for both source candidate lists.
            all_metadata = dict(bm25_metadata)
            all_metadata.update(dense_metadata)

            fused_results = []
            for rank, paper_id in enumerate(fused_ids, start=1):
                fused_results.append({
                    "rank": rank,
                    "arxiv_id": paper_id,
                    "title": all_metadata[paper_id]["title"],
                    "abstract": all_metadata[paper_id]["abstract"],
                    "rrf_score": rrf_scores[paper_id],
                    "bm25_rank": bm25_ranks.get(paper_id),
                    "dense_rank": dense_ranks.get(paper_id),
                    "bm25_score": bm25_scores.get(paper_id),
                    "dense_cosine_distance": dense_distances.get(paper_id),
                })

            hybrid_total_ms = (time.perf_counter() - hybrid_start) * 1000

            hybrid_record = {
                "query_id": query_id,
                "query_type": query_type,
                "query": query_text,
                "target_arxiv_id": query["target_arxiv_id"],
                "requested_detail": query["requested_detail"],
                "detail_absence_basis": query["detail_absence_basis"],
                "method": "hybrid_rrf",
                "search_configuration": {
                    "bm25_method": BM25_METHOD,
                    "bm25_k1": K1,
                    "bm25_b": B,
                    "dense_metric": "cosine",
                    "ef_search": EF_SEARCH,
                    "candidate_k_per_system": CANDIDATE_K,
                    "rrf_k": RRF_K,
                    "output_k": OUTPUT_K,
                },
                "candidate_statistics": {
                    "bm25_candidates": len(bm25_ids),
                    "dense_candidates": len(dense_ids),
                    "overlap": candidate_overlap,
                    "union_size": union_size,
                },
                "timing": {
                    "fusion_ms": round(fusion_ms, 4),
                    "fusion_and_formatting_ms": round(hybrid_total_ms, 4),
                },
                "candidate_rankings": {
                    "bm25_top_100": bm25_ids,
                    "dense_top_100": dense_ids,
                },
                "results": fused_results[:OUTPUT_K],
                "top_100_fused": fused_results[:100],
            }
            write_jsonl(handles["hybrid"], hybrid_record)

            # -----------------------------
            # Cross-encoder reranking
            # -----------------------------
            rerank_start = time.perf_counter()
            reranked_candidates, reranker_ms = run_reranker(
                reranker,
                query_text,
                fused_ids,
                all_metadata,
                bm25_ranks,
                dense_ranks,
                rrf_scores,
            )
            rerank_total_ms = (time.perf_counter() - rerank_start) * 1000

            reranked_record = {
                "query_id": query_id,
                "query_type": query_type,
                "query": query_text,
                "target_arxiv_id": query["target_arxiv_id"],
                "requested_detail": query["requested_detail"],
                "detail_absence_basis": query["detail_absence_basis"],
                "method": "hybrid_rrf_cross_encoder",
                "model": RERANKER_NAME,
                "search_configuration": {
                    "bm25_k1": K1,
                    "bm25_b": B,
                    "bm25_method": BM25_METHOD,
                    "dense_metric": "cosine",
                    "ef_search": EF_SEARCH,
                    "candidate_k_per_system": CANDIDATE_K,
                    "rrf_k": RRF_K,
                    "rerank_candidate_k": RERANK_CANDIDATES,
                    "final_k": OUTPUT_K,
                    "max_length": RERANK_MAX_LENGTH,
                },
                "timing": {
                    "reranker_scoring_ms": round(reranker_ms, 4),
                    "total_reranking_ms": round(rerank_total_ms, 4),
                },
                "reranked_candidates": reranked_candidates,
                "results": reranked_candidates[:OUTPUT_K],
            }
            write_jsonl(handles["reranked"], reranked_record)

            print(
                f"BM25: {len(bm25_ids)} candidates | "
                f"Dense: {len(dense_ids)} candidates | "
                f"Overlap: {candidate_overlap} | "
                f"Union: {union_size}"
            )
            print("Hybrid top 5:")
            for item in fused_results[:5]:
                print(
                    f"  {item['rank']}. {item['arxiv_id']} "
                    f"(RRF {item['rrf_score']:.6f}) - {item['title']}"
                )
            target_id = query["target_arxiv_id"]
            target_positions = [
                item["rerank_rank"] for item in reranked_candidates
                if item["arxiv_id"] == target_id
            ]
            if target_positions:
                target_rank = target_positions[0]
                print(
                    f"Target paper {target_id}: rerank rank {target_rank} "
                    f"({'IN' if target_rank <= 5 else 'OUT OF'} top 5)."
                )
            else:
                print(f"WARNING: Target paper {target_id} was not in the reranker candidate set.")

            print("Reranked top 5:")
            for item in reranked_candidates[:5]:
                print(
                    f"  {item['rerank_rank']}. {item['arxiv_id']} "
                    f"(score {item['reranker_score']:.4f}; "
                    f"RRF rank {item['rrf_rank']}) - {item['title']}"
                )
            print(
                f"Completed {query_id}: "
                f"BM25 {bm25_total_ms:.1f} ms | "
                f"Dense {dense_total_ms:.1f} ms | "
                f"Reranker {reranker_ms:.1f} ms"
            )

    finally:
        for handle in handles.values():
            handle.close()
        connection.close()
        print("\nPostgreSQL connection closed.")

    # Only replace abstention outputs after all 10 queries completed.
    for system, partial_path in partial_paths.items():
        partial_path.replace(OUTPUT_PATHS[system])

    total_minutes = (time.perf_counter() - total_start) / 60

    print("\n========== FINAL RETRIEVAL REPORT ==========")
    print("Queries processed:", len(queries))
    print("Output directory:", ABSTENTION_OUTPUT_DIR)
    print("BM25 candidates per query:", CANDIDATE_K)
    print("Dense candidates per query:", CANDIDATE_K)
    print("RRF constant:", RRF_K)
    print("Reranker candidates per query:", RERANK_CANDIDATES)
    print("Final saved results per query:", OUTPUT_K)
    print("HNSW ef_search:", EF_SEARCH)
    print("BGE batch embedding time:", round(embedding_seconds, 3), "seconds")
    print("BGE model load time:", round(embedding_model_load_seconds, 3), "seconds")
    print("Reranker load time:", round(reranker_load_seconds, 3), "seconds")
    print("Total execution time:", round(total_minutes, 2), "minutes")

    print("\nOutput files:")
    for system, path in OUTPUT_PATHS.items():
        print(f"{system}: {path}")

    print("\nSUCCESS: All four retrieval systems completed for all 10 abstention queries.")


if __name__ == "__main__":
    main()
