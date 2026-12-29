import os
import time
from pathlib import Path

import numpy as np
import psycopg

from dotenv import load_dotenv
from pgvector import Vector
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer


# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_NAME = "BAAI/bge-base-en-v1.5"

QUERY_INSTRUCTION = (
    "Represent this sentence for searching relevant passages: "
)

TOP_K = 5

# Number of candidates explored during HNSW search.
EF_SEARCH = 40


# ==================================================
# 2. LOAD DATABASE CREDENTIALS
# ==================================================

load_dotenv(BASE_DIR / ".env")

required_vars = [
    "PGDATABASE",
    "PGUSER",
    "PGPASSWORD"
]

missing_vars = [
    var for var in required_vars
    if not os.getenv(var)
]

if missing_vars:
    raise RuntimeError(
        f"Missing environment variables in .env: {missing_vars}"
    )


# ==================================================
# 3. GET USER QUERY
# ==================================================

query_text = input(
    "Enter your research question: "
).strip()

if not query_text:
    query_text = (
        "How does multi-head self-attention allow "
        "Transformers to capture different relationships "
        "between tokens?"
    )

print("\nResearch question:", query_text)


# ==================================================
# 4. LOAD BGE MODEL
# ==================================================

print("\nLoading embedding model...")

model_start = time.perf_counter()

model = SentenceTransformer(
    MODEL_NAME,
    device="cpu"
)

model_load_time = time.perf_counter() - model_start

print(
    f"Model loaded in {model_load_time:.2f} seconds."
)


# ==================================================
# 5. GENERATE QUERY EMBEDDING
# ==================================================

print("\nGenerating query embedding...")

embedding_start = time.perf_counter()

query_with_instruction = (
    QUERY_INSTRUCTION + query_text
)

query_embedding = model.encode(
    [query_with_instruction],
    convert_to_numpy=True,
    normalize_embeddings=True,
    show_progress_bar=False
)[0]

query_embedding = np.asarray(
    query_embedding,
    dtype=np.float32
)

if query_embedding.shape != (768,):
    raise RuntimeError(
        f"Unexpected query embedding shape: "
        f"{query_embedding.shape}"
    )

if not np.isfinite(query_embedding).all():
    raise RuntimeError(
        "Query embedding contains non-finite values."
    )

embedding_time = time.perf_counter() - embedding_start

print("Embedding shape:", query_embedding.shape)
print(
    "Embedding norm:",
    round(float(np.linalg.norm(query_embedding)), 4)
)

print(
    f"Embedding generated in {embedding_time:.3f} seconds."
)


# ==================================================
# 6. CONNECT TO POSTGRESQL
# ==================================================

print("\nConnecting to PostgreSQL...")

conn = psycopg.connect(
    host=os.getenv("PGHOST", "localhost"),
    port=int(os.getenv("PGPORT", "5432")),
    dbname=os.getenv("PGDATABASE"),
    user=os.getenv("PGUSER"),
    password=os.getenv("PGPASSWORD")
)

register_vector(conn)

print("Database connection successful.")


# ==================================================
# 7. PREPARE VECTOR SEARCH
# ==================================================

query_vector = Vector(query_embedding.tolist())

search_sql = """
    SELECT
        arxiv_id,
        title,
        abstract,
        abstract_embedding <=> %s AS cosine_distance

    FROM papers

    ORDER BY abstract_embedding <=> %s

    LIMIT %s;
"""


try:

    # Set the HNSW query-time search breadth.
    conn.execute(
        f"SET hnsw.ef_search = {EF_SEARCH}"
    )

    # ==================================================
    # 8. INSPECT QUERY EXECUTION PLAN
    # ==================================================

    print("\nChecking PostgreSQL query plan...")

    explain_sql = """
        EXPLAIN (ANALYZE, BUFFERS)

        SELECT
            arxiv_id,
            title,
            abstract,
            abstract_embedding <=> %s AS cosine_distance

        FROM papers

        ORDER BY abstract_embedding <=> %s

        LIMIT %s;
    """

    with conn.cursor() as cur:

        cur.execute(
            explain_sql,
            (query_vector, query_vector, TOP_K)
        )

        plan_rows = cur.fetchall()

    plan_text = "\n".join(
        row[0] for row in plan_rows
    )

    print("\n========== QUERY PLAN ==========")
    print(plan_text)

    if "papers_embedding_hnsw_idx" in plan_text:
        print("\nHNSW INDEX IS BEING USED.")

    elif "Seq Scan" in plan_text:
        print(
            "\nWARNING: PostgreSQL chose a sequential scan."
        )

    else:
        print(
            "\nCould not identify the index scan automatically."
        )


    # ==================================================
    # 9. EXECUTE VECTOR SEARCH
    # ==================================================

    print("\nRetrieving nearest papers...")

    search_start = time.perf_counter()

    with conn.cursor() as cur:

        cur.execute(
            search_sql,
            (query_vector, query_vector, TOP_K)
        )

        results = cur.fetchall()

    search_time = time.perf_counter() - search_start


    # ==================================================
    # 10. DISPLAY RESULTS
    # ==================================================

    print("\n========== SEARCH RESULTS ==========")

    if not results:
        print("No papers found.")

    else:

        for rank, result in enumerate(results, start=1):

            arxiv_id, title, abstract, distance = result

            distance = float(distance)

            similarity = 1.0 - distance

            print(f"\nRank: {rank}")
            print(f"arXiv ID: {arxiv_id}")
            print(f"Title: {title}")

            print(
                f"Cosine distance: {distance:.4f}"
            )

            print(
                f"Cosine similarity: {similarity:.4f}"
            )

            print("\nAbstract:")
            print(abstract[:650].strip())

            print("-" * 70)


    # ==================================================
    # 11. EXECUTION SUMMARY
    # ==================================================

    print("\n========== EXECUTION SUMMARY ==========")

    print("Model:", MODEL_NAME)
    print("Device: CPU")
    print("Top K:", TOP_K)
    print("HNSW ef_search:", EF_SEARCH)

    print(
        "Model loading time:",
        round(model_load_time, 3),
        "seconds"
    )

    print(
        "Query embedding time:",
        round(embedding_time, 3),
        "seconds"
    )

    print(
        "Database retrieval time:",
        round(search_time * 1000, 3),
        "milliseconds"
    )

    print("Results returned:", len(results))


finally:

    conn.close()
    print("\nDatabase connection closed.")