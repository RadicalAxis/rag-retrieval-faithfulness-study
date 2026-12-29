import os
import time
from pathlib import Path

import numpy as np
import psycopg
from dotenv import load_dotenv
from pgvector import Vector
from pgvector.psycopg import register_vector


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

EMBEDDING_DIR = BASE_DIR / "data" / "embeddings" / "full"

EXPECTED_TOTAL = 644004
EXPECTED_SHARDS = 129
SHARD_SIZE = 5000
EXPECTED_DIM = 768

load_dotenv(BASE_DIR / ".env")


# ==========================================
# DATABASE CONNECTION
# ==========================================

required_vars = ["PGDATABASE", "PGUSER", "PGPASSWORD"]

missing_vars = [
    var for var in required_vars
    if not os.getenv(var)
]

if missing_vars:
    raise RuntimeError(
        f"Missing environment variables in .env: {missing_vars}"
    )

conn = psycopg.connect(
    host=os.getenv("PGHOST", "localhost"),
    port=int(os.getenv("PGPORT", "5432")),
    dbname=os.getenv("PGDATABASE"),
    user=os.getenv("PGUSER"),
    password=os.getenv("PGPASSWORD")
)

register_vector(conn)


# ==========================================
# IMPORT
# ==========================================

total_updated = 0
total_already_present = 0

start_time = time.perf_counter()

try:

    # Check the existing papers table.
    with conn.cursor() as cur:
        cur.execute("""
            SELECT
                COUNT(*),
                COUNT(abstract_embedding)
            FROM papers
        """)

        total_papers, embedded_papers = cur.fetchone()

    conn.commit()

    print("Database connection successful.")
    print("Total papers:", total_papers)
    print("Already embedded:", embedded_papers)

    if total_papers != EXPECTED_TOTAL:
        raise RuntimeError(
            f"Expected {EXPECTED_TOTAL} papers, "
            f"but database contains {total_papers}."
        )

    # Temporary staging table for one shard at a time.
    conn.execute("""
        CREATE TEMP TABLE embedding_staging (
            arxiv_id TEXT PRIMARY KEY,
            embedding VECTOR(768) NOT NULL
        )
    """)

    conn.commit()

    print("\nStarting embedding import...")
    print("Embedding directory:", EMBEDDING_DIR)

    if not EMBEDDING_DIR.exists():
        raise FileNotFoundError(
            f"Embedding directory not found: {EMBEDDING_DIR}"
        )

    # Process each shard.
    for shard_index in range(EXPECTED_SHARDS):

        shard_path = (
            EMBEDDING_DIR /
            f"embeddings_{shard_index:04d}.npz"
        )

        if not shard_path.exists():
            raise FileNotFoundError(
                f"Missing shard: {shard_path}"
            )

        # Load one shard into memory.
        with np.load(shard_path, allow_pickle=False) as data:

            ids = data["arxiv_ids"].astype(str)
            embeddings = data["embeddings"].astype(np.float32)

        expected_rows = min(
            SHARD_SIZE,
            EXPECTED_TOTAL - shard_index * SHARD_SIZE
        )

        # Validate the shard.
        if len(ids) != expected_rows:
            raise RuntimeError(
                f"Unexpected number of IDs in shard {shard_index}"
            )

        if embeddings.shape != (
            expected_rows, EXPECTED_DIM
        ):
            raise RuntimeError(
                f"Unexpected embedding shape in shard {shard_index}: "
                f"{embeddings.shape}"
            )

        if not np.isfinite(embeddings).all():
            raise RuntimeError(
                f"Non-finite embeddings in shard {shard_index}"
            )

        # Each shard is committed independently.
        with conn.transaction():

            with conn.cursor() as cur:

                # Clear the previous shard from staging.
                cur.execute("TRUNCATE embedding_staging")

                # Bulk-load vectors into the staging table.
                with cur.copy("""
                    COPY embedding_staging
                    (arxiv_id, embedding)
                    FROM STDIN WITH (FORMAT BINARY)
                """) as copy:

                    copy.set_types(["text", "vector"])

                    for paper_id, embedding in zip(
                        ids, embeddings
                    ):
                        copy.write_row((
                            str(paper_id),
                            Vector(embedding)
                        ))

                # Ensure every staged ID exists in papers.
                cur.execute("""
                    SELECT COUNT(*)
                    FROM embedding_staging s
                    LEFT JOIN papers p
                        ON p.arxiv_id = s.arxiv_id
                    WHERE p.arxiv_id IS NULL
                """)

                unmatched = cur.fetchone()[0]

                if unmatched != 0:
                    raise RuntimeError(
                        f"{unmatched} paper IDs in shard "
                        f"{shard_index} do not exist in papers."
                    )

                # Update only records that do not already have
                # an embedding. This makes reruns safe.
                cur.execute("""
                    UPDATE papers AS p
                    SET abstract_embedding = s.embedding
                    FROM embedding_staging AS s
                    WHERE p.arxiv_id = s.arxiv_id
                      AND p.abstract_embedding IS NULL
                """)

                updated = cur.rowcount

                # Verify that every staged paper now has a vector.
                cur.execute("""
                    SELECT COUNT(*)
                    FROM embedding_staging s
                    JOIN papers p
                        ON p.arxiv_id = s.arxiv_id
                    WHERE p.abstract_embedding IS NULL
                """)

                remaining_null = cur.fetchone()[0]

                if remaining_null != 0:
                    raise RuntimeError(
                        f"{remaining_null} embeddings remain NULL "
                        f"in shard {shard_index}."
                    )

        # Transaction committed successfully.
        already_present = len(ids) - updated

        total_updated += updated
        total_already_present += already_present

        elapsed = time.perf_counter() - start_time

        print(
            f"Shard {shard_index + 1}/{EXPECTED_SHARDS} complete | "
            f"Updated: {updated:,} | "
            f"Already present: {already_present:,} | "
            f"Elapsed: {elapsed / 60:.1f} min"
        )

    # ==========================================
    # FINAL VERIFICATION
    # ==========================================

    with conn.cursor() as cur:

        cur.execute("""
            SELECT
                COUNT(*),
                COUNT(abstract_embedding)
            FROM papers
        """)

        total_papers, embedded_papers = cur.fetchone()

    conn.commit()

    print("\n========== IMPORT REPORT ==========")

    print("Total papers:", total_papers)
    print("Total embedded papers:", embedded_papers)
    print("Newly imported vectors:", total_updated)
    print("Previously populated vectors:", total_already_present)

    print(
        "Execution time (minutes):",
        round((time.perf_counter() - start_time) / 60, 2)
    )

    if (
        total_papers == EXPECTED_TOTAL
        and embedded_papers == EXPECTED_TOTAL
    ):
        print("\nSUCCESS: All papers have embeddings.")

    else:
        raise RuntimeError(
            "Final verification failed. "
            "Some papers are still missing embeddings."
        )

finally:
    conn.close()