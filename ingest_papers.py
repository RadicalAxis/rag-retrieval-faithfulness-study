
import json
import os
from pathlib import Path
from time import perf_counter

import psycopg
from psycopg.types.json import Jsonb
from dotenv import load_dotenv


# Load database configuration
load_dotenv()

DB_CONFIG = {
    "host": os.getenv("PGHOST"),
    "port": int(os.getenv("PGPORT", "5432")),
    "dbname": os.getenv("PGDATABASE"),
    "user": os.getenv("PGUSER"),
    "password": os.getenv("PGPASSWORD"),
}

SOURCE = Path("data/processed/arxiv_filtered.jsonl")

BATCH_REPORT_INTERVAL = 50_000

COPY_SQL = """
COPY papers (
    arxiv_id,
    title,
    abstract,
    authors,
    authors_parsed,
    categories,
    update_date,
    doi,
    journal_ref,
    license
)
FROM STDIN
"""


def main():

    if not SOURCE.exists():
        raise FileNotFoundError(f"Dataset not found: {SOURCE}")

    total_written = 0
    start = perf_counter()

    print("Starting paper ingestion...")
    print(f"Source: {SOURCE}")

    try:

        # Open a database connection.
        # The transaction commits when this context exits successfully.
        with psycopg.connect(**DB_CONFIG) as conn:

            with conn.cursor() as cur:

                # Prevent accidental duplicate imports.
                cur.execute("SELECT COUNT(*) FROM papers")

                existing_count = cur.fetchone()[0]

                if existing_count != 0:
                    raise RuntimeError(
                        f"Table already contains {existing_count:,} "
                        "papers. Refusing to import again."
                    )

                print("\nDatabase connection successful.")
                print("Beginning bulk import...")

                # COPY streams records into PostgreSQL.
                with cur.copy(COPY_SQL) as copy:

                    with SOURCE.open("r", encoding="utf-8") as file:

                        for line_number, line in enumerate(file, start=1):

                            if not line.strip():
                                continue

                            paper = json.loads(line)

                            # Convert JSON author information into
                            # a PostgreSQL-compatible JSONB value.
                            authors_parsed = paper.get("authors_parsed")

                            if authors_parsed is not None:
                                authors_parsed = Jsonb(authors_parsed)

                            row = (
                                paper["id"],
                                paper["title"],
                                paper["abstract"],
                                paper.get("authors"),
                                authors_parsed,
                                paper.get("categories", []),
                                paper.get("update_date"),
                                paper.get("doi"),
                                paper.get("journal_ref"),
                                paper.get("license"),
                            )

                            copy.write_row(row)

                            total_written += 1

                            if total_written % BATCH_REPORT_INTERVAL == 0:
                                elapsed = perf_counter() - start

                                print(
                                    f"Imported {total_written:,} papers | "
                                    f"Elapsed: {elapsed:.1f}s"
                                )

                # Verify the records inside this transaction.
                cur.execute("SELECT COUNT(*) FROM papers")

                database_count = cur.fetchone()[0]

                if database_count != total_written:
                    raise RuntimeError(
                        f"Count mismatch! Imported: {total_written:,}, "
                        f"Database: {database_count:,}"
                    )

        # Reaching here means the transaction committed successfully.
        elapsed = perf_counter() - start

        print("\n========== INGESTION COMPLETE ==========")
        print(f"Records imported: {total_written:,}")
        print(f"Time taken: {elapsed:.2f} seconds")
        print(f"Average speed: {total_written / elapsed:.2f} papers/sec")
        print("Database transaction committed successfully.")

    except Exception as error:
        print("\nINGESTION FAILED")
        print("Error:", error)
        raise


if __name__ == "__main__":
    main()
