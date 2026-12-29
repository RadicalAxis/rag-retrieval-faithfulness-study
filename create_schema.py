
import os

import psycopg
from dotenv import load_dotenv

load_dotenv()

DB_CONFIG = {
    "host": os.getenv("PGHOST"),
    "port": int(os.getenv("PGPORT", "5432")),
    "dbname": os.getenv("PGDATABASE"),
    "user": os.getenv("PGUSER"),
    "password": os.getenv("PGPASSWORD"),
}

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS papers (

    arxiv_id TEXT PRIMARY KEY,

    title TEXT NOT NULL,

    abstract TEXT NOT NULL,

    authors TEXT,

    authors_parsed JSONB,

    categories TEXT[] NOT NULL,

    update_date DATE,

    doi TEXT,

    journal_ref TEXT,

    license TEXT,

    abstract_embedding VECTOR(768)

);
"""


def main():

    try:
        with psycopg.connect(**DB_CONFIG) as conn:

            with conn.cursor() as cur:

                # Create the papers table
                cur.execute(CREATE_TABLE_SQL)

                # Confirm that the table exists
                cur.execute("""
                    SELECT COUNT(*)
                    FROM papers;
                """)

                paper_count = cur.fetchone()[0]

                print("Database connection successful!")
                print("Papers table created or already exists.")
                print("Current paper count:", paper_count)

    except psycopg.Error as error:
        print("Database operation failed:")
        print(error)


if __name__ == "__main__":
    main()
