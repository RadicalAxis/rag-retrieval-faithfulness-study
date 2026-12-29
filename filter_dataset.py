
import json
from pathlib import Path

# Input and output files
SOURCE = Path("data/raw/arxiv-metadata-oai-snapshot.json")
OUTPUT = Path("data/processed/arxiv_filtered.jsonl")

TARGET_CATEGORIES = {
    "cs.AI",
    "cs.LG",
    "cs.CL",
    "cs.CV"
}


def normalize_text(text):
    """
    Remove unnecessary whitespace while preserving
    the original words and mathematical notation.
    """
    return " ".join(text.split())


def main():

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    total_records = 0
    matching_records = 0
    retained_records = 0

    duplicate_ids = 0
    missing_required_fields = 0
    malformed_records = 0

    # Store IDs already encountered to detect duplicates.
    seen_ids = set()

    with SOURCE.open("r", encoding="utf-8") as source, \
         OUTPUT.open("w", encoding="utf-8") as output:

        for line in source:

            total_records += 1

            try:
                paper = json.loads(line)

            except json.JSONDecodeError:
                malformed_records += 1
                continue

            # Extract categories
            categories = set(
                (paper.get("categories") or "").split()
            )

            # Keep only papers in our research domain
            if not categories.intersection(TARGET_CATEGORIES):
                continue

            matching_records += 1

            # Extract and normalize required information
            paper_id = (paper.get("id") or "").strip()

            title = normalize_text(
                paper.get("title") or ""
            )

            abstract = normalize_text(
                paper.get("abstract") or ""
            )

            # Validate essential fields
            if not paper_id or not title or not abstract:
                missing_required_fields += 1
                continue

            # Check for duplicate paper IDs
            if paper_id in seen_ids:
                duplicate_ids += 1
                continue

            seen_ids.add(paper_id)

            # Keep only information needed by our application
            cleaned_paper = {
                "id": paper_id,
                "title": title,
                "abstract": abstract,
                "authors": paper.get("authors"),
                "authors_parsed": paper.get("authors_parsed"),
                "categories": sorted(categories),
                "update_date": paper.get("update_date"),
                "doi": paper.get("doi"),
                "journal_ref": paper.get("journal-ref"),
                "license": paper.get("license")
            }

            # Write one JSON object per line
            output.write(
                json.dumps(
                    cleaned_paper,
                    ensure_ascii=False
                ) + "\n"
            )

            retained_records += 1

            if total_records % 200000 == 0:
                print(f"Processed {total_records:,} records...")

    print("\n========== FILTERING REPORT ==========")

    print(f"Total records: {total_records:,}")
    print(f"Matching target categories: {matching_records:,}")
    print(f"Retained records: {retained_records:,}")

    print(f"Duplicate IDs: {duplicate_ids:,}")
    print(f"Missing required fields: {missing_required_fields:,}")
    print(f"Malformed records: {malformed_records:,}")

    print(f"\nOutput saved to: {OUTPUT}")


if __name__ == "__main__":
    main()
