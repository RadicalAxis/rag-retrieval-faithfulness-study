"""Generate the fixed 20-answer RQ2 sample using Gemini Helium.

- Uses a stratified sample of 20 queries: 5 direct, 5 conceptual, 3 vague,
  3 acronym-heavy, and 4 multi-topic.
- Includes Q001, the already generated pilot answer, in the 20-query sample.
- Uses the same five reranked abstracts, prompt, model, and generation settings
  as the Q001 pilot.
- Saves one auditable JSON file per query.
- Resumes safely: existing successful answer files are validated and skipped.
- Uses an explicit 120-second HTTP timeout so a request cannot block indefinitely.
- Uses one SDK attempt per HTTP call; the script controls retries for selected
  transient server errors.
- Stops on the first exhausted API or data error so the user can rerun safely.
"""

import json
import os
import random
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
EVAL_DIR = BASE_DIR / "data" / "evaluation"

QUERY_FILE = EVAL_DIR / "final_queries.jsonl"
RERANKED_RESULTS_FILE = EVAL_DIR / "final_reranked_results.jsonl"
PILOT_FILE = EVAL_DIR / "answer_generation_pilot_Q001.json"

OUTPUT_DIR = EVAL_DIR / "rq2_answers"
MANIFEST_FILE = OUTPUT_DIR / "rq2_sample_manifest.json"

MODEL_NAME = "gemini-helium"
THINKING_LEVEL = "low"
MAX_OUTPUT_TOKENS = 2048
NUM_EVIDENCE_PAPERS = 5
REQUEST_DELAY_SECONDS = 15
API_REQUEST_TIMEOUT_MS = 120_000  # 120 seconds per HTTP request

# Retry only temporary server-side failures. A 429 may indicate a daily quota
# limit, so the script leaves that decision to the user instead of retrying.
MAX_API_ATTEMPTS = 4  # 1 initial attempt + up to 3 retries
INITIAL_RETRY_DELAY_SECONDS = 20
RETRYABLE_HTTP_STATUS_CODES = {408, 500, 502, 503, 504, 529}

# The target sample mirrors the original query-type distribution.
SAMPLE_QUOTAS = {
    "direct": 5,
    "conceptual": 5,
    "vague": 3,
    "acronym_heavy": 3,
    "multi_topic": 4,
}
SAMPLE_SEED = 20261228
PILOT_QUERY_ID = "Q001"


# ============================================================
# 2. PROMPT: KEEP IDENTICAL TO THE Q001 PILOT
# ============================================================

SYSTEM_INSTRUCTION = """
You are an academic research assistant participating in a research experiment
about citation faithfulness in retrieval-augmented generation systems.

Answer the research question using ONLY the five paper titles and abstracts
provided in the user's message. Treat these abstracts as the complete evidence
available to you. You have NOT read the full papers.

Rules:
1. Do not use external sources, web search, or unsupported background knowledge.
2. Make factual claims only when they are supported by one or more supplied
   abstracts.
3. Cite every substantive factual claim inline using this exact format:
   [arXiv:IDENTIFIER]
4. Only cite arXiv identifiers that appear in the supplied evidence.
5. Do not invent paper titles, identifiers, methods, results, or conclusions.
6. If the abstracts do not contain enough evidence to answer part of the
   question, explicitly state that the supplied abstracts do not establish it.
7. Do not imply that you inspected the full papers.
8. Write a focused answer of approximately 120-200 words. Use prose, not a
   table. It is acceptable to give a shorter answer when the evidence is limited.
""".strip()


# ============================================================
# 3. GENERAL FILE AND DATA HELPERS
# ============================================================


def query_id_sort_key(query_id: str) -> int:
    """Sort IDs numerically: Q2 comes before Q10."""
    try:
        return int(query_id[1:])
    except (ValueError, TypeError, IndexError) as exc:
        raise ValueError(f"Unexpected query ID format: {query_id!r}") from exc


def load_jsonl(path: Path) -> list[dict]:
    """Read a JSONL file, parsing one JSON object per non-empty line."""
    if not path.exists():
        raise FileNotFoundError(
            f"Required file was not found:\n{path}\n"
            "Check that this script is in the project root and that the final "
            "retrieval outputs are in data/evaluation/."
        )

    records = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path.name}, line {line_number}: {exc}"
                ) from exc
            if not isinstance(record, dict):
                raise ValueError(
                    f"Expected a JSON object in {path.name}, line {line_number}."
                )
            records.append(record)
    return records


def build_unique_record_map(records: list[dict], source_name: str) -> dict:
    """Index records by query_id and reject missing or duplicate IDs."""
    indexed = {}
    for record in records:
        query_id = record.get("query_id")
        if not query_id:
            raise ValueError(f"A record in {source_name} has no query_id.")
        if query_id in indexed:
            raise ValueError(f"Duplicate {query_id} found in {source_name}.")
        indexed[query_id] = record
    return indexed


def write_json_atomically(path: Path, payload: dict) -> None:
    """Write to a temporary file first, then rename to avoid partial JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
        file.write("\n")
    temporary_path.replace(path)


def load_or_create_manifest(selected_records: list[dict]) -> dict:
    """Persist the exact sample so later reruns use the same 20 queries."""
    manifest = {
        "experiment": "RQ2 citation-faithfulness answer generation",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "selection_method": "Stratified random sample by query_type",
        "selection_seed": SAMPLE_SEED,
        "pilot_query_included": PILOT_QUERY_ID,
        "pilot_note": (
            "Q001 was used as a single-answer pilot to inspect the generation "
            "workflow and refine the claim-annotation procedure. It is included "
            "in the 20-answer sample; disclose this in the research report."
        ),
        "quotas": SAMPLE_QUOTAS,
        "selected_queries": [
            {
                "query_id": record["query_id"],
                "query_type": record["query_type"],
                "query": record["query"],
            }
            for record in selected_records
        ],
    }

    if MANIFEST_FILE.exists():
        with MANIFEST_FILE.open("r", encoding="utf-8") as file:
            existing = json.load(file)
        existing_ids = [item["query_id"] for item in existing.get("selected_queries", [])]
        expected_ids = [item["query_id"] for item in manifest["selected_queries"]]
        if existing_ids != expected_ids:
            raise ValueError(
                "An existing sample manifest has a different query selection. "
                f"Existing: {existing_ids}; expected: {expected_ids}. "
                "Do not overwrite it automatically; inspect the manifest first."
            )
        return existing

    write_json_atomically(MANIFEST_FILE, manifest)
    return manifest


# ============================================================
# 4. STRATIFIED QUERY SELECTION
# ============================================================


def select_queries(query_records: list[dict]) -> list[dict]:
    """Select 20 queries while preserving the specified query-type counts."""
    groups = {query_type: [] for query_type in SAMPLE_QUOTAS}

    for record in query_records:
        query_type = record.get("query_type")
        if query_type in groups:
            groups[query_type].append(record)

    for query_type, required_count in SAMPLE_QUOTAS.items():
        if len(groups[query_type]) < required_count:
            raise ValueError(
                f"Not enough {query_type} queries: found {len(groups[query_type])}, "
                f"need {required_count}."
            )

    rng = random.Random(SAMPLE_SEED)
    selected = []

    for query_type, required_count in SAMPLE_QUOTAS.items():
        candidates = sorted(
            groups[query_type],
            key=lambda record: query_id_sort_key(record["query_id"]),
        )

        if query_type == "direct":
            pilot_matches = [r for r in candidates if r["query_id"] == PILOT_QUERY_ID]
            if len(pilot_matches) != 1:
                raise ValueError(
                    f"Expected exactly one direct pilot query {PILOT_QUERY_ID}."
                )
            remaining = [r for r in candidates if r["query_id"] != PILOT_QUERY_ID]
            chosen = [pilot_matches[0]] + rng.sample(remaining, required_count - 1)
        else:
            chosen = rng.sample(candidates, required_count)

        selected.extend(chosen)

    return sorted(selected, key=lambda record: query_id_sort_key(record["query_id"]))


# ============================================================
# 5. BUILD THE FIVE-PAPER EVIDENCE PROMPT
# ============================================================


def prepare_top_papers(reranked_record: dict, query_id: str) -> list[dict]:
    """Validate and return the five highest-ranked cross-encoder results."""
    results = reranked_record.get("results")
    if not isinstance(results, list) or len(results) < NUM_EVIDENCE_PAPERS:
        raise ValueError(
            f"Expected at least {NUM_EVIDENCE_PAPERS} reranked results for {query_id}."
        )

    top_results = sorted(
        results,
        key=lambda item: int(item.get("rerank_rank", 10**9)),
    )[:NUM_EVIDENCE_PAPERS]

    papers = []
    seen_ids = set()
    for expected_rank, item in enumerate(top_results, start=1):
        required_fields = ("arxiv_id", "title", "abstract")
        if any(not str(item.get(field, "")).strip() for field in required_fields):
            raise ValueError(
                f"A top-five result for {query_id} is missing an arxiv_id, "
                "title, or abstract."
            )

        arxiv_id = str(item["arxiv_id"]).strip()
        if arxiv_id in seen_ids:
            raise ValueError(f"Duplicate arXiv ID for {query_id}: {arxiv_id}")
        seen_ids.add(arxiv_id)

        papers.append({
            "rank": expected_rank,
            "arxiv_id": arxiv_id,
            "title": str(item["title"]).strip(),
            "abstract": str(item["abstract"]).strip(),
            "rerank_rank_in_source": item.get("rerank_rank"),
        })

    return papers


def build_evidence_block(papers: list[dict]) -> str:
    """Turn the five paper dictionaries into a readable text block."""
    blocks = []
    for paper in papers:
        blocks.append(
            f"[Evidence {paper['rank']} | arXiv:{paper['arxiv_id']}]\n"
            f"Title: {paper['title']}\n"
            f"Abstract: {paper['abstract']}"
        )
    return "\n\n".join(blocks)


def build_user_prompt(query: str, papers: list[dict]) -> str:
    """Build the same user-prompt structure used for the Q001 pilot."""
    evidence = build_evidence_block(papers)
    return (
        "RESEARCH QUESTION\n"
        f"{query}\n\n"
        "RETRIEVED PAPER EVIDENCE\n"
        "The following are the five highest-ranked papers from the fixed "
        "Hybrid RRF + cross-encoder reranking retrieval pipeline.\n\n"
        f"{evidence}\n\n"
        "TASK\n"
        "Answer the research question using the system instructions. "
        "Cite supported claims with the supplied arXiv identifiers."
    )


# ============================================================
# 6. GEMINI RESPONSE EXTRACTION AND GENERATION
# ============================================================


def get_http_status_code(exc: Exception):
    """Best-effort extraction of an HTTP status from a Google SDK exception."""
    for attribute_name in ("code", "status_code"):
        value = getattr(exc, attribute_name, None)
        if isinstance(value, int):
            return value
        if isinstance(value, str) and value.isdigit():
            return int(value)

    # SDK error messages commonly include text such as "Error code: 503".
    match = re.search(r"Error code:\s*(\d{3})", str(exc), flags=re.IGNORECASE)
    if match:
        return int(match.group(1))
    return None


def create_interaction_with_retry(client, user_prompt: str, query_id: str):
    """Call Gemini, retrying temporary server errors with exponential backoff."""
    for attempt in range(1, MAX_API_ATTEMPTS + 1):
        try:
            return client.interactions.create(
                model=MODEL_NAME,
                system_instruction=SYSTEM_INSTRUCTION,
                input=user_prompt,
                generation_config={
                    "thinking_level": THINKING_LEVEL,
                    "max_output_tokens": MAX_OUTPUT_TOKENS,
                },
                store=False,
            )
        except Exception as exc:
            status_code = get_http_status_code(exc)
            can_retry = status_code in RETRYABLE_HTTP_STATUS_CODES
            is_last_attempt = attempt == MAX_API_ATTEMPTS

            if not can_retry or is_last_attempt:
                raise

            wait_seconds = INITIAL_RETRY_DELAY_SECONDS * (2 ** (attempt - 1))
            print(
                f"Temporary Gemini server error for {query_id} "
                f"(HTTP {status_code}; attempt {attempt}/{MAX_API_ATTEMPTS}). "
                f"Retrying in {wait_seconds} seconds..."
            )
            time.sleep(wait_seconds)


def extract_interaction_text(interaction) -> str:
    """Extract final text from the Interactions API response."""
    output_text = getattr(interaction, "output_text", None)
    if isinstance(output_text, str) and output_text.strip():
        return output_text.strip()

    collected_text = []
    for step in getattr(interaction, "steps", None) or []:
        if getattr(step, "type", None) != "model_output":
            continue
        for content in getattr(step, "content", None) or []:
            if getattr(content, "type", None) == "text":
                text_value = getattr(content, "text", None)
                if isinstance(text_value, str) and text_value.strip():
                    collected_text.append(text_value.strip())
    return "\n".join(collected_text).strip()


def summarize_interaction(interaction) -> dict:
    """Collect non-sensitive metadata to diagnose an empty response."""
    summary = {
        "status": getattr(interaction, "status", None),
        "interaction_id": getattr(interaction, "id", None),
        "step_count": 0,
        "steps": [],
    }

    steps = getattr(interaction, "steps", None) or []
    summary["step_count"] = len(steps)
    for index, step in enumerate(steps, start=1):
        step_info = {
            "index": index,
            "type": getattr(step, "type", None),
            "content_types": [],
            "text_character_counts": [],
        }
        for content in getattr(step, "content", None) or []:
            step_info["content_types"].append(getattr(content, "type", None))
            text_value = getattr(content, "text", None)
            if isinstance(text_value, str):
                step_info["text_character_counts"].append(len(text_value))
        summary["steps"].append(step_info)
    return summary


def generate_one_answer(client, query_record: dict, reranked_record: dict) -> dict:
    """Generate one answer and return a complete auditable JSON record."""
    query_id = query_record["query_id"]
    query_text = str(query_record.get("query", "")).strip()
    if not query_text:
        raise ValueError(f"The query text for {query_id} is empty.")

    reranked_query = str(reranked_record.get("query", "")).strip()
    if reranked_query != query_text:
        raise ValueError(
            f"Query text mismatch for {query_id} between the query file "
            "and reranked retrieval results."
        )

    papers = prepare_top_papers(reranked_record, query_id)
    user_prompt = build_user_prompt(query_text, papers)

    interaction = create_interaction_with_retry(client, user_prompt, query_id)

    answer_text = extract_interaction_text(interaction)
    if not answer_text:
        diagnostic = summarize_interaction(interaction)
        raise RuntimeError(
            f"Gemini returned no text for {query_id}. Diagnostics: "
            + json.dumps(diagnostic, ensure_ascii=False)
        )

    return {
        "query_id": query_id,
        "query_type": query_record.get("query_type"),
        "query": query_text,
        "retrieval_method": "hybrid_rrf_cross_encoder",
        "retrieval_model": reranked_record.get("model"),
        "number_of_evidence_papers": len(papers),
        "evidence_papers": papers,
        "generator_provider": "Google Gemini API",
        "generator_model": MODEL_NAME,
        "generation_config": {
            "thinking_level": THINKING_LEVEL,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
        },
        "system_instruction": SYSTEM_INSTRUCTION,
        "user_prompt": user_prompt,
        "generated_answer": answer_text,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "interaction_id": getattr(interaction, "id", None),
        "server_side_storage": False,
    }


# ============================================================
# 7. MAIN WORKFLOW
# ============================================================


def main() -> int:
    load_dotenv(BASE_DIR / ".env")
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print("ERROR: GEMINI_API_KEY was not found in the project's .env file.")
        print("Do not paste the API key into this script or share it in chat.")
        return 1

    try:
        query_records = load_jsonl(QUERY_FILE)
        reranked_records = load_jsonl(RERANKED_RESULTS_FILE)
        queries_by_id = build_unique_record_map(query_records, QUERY_FILE.name)
        reranked_by_id = build_unique_record_map(
            reranked_records, RERANKED_RESULTS_FILE.name
        )

        selected_records = select_queries(query_records)
        if len(selected_records) != 20:
            raise ValueError(f"Expected 20 selected queries, found {len(selected_records)}.")

        # Validate that every selected query has a corresponding reranking record.
        for record in selected_records:
            query_id = record["query_id"]
            if query_id not in reranked_by_id:
                raise ValueError(f"No reranked retrieval record exists for {query_id}.")

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        load_or_create_manifest(selected_records)

        # Q001 was already generated. Validate and copy it into the common folder.
        if not PILOT_FILE.exists():
            raise FileNotFoundError(
                f"The Q001 pilot record is missing:\n{PILOT_FILE}\n"
                "Keep the previously generated pilot JSON in data/evaluation/."
            )
        with PILOT_FILE.open("r", encoding="utf-8") as file:
            pilot_record = json.load(file)

        if pilot_record.get("query_id") != PILOT_QUERY_ID:
            raise ValueError("The pilot JSON does not contain query_id Q001.")
        if pilot_record.get("query") != queries_by_id[PILOT_QUERY_ID].get("query"):
            raise ValueError("The saved Q001 pilot question does not match final_queries.jsonl.")
        if pilot_record.get("generator_model") != MODEL_NAME:
            raise ValueError("The Q001 pilot was generated with a different model.")
        if pilot_record.get("generation_config") != {
            "thinking_level": THINKING_LEVEL,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
        }:
            raise ValueError("The Q001 pilot generation settings do not match this run.")
        if pilot_record.get("retrieval_method") != "hybrid_rrf_cross_encoder":
            raise ValueError("The Q001 pilot uses a different retrieval method.")
        if len(pilot_record.get("evidence_papers", [])) != NUM_EVIDENCE_PAPERS:
            raise ValueError("The Q001 pilot does not contain exactly five evidence papers.")

        # Confirm that Q001 used the exact same top-five evidence saved by the
        # final reranking run. This prevents silently mixing retrieval versions.
        expected_pilot_papers = prepare_top_papers(
            reranked_by_id[PILOT_QUERY_ID], PILOT_QUERY_ID
        )
        pilot_ids = [p.get("arxiv_id") for p in pilot_record["evidence_papers"]]
        expected_pilot_ids = [p["arxiv_id"] for p in expected_pilot_papers]
        if pilot_ids != expected_pilot_ids:
            raise ValueError(
                "The Q001 pilot evidence does not match the current final reranked "
                f"top five. Pilot IDs: {pilot_ids}; current IDs: {expected_pilot_ids}."
            )

        pilot_output = OUTPUT_DIR / f"{PILOT_QUERY_ID}.json"
        if pilot_output.exists():
            with pilot_output.open("r", encoding="utf-8") as file:
                existing_pilot = json.load(file)
            if (
                existing_pilot.get("query_id") != PILOT_QUERY_ID
                or existing_pilot.get("generated_answer") != pilot_record.get("generated_answer")
                or existing_pilot.get("evidence_papers") != pilot_record.get("evidence_papers")
            ):
                raise ValueError(
                    f"An existing Q001 file differs from the pilot record: {pilot_output}"
                )
        else:
            shutil.copy2(PILOT_FILE, pilot_output)

        print("RQ2 ANSWER GENERATION: 20-QUERY SAMPLE")
        print(f"Model: {MODEL_NAME}")
        print(f"Thinking level: {THINKING_LEVEL}")
        print(f"Maximum output tokens: {MAX_OUTPUT_TOKENS}")
        print(f"Evidence papers per query: {NUM_EVIDENCE_PAPERS}")
        print("Retrieval: Hybrid RRF + cross-encoder reranker")
        print("Query-type distribution:")
        for query_type, count in SAMPLE_QUOTAS.items():
            print(f"  {query_type}: {count}")
        print("Selected query IDs:")
        print("  " + ", ".join(r["query_id"] for r in selected_records))
        print(f"Q001 pilot included from existing file: {pilot_output}")

        # Validate existing answer files before skipping them. This makes
        # resuming safe without silently accepting a mismatched query or model.
        for record in selected_records:
            query_id = record["query_id"]
            answer_path = OUTPUT_DIR / f"{query_id}.json"
            if not answer_path.exists():
                continue
            with answer_path.open("r", encoding="utf-8") as file:
                saved_answer = json.load(file)
            if (
                saved_answer.get("query_id") != query_id
                or saved_answer.get("query") != record.get("query")
                or saved_answer.get("generator_model") != MODEL_NAME
                or saved_answer.get("generation_config") != {
                    "thinking_level": THINKING_LEVEL,
                    "max_output_tokens": MAX_OUTPUT_TOKENS,
                }
                or saved_answer.get("retrieval_method") != "hybrid_rrf_cross_encoder"
                or len(saved_answer.get("evidence_papers", [])) != NUM_EVIDENCE_PAPERS
            ):
                raise ValueError(
                    f"Existing answer file does not match this experiment: {answer_path}"
                )

        pending = [
            record for record in selected_records
            if record["query_id"] != PILOT_QUERY_ID
            and not (OUTPUT_DIR / f"{record['query_id']}.json").exists()
        ]
        already_done = 20 - len(pending)
        print(f"Existing answers ready: {already_done}/20")
        print(f"New API requests to make: {len(pending)}")
        print(f"Delay between successful requests: {REQUEST_DELAY_SECONDS} seconds")
        print(f"HTTP request timeout: {API_REQUEST_TIMEOUT_MS // 1000} seconds")
        print("SDK automatic retries: disabled; the script controls retries explicitly.")
        print(
            f"Temporary server errors ({sorted(RETRYABLE_HTTP_STATUS_CODES)}) "
            f"will be retried up to {MAX_API_ATTEMPTS} total attempts."
        )
        print(
            "HTTP 429 is not automatically retried because it can indicate "
            "a quota limit. The script will stop and preserve completed answers.\n"
        )

        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=API_REQUEST_TIMEOUT_MS,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
        completed_this_run = 0

        for index, query_record in enumerate(pending, start=1):
            query_id = query_record["query_id"]
            print(f"[{index}/{len(pending)}] Generating {query_id}...")

            try:
                output_record = generate_one_answer(
                    client,
                    query_record,
                    reranked_by_id[query_id],
                )
            except Exception as exc:
                message = str(exc)
                print(f"ERROR on {query_id}: {type(exc).__name__}: {message}")
                lowered = message.lower()
                if "429" in lowered or "resource_exhausted" in lowered:
                    print(
                        "The model's rate limit or quota may have been reached. "
                        "Check the active project limits in Google AI Studio."
                    )
                elif "401" in lowered or "unauthenticated" in lowered:
                    print("Check the API key in .env.")
                elif "403" in lowered or "permission_denied" in lowered:
                    print("Check model access for this Google AI Studio project.")
                print(
                    "Already saved answers have been preserved. Fix the issue and "
                    "rerun this script; existing valid answer files will be skipped."
                )
                return 1

            output_path = OUTPUT_DIR / f"{query_id}.json"
            if output_path.exists():
                raise FileExistsError(
                    f"Refusing to overwrite an existing answer: {output_path}"
                )
            write_json_atomically(output_path, output_record)
            completed_this_run += 1

            answer_preview = output_record["generated_answer"].replace("\n", " ")
            if len(answer_preview) > 220:
                answer_preview = answer_preview[:220].rstrip() + "..."
            print(f"Saved: {output_path.name}")
            print(f"Preview: {answer_preview}\n")

            if index < len(pending):
                time.sleep(REQUEST_DELAY_SECONDS)

        total_files = len(list(OUTPUT_DIR.glob("Q*.json")))
        print("========== GENERATION RUN COMPLETE ==========")
        print(f"New answers generated this run: {completed_this_run}")
        print(f"Total query answer files present: {total_files}/20")
        print(f"Output directory: {OUTPUT_DIR}")
        print(f"Sample manifest: {MANIFEST_FILE}")
        print("The API key was not printed or saved.")

        if total_files != 20:
            print("WARNING: The answer folder does not yet contain exactly 20 Q*.json files.")
            return 1
        return 0

    except Exception as exc:
        print("ERROR: RQ2 answer generation could not start or complete.")
        print(f"{type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
