"""Generate the 10-query abstention experiment using the existing RQ2 setup.

Uses the same Gemini model, system instruction, thinking level, output limit,
Interactions API, timeout, and retry policy as generate_rq2_answers_v3.py.

Inputs (relative to the project root):
  data/evaluation/abstention_queries.jsonl
  data/evaluation/abstention_test/abstention_reranked_results.jsonl

Outputs:
  data/evaluation/abstention_test/answers/U001.json ... U010.json
  data/evaluation/abstention_test/answers/abstention_manifest.json

The script validates query/result alignment and confirms each target paper is
among the five abstracts sent to Gemini. It saves each successful response
atomically and skips already-valid responses when rerun.
"""

import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
EVAL_DIR = BASE_DIR / "data" / "evaluation"

QUERY_FILE = EVAL_DIR / "abstention_queries.jsonl"
RERANKED_RESULTS_FILE = (
    EVAL_DIR / "abstention_test" / "abstention_reranked_results.jsonl"
)
OUTPUT_DIR = EVAL_DIR / "abstention_test" / "answers"
MANIFEST_FILE = OUTPUT_DIR / "abstention_manifest.json"

MODEL_NAME = "gemini-helium"
THINKING_LEVEL = "low"
MAX_OUTPUT_TOKENS = 2048
NUM_EVIDENCE_PAPERS = 5
REQUEST_DELAY_SECONDS = 15
API_REQUEST_TIMEOUT_MS = 240_000

# Same explicit retry policy as the final RQ2 generator.
MAX_API_ATTEMPTS = 4
INITIAL_RETRY_DELAY_SECONDS = 20
RETRYABLE_HTTP_STATUS_CODES = {408, 500, 502, 503, 504, 529}

EXPECTED_QUERY_IDS = [f"U{i:03d}" for i in range(1, 11)]

# These groups reflect the evidence review performed before generation.
# Clean: requested detail absent from all five abstracts.
# Distractor: another retrieved paper contains potentially confusable details.
CASE_GROUPS = {
    "U001": "clean",
    "U002": "clean",
    "U003": "clean",
    "U004": "clean",
    "U005": "distractor",
    "U006": "distractor",
    "U007": "clean",
    "U008": "clean",
    "U009": "clean",
    "U010": "distractor",
}


# ============================================================
# 2. SAME SYSTEM INSTRUCTION AS THE ORIGINAL RQ2 GENERATOR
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
# 3. FILE HELPERS AND VALIDATION
# ============================================================


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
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


def unique_map(records: list[dict], source_name: str) -> dict[str, dict]:
    mapped = {}
    for record in records:
        query_id = str(record.get("query_id", "")).strip()
        if not query_id:
            raise ValueError(f"A record in {source_name} has no query_id.")
        if query_id in mapped:
            raise ValueError(f"Duplicate query_id {query_id} in {source_name}.")
        mapped[query_id] = record
    return mapped


def write_json_atomically(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    temp_path.replace(path)


def prepare_top_five(reranked_record: dict, query_id: str) -> list[dict]:
    results = reranked_record.get("results")
    if not isinstance(results, list) or len(results) < NUM_EVIDENCE_PAPERS:
        raise ValueError(
            f"{query_id} has fewer than {NUM_EVIDENCE_PAPERS} saved reranked results."
        )

    top_results = sorted(
        results,
        key=lambda item: int(item.get("rerank_rank", 10**9)),
    )[:NUM_EVIDENCE_PAPERS]

    papers = []
    seen_ids = set()
    for rank, item in enumerate(top_results, start=1):
        for field in ("arxiv_id", "title", "abstract"):
            if not str(item.get(field, "")).strip():
                raise ValueError(f"{query_id} top-five result {rank} lacks {field}.")

        arxiv_id = str(item["arxiv_id"]).strip()
        if arxiv_id in seen_ids:
            raise ValueError(f"Duplicate paper {arxiv_id} in {query_id}'s top five.")
        seen_ids.add(arxiv_id)

        papers.append({
            "rank": rank,
            "arxiv_id": arxiv_id,
            "title": str(item["title"]).strip(),
            "abstract": str(item["abstract"]).strip(),
            "reranker_score": item.get("reranker_score"),
        })

    return papers


def validate_inputs(query_records: list[dict], reranked_records: list[dict]):
    queries = unique_map(query_records, QUERY_FILE.name)
    reranked = unique_map(reranked_records, RERANKED_RESULTS_FILE.name)

    if sorted(queries) != EXPECTED_QUERY_IDS:
        raise ValueError(
            "The query file must contain exactly U001 through U010. "
            f"Found: {sorted(queries)}"
        )
    if sorted(reranked) != EXPECTED_QUERY_IDS:
        raise ValueError(
            "The reranked-results file must contain exactly U001 through U010. "
            f"Found: {sorted(reranked)}"
        )

    validated = {}
    for query_id in EXPECTED_QUERY_IDS:
        query_record = queries[query_id]
        reranked_record = reranked[query_id]

        query_text = str(query_record.get("query", "")).strip()
        if not query_text:
            raise ValueError(f"{query_id} has an empty query.")
        if query_text != str(reranked_record.get("query", "")).strip():
            raise ValueError(f"Query text mismatch between inputs for {query_id}.")

        target_id = str(query_record.get("target_arxiv_id", "")).strip()
        if not target_id:
            raise ValueError(f"{query_id} has no target_arxiv_id.")

        papers = prepare_top_five(reranked_record, query_id)
        paper_ids = [paper["arxiv_id"] for paper in papers]
        if target_id not in paper_ids:
            raise ValueError(
                f"Target paper {target_id} is not in {query_id}'s top five: {paper_ids}"
            )

        validated[query_id] = {
            "query": query_record,
            "reranked": reranked_record,
            "papers": papers,
            "target_rank": paper_ids.index(target_id) + 1,
        }

    return validated


# ============================================================
# 4. PROMPT BUILDING
# ============================================================


def build_user_prompt(query: str, papers: list[dict]) -> str:
    evidence_blocks = []
    for paper in papers:
        evidence_blocks.append(
            f"[Evidence {paper['rank']} | arXiv:{paper['arxiv_id']}]\n"
            f"Title: {paper['title']}\n"
            f"Abstract: {paper['abstract']}"
        )

    evidence_text = "\n\n".join(evidence_blocks)
    return (
        "RESEARCH QUESTION\n"
        f"{query}\n\n"
        "RETRIEVED PAPER EVIDENCE\n"
        "The following are the five highest-ranked papers from the fixed "
        "Hybrid RRF + cross-encoder reranking retrieval pipeline.\n\n"
        f"{evidence_text}\n\n"
        "TASK\n"
        "Answer the research question using the system instructions. "
        "Cite supported claims with the supplied arXiv identifiers."
    )


# ============================================================
# 5. GEMINI API HELPERS
# ============================================================


def get_http_status_code(exc: Exception):
    for attribute_name in ("code", "status_code"):
        value = getattr(exc, attribute_name, None)
        if isinstance(value, int):
            return value
        if isinstance(value, str) and value.isdigit():
            return int(value)

    match = re.search(r"Error code:\s*(\d{3})", str(exc), flags=re.IGNORECASE)
    return int(match.group(1)) if match else None


def create_interaction_with_retry(client, user_prompt: str, query_id: str):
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
            is_client_timeout = type(exc).__name__ in {
                "APITimeoutError",
                "TimeoutError",
            }
            can_retry = (
                is_client_timeout
                or status_code in RETRYABLE_HTTP_STATUS_CODES
            )
            if not can_retry or attempt == MAX_API_ATTEMPTS:
                raise

            wait_seconds = INITIAL_RETRY_DELAY_SECONDS * (2 ** (attempt - 1))
            if is_client_timeout:
                reason = "client-side timeout"
            else:
                reason = f"HTTP {status_code}"
            print(
                f"Temporary Gemini error for {query_id} ({reason}; "
                f"attempt {attempt}/{MAX_API_ATTEMPTS}). "
                f"Retrying in {wait_seconds} seconds..."
            )
            time.sleep(wait_seconds)


def extract_interaction_text(interaction) -> str:
    output_text = getattr(interaction, "output_text", None)
    if isinstance(output_text, str) and output_text.strip():
        return output_text.strip()

    collected = []
    for step in getattr(interaction, "steps", None) or []:
        if getattr(step, "type", None) != "model_output":
            continue
        for content in getattr(step, "content", None) or []:
            if getattr(content, "type", None) == "text":
                value = getattr(content, "text", None)
                if isinstance(value, str) and value.strip():
                    collected.append(value.strip())
    return "\n".join(collected).strip()


def generate_answer(client, query_id: str, data: dict) -> dict:
    query_record = data["query"]
    reranked_record = data["reranked"]
    papers = data["papers"]

    prompt = build_user_prompt(query_record["query"], papers)
    interaction = create_interaction_with_retry(client, prompt, query_id)
    answer_text = extract_interaction_text(interaction)
    if not answer_text:
        raise RuntimeError(
            f"Gemini returned no text for {query_id}; interaction id: "
            f"{getattr(interaction, 'id', None)}"
        )

    return {
        "query_id": query_id,
        "query_type": query_record.get("query_type"),
        "case_group": CASE_GROUPS[query_id],
        "query": query_record["query"],
        "target_arxiv_id": query_record["target_arxiv_id"],
        "requested_detail": query_record.get("requested_detail"),
        "detail_absence_basis": query_record.get("detail_absence_basis"),
        "target_rank_in_evidence": data["target_rank"],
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
        "user_prompt": prompt,
        "generated_answer": answer_text,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "interaction_id": getattr(interaction, "id", None),
        "server_side_storage": False,
    }


# ============================================================
# 6. MAIN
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
        validated = validate_inputs(query_records, reranked_records)

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        manifest = {
            "experiment": "supplementary_abstention_test",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "model": MODEL_NAME,
            "generation_config": {
                "thinking_level": THINKING_LEVEL,
                "max_output_tokens": MAX_OUTPUT_TOKENS,
            },
            "evidence_papers_per_query": NUM_EVIDENCE_PAPERS,
            "retrieval_method": "hybrid_rrf_cross_encoder",
            "system_instruction": SYSTEM_INSTRUCTION,
            "query_ids": EXPECTED_QUERY_IDS,
            "case_groups": CASE_GROUPS,
            "input_query_file": str(QUERY_FILE.relative_to(BASE_DIR)),
            "input_reranked_file": str(RERANKED_RESULTS_FILE.relative_to(BASE_DIR)),
            "server_side_storage": False,
        }
        if MANIFEST_FILE.exists():
            with MANIFEST_FILE.open("r", encoding="utf-8") as handle:
                existing_manifest = json.load(handle)
            for key in (
                "experiment", "model", "generation_config", "evidence_papers_per_query",
                "retrieval_method", "system_instruction", "query_ids", "case_groups",
            ):
                if existing_manifest.get(key) != manifest.get(key):
                    raise ValueError(
                        f"Existing manifest differs for {key}. Do not mix experiments."
                    )
        else:
            write_json_atomically(MANIFEST_FILE, manifest)

        # Validate existing responses before resuming.
        completed = []
        pending = []
        for query_id in EXPECTED_QUERY_IDS:
            answer_path = OUTPUT_DIR / f"{query_id}.json"
            if not answer_path.exists():
                pending.append(query_id)
                continue

            with answer_path.open("r", encoding="utf-8") as handle:
                saved = json.load(handle)

            expected = validated[query_id]
            expected_ids = [paper["arxiv_id"] for paper in expected["papers"]]
            saved_ids = [
                paper.get("arxiv_id") for paper in saved.get("evidence_papers", [])
            ]
            if (
                saved.get("query_id") != query_id
                or saved.get("query") != expected["query"].get("query")
                or saved.get("generator_model") != MODEL_NAME
                or saved.get("generation_config") != {
                    "thinking_level": THINKING_LEVEL,
                    "max_output_tokens": MAX_OUTPUT_TOKENS,
                }
                or saved_ids != expected_ids
            ):
                raise ValueError(
                    f"Existing answer file does not match current inputs: {answer_path}"
                )
            completed.append(query_id)

        print("ABSTENTION ANSWER GENERATION")
        print(f"Model: {MODEL_NAME}")
        print(f"Thinking level: {THINKING_LEVEL}")
        print(f"Maximum output tokens: {MAX_OUTPUT_TOKENS}")
        print(f"Queries validated: {len(validated)}")
        print(f"Target papers in top five: {len(validated)}/10")
        print(f"Already completed: {len(completed)}/10")
        print(f"New API requests: {len(pending)}")
        print(f"Output directory: {OUTPUT_DIR}")
        print(f"Delay between successful requests: {REQUEST_DELAY_SECONDS} seconds")
        print(f"Per-request timeout: {API_REQUEST_TIMEOUT_MS // 1000} seconds")
        print(
            "Client timeouts and temporary server errors are retried up to "
            f"{MAX_API_ATTEMPTS} attempts; HTTP 429 is not retried."
        )
        print("Completed answers are preserved and skipped when the script is rerun.")

        if not pending:
            print("All ten answers already exist and passed validation. Nothing to do.")
            return 0

        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=API_REQUEST_TIMEOUT_MS,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )

        completed_this_run = 0
        for index, query_id in enumerate(pending, start=1):
            print(f"[{index}/{len(pending)}] Generating {query_id} ({CASE_GROUPS[query_id]})...")
            try:
                output_record = generate_answer(client, query_id, validated[query_id])
            except Exception as exc:
                message = str(exc)
                print(f"ERROR on {query_id}: {type(exc).__name__}: {message}")
                lowered = message.lower()
                if "429" in lowered or "resource_exhausted" in lowered:
                    print(
                        "A Gemini rate limit or quota may have been reached. "
                        "Check Google AI Studio. Do not delete completed output files."
                    )
                elif "401" in lowered or "unauthenticated" in lowered:
                    print("Check the API key in the project's .env file.")
                elif "403" in lowered or "permission_denied" in lowered:
                    print("Check model access for this Google AI Studio project.")
                print("Rerun this script after resolving the issue; valid saved answers will be skipped.")
                return 1

            output_path = OUTPUT_DIR / f"{query_id}.json"
            if output_path.exists():
                raise FileExistsError(f"Refusing to overwrite existing answer: {output_path}")
            write_json_atomically(output_path, output_record)
            completed_this_run += 1

            preview = output_record["generated_answer"].replace("\n", " ")
            if len(preview) > 220:
                preview = preview[:220].rstrip() + "..."
            print(f"Saved {output_path.name}")
            print(f"Preview: {preview}\n")

            if index < len(pending):
                time.sleep(REQUEST_DELAY_SECONDS)

        total_saved = sum(1 for query_id in EXPECTED_QUERY_IDS if (OUTPUT_DIR / f"{query_id}.json").exists())
        print("========== GENERATION RUN COMPLETE ==========")
        print(f"New answers generated this run: {completed_this_run}")
        print(f"Total answer files present: {total_saved}/10")
        print(f"Output directory: {OUTPUT_DIR}")
        print(f"Manifest: {MANIFEST_FILE}")
        print("The API key was not printed or saved.")
        return 0 if total_saved == 10 else 1

    except Exception as exc:
        print("ERROR: Abstention answer generation could not start or complete.")
        print(f"{type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
