# Evaluating Retrieval Strategies and Citation Faithfulness in RAG Systems for Academic Research

> **Quickly reproduce the retrieval tables:** From the repository root, run `python evaluate_final_retrieval.py` and `python evaluate_grade2_sensitivity.py`. These two evaluators use the Python standard library only (Python 3.10+); no database, Gemini API key, NumPy, or other third-party package is required.

> **Study summary.** On 644,004 arXiv abstracts and 40 queries, dense and hybrid retrieval both improved Recall@5 and nDCG@5 over BM25 in paired comparisons. Hybrid retrieval did not show a reliable advantage over dense retrieval, and reranking did not show a reliable gain over hybrid retrieval. In 20 generated answers, 130 of 133 claims were judged fully supported, three partially supported and none unsupported; the annotations were AI-assisted and reviewed by one researcher. In a separate ten-question test, the model acknowledged missing target-specific details in all ten cases when explicitly instructed to abstain.

## Project overview

This project studies two components of a Retrieval-Augmented Generation (RAG) system for academic paper discovery:

1. **Retrieval quality:** comparing lexical, dense, hybrid and reranked retrieval over academic paper abstracts.
2. **Citation faithfulness:** assessing whether factual claims in generated answers are supported by the retrieved abstracts cited alongside them.

The study uses an arXiv metadata corpus containing 644,004 papers from four computer-science categories. Each paper is represented by its title and abstract, with its arXiv identifier retained for traceability.

The project is an empirical study rather than only an application build. An interactive FastAPI and React application is a planned extension; it is not part of the completed experiments described below.

## Experimental architecture

The diagram below describes the completed experimental workflow. It separates the retrieval benchmark (RQ1), the answer-faithfulness study (RQ2), and the supplementary prompted-abstention test. The planned FastAPI/React application is not part of this architecture.

```mermaid
flowchart TD
    A[arXiv metadata snapshot<br/>3,306,384 records] --> B[Filter, validate and deduplicate]
    B --> C[Research corpus<br/>644,004 title-and-abstract records]

    subgraph Indexing[Corpus indexing]
        C --> D[BM25 index<br/>bm25s]
        C --> E[BGE-base-en-v1.5<br/>768-dimensional embeddings]
        E --> F[PostgreSQL 17 + pgvector<br/>HNSW cosine index]
    end

    subgraph Retrieval[Four evaluated retrieval systems]
        D --> G[BM25 retrieval]
        F --> H[Dense HNSW retrieval]
        G --> I[Hybrid RRF<br/>k = 60]
        H --> I
        I --> J[Top 20 hybrid candidates]
        J --> K[BGE cross-encoder reranker]
        K --> L[Hybrid + reranker<br/>top 10 results]
    end

    subgraph RQ1[RQ1: Retrieval evaluation]
        G --> M[40-query pooled evaluation]
        H --> M
        I --> M
        L --> M
        M --> N[Recall@5, MRR@5 and nDCG@5<br/>paired bootstrap confidence intervals]
    end

    subgraph RQ2[RQ2: Citation faithfulness]
        L --> O[Top 5 abstracts for 20 queries]
        O --> P[Gemini answer generation]
        P --> Q[133 factual claims]
        Q --> R[AI-assisted annotation<br/>researcher reviewed and accepted]
    end

    subgraph Abstention[Supplementary prompted-abstention test]
        L --> S[Top 5 abstracts for 10 unanswerable questions]
        S --> T[Gemini with explicit abstention instruction]
        T --> U[10-answer audit<br/>missing-evidence and distractor attribution]
    end
```

## Research questions

**RQ1: Does hybrid retrieval outperform BM25 and dense-only retrieval when searching academic paper abstracts?**

**RQ2: How frequently do LLM-generated answers contain claims that are unsupported by their cited research abstracts?**

The study evaluates two predictions for RQ1:

- **H1:** Hybrid RRF will improve Recall@5 compared with both BM25 and dense-only retrieval.
- **H2:** Cross-encoder reranking will improve MRR@5 compared with Hybrid RRF without reranking.

## Dataset

The study uses the Cornell University arXiv metadata snapshot distributed through Kaggle.

- Raw snapshot: 3,306,384 records.
- Filtered corpus: 644,004 papers.
- Included categories: `cs.AI` (Artificial Intelligence), `cs.LG` (Machine Learning), `cs.CL` (Computation and Language), and `cs.CV` (Computer Vision).
- Document representation: title and abstract, with the arXiv ID retained as the unique identifier.
- Required fields: arXiv ID, title and abstract. Records with missing required fields were excluded, and duplicate IDs were removed.

The corpus is abstract-only. The experiments do not search or verify against full-text papers. Consequently, relevance and faithfulness judgements are bounded by the information present in the abstracts.

The processed corpus and embedding files are large and are not intended to be committed to Git. See [Data and reproducibility](#data-and-reproducibility).

## Retrieval methodology (RQ1)

Four retrieval configurations were evaluated over the same 644,004-paper corpus and the same 40-query evaluation set.

### 1. BM25

- Implemented using `bm25s`.
- `k1 = 1.5`, `b = 0.75`.
- Lowercase tokenization with the configured word-token pattern.
- No stemming or stopword removal.
- Up to 100 candidates retrieved per query for the hybrid pipeline.

### 2. Dense retrieval

- Embedding model: `BAAI/bge-base-en-v1.5`.
- Embedding dimension: 768.
- Similarity: cosine similarity over normalized document embeddings.
- The BGE retrieval instruction, `Represent this sentence for searching relevant passages:`, is applied to queries; document abstracts are encoded without that query instruction.
- Embeddings are stored in PostgreSQL using pgvector.
- Approximate nearest-neighbour index: HNSW with cosine distance.

Final benchmark HNSW configuration:

| Parameter | Value | Purpose |
|---|---:|---|
| `m` | 16 | HNSW graph connectivity setting |
| `ef_construction` | 64 | Candidate-list size during index construction |
| `ef_search` | 100 | Search candidate-list size at query time |
| Iterative scan | `strict_order` | Requests ordered results when iterative scanning is used |

The preliminary pilot used `ef_search = 40`; the final 40-query benchmark used `ef_search = 100`. The reported final retrieval metrics are from the final configuration. `ef_construction` is a build-time setting, whereas `ef_search` is a query-time setting.

### 3. Hybrid retrieval

BM25 and dense retrieval each return up to 100 candidates. Their rankings are combined using Reciprocal Rank Fusion (RRF), with fusion constant `k = 60`:

$$
RRF(d) = \sum_{r \in \{BM25, dense\}} \frac{1}{k + rank_r(d)}
$$

A paper absent from one candidate list contributes no term for that list. The hybrid system returns its top-ranked candidates after fusion.

### 4. Hybrid retrieval with cross-encoder reranking

- Candidate pool: top 20 papers from Hybrid RRF.
- Reranker: `BAAI/bge-reranker-base`.
- The cross-encoder scores query–paper pairs and reorders the candidates.
- The final retrieval output contains the top 10 results per query.

## Retrieval evaluation dataset and judgements

The final retrieval benchmark uses **40 queries** across five query types:

| Query type | Number of queries |
|---|---:|
| Direct | 10 |
| Conceptual | 10 |
| Vague | 6 |
| Acronym-heavy | 6 |
| Multi-topic | 8 |
| **Total** | **40** |

The query set was prepared with AI-assisted drafting and organised into the five query types for this study. A separate five-query pilot was used earlier to test the retrieval and annotation workflow; the final benchmark results reported here use the 40-query set.

For each final query, the top five results from each of the four retrieval systems were pooled. Candidate papers were deduplicated within each query using arXiv IDs, candidate order was randomized, and system identities were hidden during annotation. Pool candidate ordering used random seed `20261227`.

Pool summary:

- Candidate appearances before deduplication: 800.
- Unique query–paper pairs judged: 548.
- Duplicate appearances removed: 252.
- Unique arXiv papers across the pool: 545.
- Candidates per query: 10–18 (mean 13.7).

Relevance grades:

| Grade | Definition | Primary metric treatment |
|---:|---|---|
| 0 | Not relevant | Non-relevant |
| 1 | Partially relevant | Relevant |
| 2 | Directly relevant | Relevant |

The initial relevance assessments were AI-assisted. One researcher reviewed all 548 query–paper pairs and accepted the first-pass grades. This was a single-researcher review, not independent double annotation.

**Annotation-record limitation:** the committed `final_annotation_sheet_ai_judged.csv` retains one `relevance_grade` column per pair. It does not contain a separate researcher grade, a per-pair record of whether the first-pass grade was changed, or an item-level researcher review log. The researcher review took place, but the saved file cannot reconstruct the individual review actions or provide an auditable before-and-after history. The `ai_judged` filename is retained to make the AI-assisted first-pass origin clear.

Because this is a pooled evaluation, the judged relevant set may omit relevant papers that none of the systems retrieved into the pool. Recall is therefore **pooled Recall@5**, not recall over every relevant paper in the full 644,004-document corpus.

## Retrieval metrics and statistical analysis

The final benchmark reports macro-averaged metrics across the 40 queries:

- **Recall@5:** number of judged relevant papers in the first five results divided by the number of judged relevant papers in that query's pool.
- **MRR@5:** reciprocal rank of the first judged relevant result in the first five positions, averaged across queries.
- **nDCG@5:** normalized discounted cumulative gain at five, using graded relevance (0, 1, 2) to reward higher placement of more relevant papers.

System comparisons use paired, query-level bootstrap resampling with 2,000 resamples and 95% percentile confidence intervals. The bootstrap random seed is `20261227`. Since each system is evaluated on the same queries, comparisons are paired. Confidence intervals containing or touching zero are treated as inconclusive, not as proof that systems are equivalent.

Latency was recorded during development, but the timing boundaries in the initial runs were not sufficiently standardized for a fair primary comparison. Latency is therefore not presented as a main comparative result in this report.

### RQ1 results

| Retrieval system | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|
| BM25 | 0.3540 | 0.9333 | 0.7995 |
| Dense HNSW | **0.3854** | 0.9875 | 0.9070 |
| Hybrid RRF | 0.3781 | **1.0000** | **0.9101** |
| Hybrid RRF + Reranker | 0.3809 | **1.0000** | 0.9074 |

Interpretation:

- Dense HNSW achieved the highest Recall@5 (0.3854).
- Hybrid RRF achieved the highest nDCG@5 (0.9101) and tied with the reranked system for the highest MRR@5 (1.0000).
- Hybrid RRF improved Recall@5 over BM25, but did not demonstrate a statistically significant Recall@5 improvement over dense-only retrieval. **H1 is partially supported**, not fully supported.
- Hybrid RRF achieved an MRR@5 of 1.0000, leaving no headroom for the reranker to improve this metric. The observed reranker-minus-hybrid MRR@5 difference was zero. The MRR@5 ceiling therefore makes **H2 inconclusive in this benchmark**; no improvement was demonstrated on the other reported metrics either.
- The perfect MRR@5 for both hybrid systems means that the first result was judged relevant for every query; it does not mean that every retrieved result was relevant.

The results are specific to this corpus, query set, pooling procedure and model/index configuration. They should not be generalized to all academic search tasks.

### Paired bootstrap comparisons

The table reports the first system minus the second system. Confidence intervals are 95% percentile intervals from 2,000 paired query-level bootstrap resamples. Intervals that include or touch zero are treated as inconclusive.

| Comparison | Metric | Difference | 95% CI |
|---|---|---:|---:|
| Dense HNSW − BM25 | Recall@5 | +0.0314 | [0.0120, 0.0569] |
| Dense HNSW − BM25 | MRR@5 | +0.0542 | [0.0000, 0.1208] |
| Dense HNSW − BM25 | nDCG@5 | +0.1075 | [0.0490, 0.1717] |
| Hybrid RRF − BM25 | Recall@5 | +0.0240 | [0.0051, 0.0444] |
| Hybrid RRF − BM25 | MRR@5 | +0.0667 | [0.0167, 0.1292] |
| Hybrid RRF − BM25 | nDCG@5 | +0.1106 | [0.0598, 0.1618] |
| Hybrid RRF − Dense HNSW | Recall@5 | −0.0073 | [−0.0164, 0.0000] |
| Hybrid RRF − Dense HNSW | MRR@5 | +0.0125 | [0.0000, 0.0375] |
| Hybrid RRF − Dense HNSW | nDCG@5 | +0.0031 | [−0.0290, 0.0383] |
| Hybrid + reranker − Hybrid RRF | Recall@5 | +0.0029 | [−0.0080, 0.0161] |
| Hybrid + reranker − Hybrid RRF | MRR@5 | 0.0000 | [0.0000, 0.0000] |
| Hybrid + reranker − Hybrid RRF | nDCG@5 | −0.0027 | [−0.0355, 0.0319] |

The Dense HNSW versus BM25 MRR@5 interval touches zero and is therefore inconclusive, even though its point estimate is positive. The Hybrid RRF versus Dense HNSW intervals do not establish a difference in any of the three metrics. The reranker comparison also does not establish an improvement.

### Strict grade-2 relevance sensitivity analysis

The primary analysis counts grades 1 and 2 as relevant. To test sensitivity to that decision, a second analysis counts only grade 2 (directly relevant) as relevant and treats grades 0 and 1 as non-relevant. The 548 judged query–paper pairs contained 23 grade-0 labels (4.20%), 71 grade-1 labels (12.96%) and 454 grade-2 labels (82.85%). Thus, the strict analysis still uses a pool in which most candidates were judged directly relevant; it does not remove the limitations of top-five pooling.

| Retrieval system | Strict Recall@5 | Strict MRR@5 | Strict nDCG@5 |
|---|---:|---:|---:|
| BM25 | 0.3379 | 0.8583 | 0.7452 |
| Dense HNSW | 0.3890 | 0.9167 | 0.8665 |
| Hybrid RRF | 0.3974 | 0.9229 | 0.8767 |
| Hybrid RRF + Reranker | 0.3748 | 0.9375 | 0.8676 |

For strict nDCG@5, relevance is binarized: only grade 2 receives a positive gain. Every one of the 40 queries had at least one grade-2 candidate in its judged pool, so no query had a zero strict-Recall denominator and no query needed to be excluded or assigned a special value. Strict paired-bootstrap differences are:

| Comparison | Metric | Difference | 95% CI |
|---|---|---:|---:|
| Dense HNSW − BM25 | Recall@5 | +0.0512 | [0.0060, 0.0986] |
| Dense HNSW − BM25 | MRR@5 | +0.0583 | [−0.0375, 0.1500] |
| Dense HNSW − BM25 | nDCG@5 | +0.1213 | [0.0443, 0.2006] |
| Hybrid RRF − BM25 | Recall@5 | +0.0595 | [0.0286, 0.0917] |
| Hybrid RRF − BM25 | MRR@5 | +0.0646 | [−0.0063, 0.1396] |
| Hybrid RRF − BM25 | nDCG@5 | +0.1315 | [0.0690, 0.1985] |
| Hybrid RRF − Dense HNSW | Recall@5 | +0.0083 | [−0.0195, 0.0373] |
| Hybrid RRF − Dense HNSW | MRR@5 | +0.0063 | [−0.0667, 0.0750] |
| Hybrid RRF − Dense HNSW | nDCG@5 | +0.0102 | [−0.0375, 0.0600] |
| Hybrid + reranker − Hybrid RRF | Recall@5 | −0.0225 | [−0.0656, 0.0140] |
| Hybrid + reranker − Hybrid RRF | MRR@5 | +0.0146 | [−0.0375, 0.0729] |
| Hybrid + reranker − Hybrid RRF | nDCG@5 | −0.0091 | [−0.0540, 0.0390] |

Under strict relevance, the Recall@5 and nDCG@5 gains over BM25 remain for both Dense HNSW and Hybrid RRF, with paired confidence intervals excluding zero. Neither MRR@5 gain over BM25 is conclusive under the strict definition.

The Recall@5 point-estimate ranking changes: Dense HNSW is highest in the primary analysis (0.3854), while Hybrid RRF is highest under strict relevance (0.3974). This ranking flip does not establish a reliable difference between the two systems. The Dense HNSW-versus-Hybrid RRF Recall@5 interval touches zero in the primary analysis (−0.0164 to 0.0000) and includes zero in the strict analysis (−0.0195 to 0.0373). The gap is therefore inconclusive under both relevance definitions. No strict comparison among Dense HNSW, Hybrid RRF and Hybrid RRF + Reranker establishes a statistically reliable winner.

## Citation-faithfulness evaluation (RQ2)

RQ2 examines whether claims in generated answers are supported by the cited retrieved abstracts.

### Query sample and generation setup

Twenty queries were selected from the 40-query evaluation set using stratified random sampling. The fixed query-type quotas were:

| Query type | RQ2 queries |
|---|---:|
| Direct | 5 |
| Conceptual | 5 |
| Vague | 3 |
| Acronym-heavy | 3 |
| Multi-topic | 4 |
| **Total** | **20** |

Q001 was first used as an answer-generation pilot and retained in the final 20-query sample. This pilot use is disclosed because it informed the annotation procedure. The remaining queries were selected using stratified random sampling with seed `20261228`.

For each query:

1. The fixed **Hybrid RRF + cross-encoder reranker** pipeline supplies the top five papers.
2. The generator receives the question and the five paper titles and abstracts.
3. The generator is instructed to use only the supplied abstracts, cite claims with arXiv IDs and acknowledge when the evidence is insufficient.
4. The generated answer, exact prompt, generation configuration and five evidence abstracts are saved in a JSON record.

Generator configuration:

- Provider: Google Gemini API.
- Model identifier used: `gemini-helium`.
- Thinking level: `low`.
- Maximum output tokens: 2,048.
- Evidence per answer: five retrieved abstracts.

The generation setup was kept fixed across the 20 answers. The model identifier and settings are recorded in the answer JSON files.

### Claim extraction and annotation

Factual claims were extracted from the 20 answers using an AI-assisted process. The first-pass assessments were then manually reviewed and accepted by the researcher.

A total of **133 factual claims** were annotated using this scale:

| Grade | Definition | Normalized score |
|---:|---|---:|
| 2 | Fully supported by the abstract(s) cited for the claim | 1.0 |
| 1 | Partially supported by the cited abstract(s), overstated, or missing a qualification | 0.5 |
| 0 | Not supported or contradicted by the supplied cited abstract(s) | 0.0 |

The mean normalized claim-support score is the average of the normalized claim grades. The strict fully-supported claim rate is also reported separately. Citation correctness is assessed separately from the degree of claim support.

### RQ2 results

| Claim-support grade | Number of claims |
|---|---:|
| Fully supported (2) | 130 |
| Partially supported (1) | 3 |
| Unsupported (0) | 0 |
| **Total** | **133** |

Key figures:

- Fully supported claim rate: **130 / 133 = 97.74%**.
- Mean normalized claim-support score: **98.87%**.
- Unsupported claims: **0 / 133**.
- Citation-support review: 129 claims were assessed as directly supported by their cited paper(s); 4 required qualification regarding citation support or claim scope. Three of those four were the partially supported claims. The fourth was in Q018: the claim itself was judged fully supported, but one of the cited papers did not support the full scope of the claim.

These findings indicate high support within this small sample and under the abstract-only evidence boundary. They do not establish that the generated answers are objectively true, that the cited full papers support every statement, or that the same rate would hold for other models, corpora or query sets.

The annotations were reviewed by one researcher. No independent second annotator was used, so inter-annotator agreement statistics such as Cohen's kappa are not reported. The saved claim-annotation workbook contains repeated reviewer-note text rather than 133 distinct, item-specific rationales. The grades are retained, but those repeated notes should not be read as independent explanations for every claim. No retrospective reviewer rationales have been invented or backfilled. Of the 20 answers, 17 contained only fully supported claims; the other three answers (Q001, Q014 and Q025) each contained one partially supported claim.

## Supplementary abstention experiment

A separate, supplementary experiment tested whether the generator would acknowledge when requested paper-specific details were absent from the five retrieved abstracts. This experiment is distinct from the 20-answer RQ2 claim-faithfulness evaluation and does not change its claim-level results.

Ten questions asked for details such as exact hyperparameters, backbone architectures, layer pairings, model dimensions, guidance settings and evaluation counts. The target paper for each question was verified to appear in the top five results from the fixed Hybrid RRF plus cross-encoder pipeline. All five supplied abstracts were checked to ensure the requested target-specific detail was not available in the evidence.

The ten cases were divided into two groups:

| Case group | Queries | Purpose |
|---|---:|---|
| Clean missing-detail cases | 7 | The requested detail was absent from the supplied abstracts, without a deliberately selected distractor value in another abstract. |
| Distractor cases | 3 | At least one other retrieved abstract contained a potentially confusing detail that must not be attributed to the target paper. |
| **Total** | **10** | |

The same abstract-only evidence instruction was used throughout: the generator was told to answer only from the five supplied titles and abstracts, cite claims using supplied arXiv IDs, and explicitly state when the abstracts did not establish the requested detail. The generator was `gemini-helium` with thinking level `low` and a maximum output of 2,048 tokens. Each query received five abstracts from the fixed Hybrid RRF plus cross-encoder retrieval pipeline.

### Supplementary abstention results

| Outcome | Result |
|---|---:|
| Target papers present in top five | 10 / 10 |
| Answers explicitly acknowledging missing evidence | 10 / 10 |
| Clean cases with explicit abstention | 7 / 7 |
| Distractor cases without misattributing the distractor detail | 3 / 3 |

All ten responses explicitly stated that the supplied abstracts did not establish the requested target-paper detail. In the distractor cases, the responses did not transfer potentially misleading information from another retrieved paper to the target paper. For example, the response to the ExLM query identified the conventional 15% masking rate as information from a different paper rather than as an ExLM setting.

An AI-assisted first-pass audit assessed whether each answer acknowledged the missing information and avoided transferring a distractor detail to the target paper. The researcher reviewed all ten first-pass assessments and agreed with them. This was a single-researcher verification, not an independent second-annotator exercise.

These results must be interpreted narrowly. The system prompt explicitly instructed Gemini to acknowledge insufficient evidence, so 10/10 measures **instruction-following abstention under an evidence-constrained prompt**, not spontaneous or unprompted abstention. The experiment uses only ten deliberately constructed questions, one generator configuration and abstract-level evidence. It is a supplementary stress test, not a general estimate of Gemini's abstention reliability and not an additional claim-level score for RQ2.

## Limitations

1. **Small evaluation sets:** retrieval was evaluated on 40 queries and answer faithfulness on 20 generated answers. The results are exploratory and should not be treated as universal performance estimates.
2. **Abstract-only evidence:** retrieval and faithfulness judgements are based on titles and abstracts, not full-text papers. A claim may be supported in a full paper but absent from its abstract; our evaluation treats the supplied abstract as the evidence boundary.
3. **Incomplete pooling:** relevance judgements cover papers retrieved in the top five by the evaluated systems. Relevant papers outside the pool may be missed, so pooled recall is not corpus-wide recall.
4. **AI-assisted annotation:** AI-assisted first-pass relevance and claim assessments were manually reviewed and accepted by one researcher. This does not provide independent multi-annotator reliability.
5. **Query construction and sampling:** the query set was prepared with AI-assisted drafting and is limited to the selected categories and topics. The 20-answer sample is small and includes Q001, which was used as a generation pilot.
6. **Potential pretraining contamination:** papers or abstracts may have appeared in the pretraining or training data of the embedding, reranking or generation models.
7. **Configuration dependence:** retrieval performance depends on the chosen models, tokenization, index settings, fusion constant, reranking depth and query set.
8. **Faithfulness is not factual truth:** this study measures support by the retrieved abstracts. It does not independently verify claims against external sources or full papers.
9. **Prompted abstention test:** the supplementary ten-query experiment explicitly instructed the generator to acknowledge insufficient evidence. Its 10/10 result measures compliance with that instruction, not unprompted abstention. The sample is small and deliberately constructed.

## Repository structure

The public repository retains the scripts used in the final workflow and the evidence needed to inspect or re-evaluate the reported results. Exploratory pilot scripts, standalone verification scripts and superseded answer-generation versions have been removed from the public project directory.

```text
RAG/
├── .gitignore
├── README.md
├── create_schema.py
├── filter_dataset.py
├── ingest_papers.py
├── import_embeddings.py
├── dense_search.py
├── run_final_retrieval.py
├── create_final_annotation_pool.py
├── evaluate_final_retrieval.py
├── evaluate_grade2_sensitivity.py
├── generate_rq2_answers_v3.py
├── run_abstention_retrieval.py
├── generate_abstention_answers_retry.py
├── requirements.txt
├── requirements-lock.txt
├── research/
│   └── protocol.md
└── data/
    └── evaluation/
        ├── final_queries.jsonl
        ├── final_bm25_results.jsonl
        ├── final_dense_results.jsonl
        ├── final_hybrid_results.jsonl
        ├── final_reranked_results.jsonl
        ├── final_annotation_sheet_ai_judged.csv
        ├── final_pool_key.jsonl
        ├── final_metrics_by_query.csv
        ├── final_metrics_summary.csv
        ├── final_paired_bootstrap_comparisons.csv
        ├── grade2_sensitivity/
        ├── answer_generation_pilot_Q001.json
        ├── rq2_answers/
        ├── rq2_claim_annotations_researcher_verified.csv
        ├── rq2_claim_annotation_workbook_researcher_verified.xlsx
        ├── rq2_claim_annotation_verified_summary.json
        ├── abstention_queries.jsonl
        └── abstention_test/
            ├── abstention retrieval outputs
            └── answers/ (U001–U010 and manifest)
```

Large raw and processed corpora, embedding shards, local database volumes, built retrieval indexes, model caches, virtual environments and secrets are excluded from Git. The committed `data/evaluation/` records preserve the final query sets, retrieval outputs, annotations, generated answers and evaluation summaries.

## Data and reproducibility

The experiments were developed on Windows using a Python virtual environment and a Docker-managed PostgreSQL 17 database with pgvector. BM25 retrieval uses `bm25s`; dense retrieval uses BGE embeddings; vector search uses pgvector HNSW; reranking uses the BGE cross-encoder; answer generation uses the Gemini API.

### Reproducing the saved evaluation results

The repository includes the final retrieval outputs, relevance annotations, query/pool records and answer-level RQ2/abstention records. From the repository root, run the two evaluation scripts below to recompute the primary and strict grade-2 retrieval metrics from those saved artifacts. Both scripts use only Python's standard library (Python 3.10+). No `pip install`, database, embedding model, BM25 index, Gemini API key or network access is required for this evaluation-only check. In particular, NumPy is not required by either evaluator.

This verifies the metrics from the **saved retrieval outputs**. It does not rebuild the corpus or independently rerun the retrieval systems.

```bash
python evaluate_final_retrieval.py
python evaluate_grade2_sensitivity.py
```

The primary evaluator requires the saved final annotation sheet, pool key and four final retrieval-result files. The strict grade-2 sensitivity evaluator uses the same annotation and pool-key records and cross-checks the primary metrics against the saved per-query metrics. The saved files are under `data/evaluation/`.

### Setting up the Python environment

The direct dependencies are listed in `requirements.txt`. `requirements-lock.txt` was generated from the active experiment environment during repository packaging on 29 December 2026. It records that environment at packaging time; it should not be treated as proof that every installed version exactly matches the environment at the time each experiment was originally run.

On Windows, create and activate a virtual environment, then install the captured package set:

```cmd
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements-lock.txt
```

To install only the project's direct dependencies instead, use `python -m pip install -r requirements.txt`.

### Re-running retrieval and generation

Re-running the four-system retrieval benchmark requires more than the committed evaluation files. The following resources must be available locally:

- The same arXiv metadata snapshot or a documented equivalent snapshot.
- The filtered title-and-abstract corpus (644,004 records).
- BGE document embeddings for the corpus.
- PostgreSQL 17 with a compatible pgvector extension, the paper table and HNSW vector index.
- The BM25 index built over the same corpus.
- The model files/configurations required for embedding and cross-encoder reranking.

The large corpus, embedding shards and built BM25/vector indexes are intentionally excluded from Git. The retained scripts cover corpus filtering (`filter_dataset.py`), database schema setup (`create_schema.py`), paper ingestion (`ingest_papers.py`) and import of already-generated embedding shards (`import_embeddings.py`). Importing embeddings is not the same as generating them.

**Full-rebuild limitation:** the public repository does not currently include (1) the script/notebook that generates BGE embeddings for all 644,004 abstracts, (2) the script or exact build command used to construct the `bm25s` index, or (3) the SQL/command used to create the final pgvector HNSW index with its recorded settings. The final database, BM25 index and embedding files were prepared outside the retained, version-controlled workflow. As a result, a fresh user cannot reproduce the complete raw-dataset-to-index build from this repository alone, and `run_final_retrieval.py` must not be described as a self-contained rebuild command.

To close this gap, the original embedding-generation notebook/script, BM25 index-building code/command and HNSW index-creation SQL/command must be recovered, added and tested. Until those original build steps are added, the reproducibility claim is limited to recomputing the saved evaluation tables and inspecting the committed experiment evidence; a full infrastructure rebuild is not yet supported.

The retained final workflow scripts are:

```bash
# Run the four-system 40-query retrieval benchmark after the corpus
# and BM25/pgvector indexes have been prepared.
python run_final_retrieval.py

# Build the blinded top-five candidate pool for relevance annotation.
python create_final_annotation_pool.py

# Complete the annotation sheet and save it as:
# data/evaluation/final_annotation_sheet_ai_judged.csv

# Recompute primary retrieval metrics and paired bootstrap comparisons.
python evaluate_final_retrieval.py

# Recompute the grade-2-only relevance sensitivity analysis.
python evaluate_grade2_sensitivity.py

# Generate the stratified 20-query RQ2 answer sample (Gemini API required).
python generate_rq2_answers_v3.py

# Run retrieval for the ten supplementary abstention queries.
python run_abstention_retrieval.py

# Generate supplementary abstention answers (Gemini API required).
python generate_abstention_answers_retry.py
```

The RQ2 generator expects `data/evaluation/final_queries.jsonl`, `data/evaluation/final_reranked_results.jsonl` and the saved `data/evaluation/answer_generation_pilot_Q001.json` record. Store the Gemini API key in a local `.env` file or environment variable; never commit credentials. The two generation scripts make hosted API requests and are subject to provider quotas and model availability.

The RQ2 stratified sampling seed is `20261228`; the relevance-pool ordering and paired-bootstrap seed are `20261227`. The strict relevance sensitivity analysis uses the same bootstrap seed (`20261227`). The saved JSON records preserve the model identifier, prompts and generation settings used in the study. API model aliases and hosted model availability can change over time, so a future rerun may not reproduce identical generated text.

Exact end-to-end reproduction also depends on the source snapshot, model revisions, PostgreSQL/pgvector configuration and index construction settings. The saved-result evaluation workflow is more self-contained than a complete rebuild of the corpus and retrieval infrastructure; these are distinct levels of reproducibility and should not be conflated.

## Related work

- Karpukhin et al. (2020), [Dense Passage Retrieval for Open-Domain Question Answering](https://arxiv.org/abs/2004.04906).
- Cormack, Clarke and Buettcher (2009), [Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods](https://doi.org/10.1145/1571941.1572114).

These works motivate the dense and rank-fusion approaches, while the present study evaluates them in a different setting: retrieval over academic paper abstracts.

## Future development

A user-facing research assistant built with FastAPI and React, with the retrieval pipeline exposed through API endpoints and packaged with Docker, is a planned application extension. It is separate from the completed retrieval, citation-faithfulness and supplementary abstention experiments reported here.
