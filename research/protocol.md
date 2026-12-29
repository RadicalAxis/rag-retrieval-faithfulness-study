# Research Protocol v0.1

> **Scope update (29 December 2026):** The exploratory RQ3, which examined the association between retrieval quality and answer faithfulness, was subsequently dropped from the final study. The associated exploratory H3 was also not carried forward. The final study reports RQ1 and RQ2. H1 and H2 below are retained as the original hypotheses documented before the final retrieval experiments; they have not been rewritten to reflect the results.

**Project:** Evaluating Retrieval Strategies and Citation Faithfulness in RAG Systems for Academic Research

**Date:** 21 December 2026

**Status:** Initial methodology drafted before final retrieval experiments.

## 1. Research Questions

RQ1: Does hybrid retrieval outperform BM25 and dense-only retrieval when searching academic paper abstracts?

RQ2: How frequently do LLM-generated answers contain claims unsupported by their cited research abstracts?

RQ3 (Exploratory): Is retrieval quality associated with answer faithfulness?

## 2. Hypotheses

- H1: Hybrid retrieval improves Recall@5 compared with BM25 and dense-only retrieval.

- H2: Cross-encoder reranking improves MRR@5 compared with hybrid retrieval without reranking.

- H3: Retrieval quality may be associated with answer faithfulness. This is exploratory.

## 3. Dataset

Source: Cornell University arXiv metadata dataset distributed through Kaggle.

Raw records: 3,306,384

Filtered corpus: 644,004 papers.

Categories:

- cs.AI

- cs.LG

- cs.CL

- cs.CV

Document representation: Paper title and abstract metadata are retained. Retrieval and embedding experiments initially operate on abstracts only.

Unique identifier: arXiv ID.

Preprocessing:

- Filter papers belonging to at least one target category.

- Remove records with missing IDs, titles or abstracts.

- Normalize unnecessary whitespace.

- Remove duplicate arXiv IDs.

- Preserve original raw data.

## 4. Retrieval Systems

### A. BM25

Implementation: bm25s.

Parameters:

- k1 = 1.5

- b = 0.75

- Lowercase tokenization.

- No stemming.

- No stopword removal.

### B. Dense Retrieval

Embedding model: BAAI/bge-base-en-v1.5.

Similarity: Cosine similarity.

Retrieval instruction applied to query embeddings only:

"Represent this sentence for searching relevant passages:"

Document abstracts are embedded before query-time retrieval.

### C. Hybrid Retrieval

Combine BM25 and dense rankings using Reciprocal Rank Fusion.

- BM25 candidate depth: 100.

- Dense candidate depth: 100.

- RRF constant: 60.

### D. Hybrid + Reranker

Reranker: BAAI/bge-reranker-base.

- Input: Top 20 hybrid candidates.

- Output: Reranked top five and top ten.

## 5. Evaluation Dataset

Target: 40 final manually authored queries.

Pilot: Five separate queries, excluded from final results.

Queries must:

- Be independently written rather than paraphrased from individual abstracts.

- Cover different research topics.

- Include vague queries, technical acronyms and multi-topic questions.

- Have approximately 1-3 independently identified seed relevant papers.

## 6. Relevance Judgements

For every final query:

- Obtain the top five results from each of the four retrieval systems.

- Add independently identified seed papers.

- Deduplicate candidates by arXiv ID.

- Randomize candidate order.

- Hide retrieval-system identities during annotation.

Relevance labels:

0 = Not relevant.

1 = Partially relevant.

2 = Directly relevant.

Grades 1 and 2 count as relevant in primary binary retrieval metrics.

Grade 2 alone will be used in a sensitivity analysis.

Primary recall is calculated against the judged relevant pooled documents. Unjudged documents are treated as non-relevant.

Recall@10 will only be reported if deeper rankings receive sufficient relevance judgements.

## 7. Retrieval Evaluation

Primary metrics:

- Recall@5.

- MRR@5.

Additional metrics:

- Median retrieval latency.

- p95 retrieval latency.

- Per-query wins, ties and losses.

Systems receive identical evaluation queries and relevance judgements.

Paired bootstrap:

- 2,000 resamples.

- Sample queries with replacement.

- Calculate paired metric differences.

- Report 95% percentile confidence intervals.

## 8. Groundedness Evaluation

Target: 20 generated answers.

The generation pipeline uses the hybrid + reranker configuration regardless of which retrieval system wins RQ1.

The generator receives the user query and five retrieved paper abstracts.

The generation prompt must require:

- Answers based only on supplied evidence.

- Citations using arXiv IDs.

- Abstention when evidence is insufficient.

Claim extraction:

- LLM-generated atomic claim list.

- Manual inspection and correction before scoring.

Faithfulness rubric:

1. Supported by cited abstracts: 1.

2. Partially supported: 0.5.

3. Unsupported or contradicted: 0.

Faithfulness = Mean claim support score.

Citation correctness is evaluated separately.

An LLM judge from a different provider family will be compared with manual evaluation of all 20 answers.

Report:

- Exact agreement.

- Weighted Cohen's kappa.

- Concrete failure cases.

Generator and judge model IDs, prompts and configurations must be recorded before evaluation.

## 9. Limitations

- Small evaluation query set.

- Single academic domain.

- Abstract-level retrieval rather than full-text retrieval.

- Incomplete pooled relevance judgements.

- Subjectivity in manual annotations.

- Only 20 generated answers evaluated.

- Potential model pretraining contamination from arXiv papers.

- Hardware-dependent latency measurements.

## 10. Related Work

- Karpukhin et al. (2020), Dense Passage Retrieval for Open-Domain Question Answering.

- Cormack et al. (2009), Reciprocal Rank Fusion.

Results will be compared with related work while acknowledging differences in datasets and evaluation settings.

## 11. Experimental Integrity

Hypotheses and methodology are documented before final retrieval benchmarking.

Any subsequent changes to the experimental configuration must be recorded with:

- Date.

- Previous configuration.

- New configuration.

- Reason for modification.

Positive, negative and inconclusive results will all be reported.

## 12. Additional Evaluation Definitions

### Latency Measurement

Retrieval latency includes:

- Query embedding generation.

- BM25 search, where applicable.

- Dense vector search, where applicable.

- Reciprocal Rank Fusion, where applicable.

- Cross-encoder reranking, where applicable.

LLM answer-generation latency and offline document embedding/indexing time are excluded.

Latency will be measured under consistent hardware and software conditions. Warm-up requests and repeated measurements will be documented.

### MRR@5 Definition

For each query, reciprocal rank is:

- 1/rank of the first relevant result if found within the top five.

- 0 if no relevant result occurs within the top five.

MRR@5 is the mean reciprocal rank across all evaluated queries.

### Claim Extraction and Citation Assessment

The generator produces an answer containing factual claims and associated arXiv citations.

An LLM-assisted process extracts atomic factual claims. The researcher manually inspects and corrects the claim segmentation before evaluation.

Each claim is evaluated against the specific cited abstract.

Citation correctness measures whether the cited abstract supports the associated claim. Faithfulness measures the degree of support from the retrieved evidence.

### RQ2 Configuration

Hybrid retrieval followed by cross-encoder reranking is selected as the predetermined RAG configuration for answer-generation experiments.

This configuration is fixed before examining final RQ1 results. It is an evaluation choice and is not assumed to be the best-performing retrieval configuration.

## 13. Experimental Scope and Interpretation

The primary retrieval metrics represent performance against the manually judged pooled relevance set, not guaranteed corpus-wide relevance.

The exploratory analysis of retrieval quality and answer faithfulness will not be interpreted as evidence of causation.

The study will distinguish:

- Average retrieval performance.

- Per-query wins, ties and losses.

- Statistical uncertainty.

- Individual failure cases.

The final report will explicitly state that the limited evaluation set restricts the generalizability of conclusions.
