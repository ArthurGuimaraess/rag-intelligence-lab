# C–E — Local evidence and expanded independent-source evaluation

Starting checkpoint: 86069d9. All evaluation runs used the existing local all-MiniLM-L6-v2 cache and new scratch SQLite databases; no external generation, network inference or OpenCode.

## Implementation

The default `RAGPipeline.query` returns verbatim evidence passages, not simulated LLM prose. Every excerpt carries a document ID, chunk ID, exact chunk-relative span and source metadata. A query with insufficient evidence or output budget abstains. The low-level `generate` API remains separate for explicit callers; it is not used by the standard query path. The word budget is an extractive word limit, not a token count of a generative model.

The evidence policy uses semantic cosine similarity and distinct normalized lexical overlap as candidate filters; the conservative policy also requires all content terms in a passage (or in combined evidence for explicit comparisons). It rejects particular instruction-like or negated queries. This is a heuristic, not a general entailment or prompt-injection detection model. Quoting a matching passage proves source correspondence, not that the passage answers the question. Partial matches remain accessible through retrieval, not as asserted answers.

## Frozen synthetic V2 benchmark

24 fictional documents, 64 questions (8 dev, 40 held-out answerable, 4 adversarial answerable including multi-source, 12 adversarial unanswerable), 56 reference occurrences. Source labels and expected answer substrings were authored before retrieval. Fresh database, versioned identities, SQLite integrity and reference coverage checked; benchmark reopens the database before evaluating. All three modes had 100% Recall@5 on answerable V2 questions. The source texts and labels share an author and are synthetic; this is not independently annotated external QA.

Results are identical across all modes on the following counts (ranking/latency can differ):

| Policy | Answerable answer-span hits | Correct abstentions on unanswerable | Held-out answer-span hits | Exact citations |
|---|---:|---:|---:|---:|
| Initial partial overlap | 52/52 | 1/12 | 40/40 | 76/76 |
| Conservative complete overlap | 12/52 | 12/12 | 8/40 | 12/12 |

Citations are exact excerpts checked against SQLite at evaluation time; relevance is separately recorded in the summaries. The initial policy falsely accepted 11/12 unanswerable queries despite exact citations. The conservative policy is a safety-oriented tradeoff, **not a passed answer-quality gate**: 40/52 answerable queries abstained, including all four multi/adv answerable queries. The second V2 run is explicitly a post-inspection exploratory replay, not a new held-out test. No generalization claim or calibrated confidence is justified. A suitable QA/entailment model and separately authored evaluation set are still necessary for broader answer accuracy.

Full per-query reports preserved at:
- audit-backups/sentinelx-validation-work/independent-v2-7r6n864j/report.json
- audit-backups/sentinelx-validation-work/independent-v2-bbtv__lc/report.json

Committed artifacts: independent_v2.json and independent_v2_initial_summary.json / independent_v2_strict_summary.json. Reproduce with scripts/benchmark_evidence.py from an isolated workspace with the offline local cache configured as in AUDIT_B3_18.md. The historical auto-label script is retired because retrieval-derived qrels are circular; real-pipeline benchmark reference coverage is now checked before scoring.

Gate before the further web-only changes: 375 tests passed, 1 optional web module skipped, strict MyPy 34 files passed. No existing historical dataset was relabeled or overwritten.
