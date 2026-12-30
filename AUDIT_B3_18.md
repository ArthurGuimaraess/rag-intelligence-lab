# B.3.18 — Capacity integration and independent evaluation audit

Date: 2026-12-30. Host: Windows validation host. Branch: audit/evaluation-integrity.

## Scope and checkpoints

- Starting commit: 5702d469f6be36bb89783a46f0548d29725f209d.
- Integration checkpoint: c81779e.
- 346 baseline tests passed; 356 tests passed after production integration; final 360/360 passed in 21.41s, including four independent evaluation contracts.
- Strict MyPy: 33 source files, no issues. New capacity modules and tests passed Ruff.
- Existing lint debt remains: 21 findings in the four inspected legacy files and 13 in hybrid retrieval. The new benchmark and integration test passed targeted Ruff.
- Edits backed up under audit-backups; legacy datasets and databases remain untouched.
- No external inference, paid API, push, publication, merge or system configuration changes. Runtime used the installed Python 3.12 environment and the existing offline MiniLM cache.

## Corpus and evaluation design

The historical A.3 audit found 8/468 matching reference occurrences (1.71%) in the old corpus and zero in the default database. Do not present its retrieval metrics as valid. The old data was not silently relabeled or overwritten.

`data/eval/independent_v1.json` is a new, intentionally small synthetic corpus of 12 fictional documents and 24 unique queries (6 development, 12 held-out, 6 adversarial, including 2 unanswerable). Labels were authored at source level before ranking. Each document was ingested as exactly one chunk and assigned a versioned identity from its stable logical key and full content. Qrels were mapped to chunk IDs before retrieval, not generated from any retrieval results. SQLite integrity, chunk/source span agreement, provenance and the existence of all 24 reference occurrences were checked. The fresh database and the full per-query report are preserved under `audit-backups/sentinelx-validation-work/independent-v1-lzcxbjzz/`.

This is a controlled, author-created sanity benchmark, not a statistically representative external benchmark. Shared documents across splits are deliberate, but question splits are not independently sampled or externally annotated. No weight tuning was performed using these results. Fixed cutoffs: 1, 3, 5. Binary relevance; precision denominator is k; unanswerable queries are excluded from ranking averages and reported separately. Two independent reconstructions; the table reports the first pass with median per-query latency; no confidence interval or claim of hardware-independent timing.

Model: `sentence-transformers/all-MiniLM-L6-v2`. Local tokenizer snapshot previously identified as 1110a243fdf4706b3f48f1d95db1a4f5529b4d41. Effective model input limit 256, 2 special tokens, content budget 254.
Dataset SHA-256 (Windows file bytes): `8a26057077f6a44b11ef5bfb04a187aad8c9b886154239dc97fd6409b1c2f6bd`.

## Measured results at k=5

| Mode | Split | Answerable | Recall | Precision | MRR | nDCG | Median ms |
|---|---|---:|---:|---:|---:|---:|---:|
| lexical | dev | 6 | 0.8333 | 0.1667 | 0.7500 | 0.7718 | 0.84 |
| lexical | held_out | 12 | 0.7500 | 0.1500 | 0.6667 | 0.6885 | 0.59 |
| lexical | adversarial | 4 | 0.7500 | 0.2500 | 0.6250 | 0.6577 | 0.57 |
| semantic | dev | 6 | 1.0000 | 0.2000 | 1.0000 | 1.0000 | 48.27 |
| semantic | held_out | 12 | 1.0000 | 0.2000 | 1.0000 | 1.0000 | 56.05 |
| semantic | adversarial | 4 | 1.0000 | 0.3000 | 0.8750 | 0.9077 | 56.25 |
| hybrid | dev | 6 | 0.8333 | 0.1667 | 0.8333 | 0.8333 | 60.70 |
| hybrid | held_out | 12 | 0.8333 | 0.1667 | 0.7708 | 0.7859 | 45.49 |
| hybrid | adversarial | 4 | 1.0000 | 0.3000 | 0.7083 | 0.7827 | 46.01 |

Both independent runs reproduced all 72 rankings, all 24 query qrels and ranking metrics exactly. Second full report: `audit-backups/sentinelx-validation-work/independent-v1-h9adrqz2/report.json`. Latency varied between runs and is not claimed deterministic.

Indexing time for 12 chunks: 388.97 ms (including initial model load if not already loaded). All three modes returned results for both unanswerable queries; no abstention quality is established. Semantic outperformed hybrid on this small held-out split. Do not infer general superiority or tune the hybrid weights against the held-out metrics.

## Reproduction

In the existing project environment, from an isolated writable workspace within the project, configure HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1, set HF_HOME to a temporary project directory and HF_HUB_CACHE to the already cached model directory, set PYTHONPATH to the repository, set GENERATION__PROVIDER=deterministic and RETRIEVAL__SEMANTIC__MODEL=sentence-transformers/all-MiniLM-L6-v2. Run `python <repo>/scripts/benchmark_independent.py`. It writes a new directory with the database, provenance, source files and full per-query report. The remote local runner is `audit-backups/sentinelx-validation.py`; invocation `benchmark`, `pytest` or `mypy`. The benchmark does not invoke generation.

## Remaining blockers for a production-ready release

- Persistent vector and lexical index reconstruction after restart and idempotent re-indexing require explicit implementation and tests. SQLite storage alone does not restore in-memory indexes. Index and store writes are not fully atomic across failure boundaries; the new guard prevents writes on invalid embeddings, not failures afterward.
- The legacy corpus remains invalid; the new independent dataset is a separate evaluation artifact, not a reconstructed original corpus. Larger externally curated datasets and independent labels are needed for generalization claims.
- Unanswerable detection/abstention, citation faithfulness, answer quality, generation evaluation and calibrated retrieval confidence are not validated in this retrieval-only run.
- Experimental semantic chunking and unknown-only token content need separate end-to-end quality policy and coverage. A character span and token budget do not guarantee meaningful representation.
- Full-repository lint debt and comprehensive failure/restart auditing remain. Do not claim production readiness or full scientific validation on this basis.
- Git commits created locally under the audit identity because the remote service runs as SYSTEM, with no persistent Git identity modification.
