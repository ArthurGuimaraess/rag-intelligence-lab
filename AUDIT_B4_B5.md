# B.4–B.5 — Recoverable indexes and atomic replacement

Starting checkpoint: 4927a17 on audit/evaluation-integrity. Existing historical datasets and database artifacts were not opened or modified during validation.

## Design

SQLite is authoritative. An additive schema v2 migration adds an index revision counter and triggers for chunk changes. On initialization, all stored evidence is re-embedded using the currently configured local embedding model and a new BM25 index is constructed. This intentionally avoids trusting serialized pickle indexes and avoids mixed-model vectors. Invalid duplicate, absent or mismatched internal index IDs fail closed; automatic repair of legacy corrupt databases is not attempted.

A source path identifies the current searchable version. Changed content replaces its old indexed rows inside one SQLite transaction; the existing ingestion JSONL provenance remains the append-only record of ingestion attempts. The SQLite provenance record is written with documents and chunks. A failed chunk write, provenance write, embedding or lexical build rolls back the transaction and preserves the old in-memory index. An unchanged reindex retains its IDs and avoids rebuilding. A retry after a failed index commit does not incorrectly skip because of the ingestion-attempt log.

Readers check the SQLite revision in a read transaction and rebuild when another pipeline instance changed the corpus. The per-pipeline lock prevents overlapping initialization, indexing and search within that instance. This is a correctness-oriented implementation for a small corpus: rebuilding all embeddings is O(total indexed evidence), not a scalable incremental vector store. Model artifacts are not persisted in SQLite; reopening requires the local configured model and compatible chunk budget. The append-only ingestion-attempt log is not part of the SQLite transaction. Ingested documents at an existing source path replace that searchable version, not a historical-version search catalog. No original DB migration was run during audit.

## Evidence

- Final full regression: 365 passed in 33.25 s; strict MyPy: 33 source files, no errors.
- Permanent tests cover reopening across modes, identical reindex, replacement rollback and provenance retry, two live instances and lexical build failure, plus batch provenance write rollback.
- Independent v1 benchmark replay: all aggregate ranking metrics identical to B.3.18, 24/24 reference occurrences present. Full report: audit-backups/sentinelx-validation-work/independent-v1-s0yxcjzl/report.json.
- Offline execution using the existing model cache and isolated scratch databases only.
- Existing Ruff debt in the two legacy production files remains; new test files have no findings.
