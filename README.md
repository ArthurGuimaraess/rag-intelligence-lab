# RAG Intelligence Lab

A local retrieval-augmented question answering research project for comparing lexical BM25, dense semantic retrieval and reciprocal-rank fusion. Built as a reproducible engineering and evaluation portfolio, not a production-certified AI service.

## Capabilities

- TXT, Markdown and PDF ingestion, deterministic versioned identities when a logical source key is supplied, provenance and exact source spans.
- Capacity-aware chunking and an independent no-truncation embedding guard for the local embedding model.
- SQLite-authoritative index reconstruction, revision-aware readers and transactional document replacement; failed builds preserve the prior searchable snapshot.
- BM25, NumPy cosine retrieval and hybrid RRF; the standard query path returns verbatim cited excerpts or abstains, without external inference.
- Independent synthetic retrieval/evidence datasets, exact citation checks and per-query metrics.
- Optional local web interface with no CDN dependencies and restricted ingestion inbox.

## Local use

Python 3.12; install dependencies only in a dedicated environment. Model weights must already be available locally: the embedding provider uses local-only model loading. This environment was validated with `sentence-transformers/all-MiniLM-L6-v2` (256 sequence limit, 254 content tokens in the verified tokenizer configuration).

The following PowerShell example uses a pre-existing virtual environment in a dedicated writable run directory. Set the Hugging Face cache to the existing model-cache directory, not a credential directory.

```powershell
$repo = (Get-Location).Path
$python = Join-Path $repo ".venv312\Scripts\python.exe"
$work = Join-Path $repo "audit-backups\local-run"
New-Item -ItemType Directory -Force -Path $work | Out-Null
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:HF_HUB_DISABLE_TELEMETRY = "1"
$env:HF_HUB_DISABLE_IMPLICIT_TOKEN = "1"
$env:HF_HOME = Join-Path $work "hf"
$env:HF_HUB_CACHE = Join-Path $HOME ".cache\huggingface\hub"
$env:GENERATION__PROVIDER = "deterministic"
$env:RETRIEVAL__SEMANTIC__MODEL = "sentence-transformers/all-MiniLM-L6-v2"
$env:PYTHONPATH = $repo
Push-Location $work
& $python -m raglab.main ingest (Join-Path $repo "example.txt")
& $python -m raglab.main ask "What does the document say?"
Pop-Location
```

Supply your own `example.txt` before running the example. Each run directory has its own default SQLite database and provenance file. The explicit low-level generation API supports legacy provider configuration; the normal `query` path does not call it. Do not enable network inference if an offline run is required.

For the optional web interface, install the project's `api` extra in the dedicated environment and bind **only** to loopback: `python -m uvicorn raglab.interface.web:app --host 127.0.0.1 --port 8000`. The web ingest endpoint accepts supported files beneath the run directory's `data/ingest` inbox. The CLI can ingest an explicitly supplied local path. No authentication or production network deployment is provided.

## Reproducible evaluation

From an isolated writable run directory with the offline environment configured above:

```powershell
& $python "$repo/scripts/benchmark_independent.py"
& $python "$repo/scripts/benchmark_evidence.py"
& $python -m pytest "$repo/tests" -c "$repo/pyproject.toml"
& $python -m mypy --strict --config-file "$repo/pyproject.toml" "$repo/raglab"
```

The benchmark scripts create new SQLite databases and report per-query outcomes, not retrieval-derived relevance labels. V1 and V2 are distinct fictional corpora; the older historical reference files must not be represented as valid benchmark evidence. The legacy corpus-population script is retired.

## Results and limitations

- V1: 12 documents, 24 questions and 24 matching reference occurrences; 72 rankings reproduced across two fresh reconstructions.
- V2: 24 documents, 64 questions and 56 matching reference occurrences; all three modes achieved Recall@5 of 100% on this particular synthetic dataset.
- V2 conservative answer policy abstained on 12/12 unanswerable questions. It returned all expected answer spans for only 12/52 answerable questions (8/40 in the held-out subset); all 12 emitted citations were exact. These figures are per retrieval mode. The initial policy produced 52/52 answer-span hits but incorrectly accepted 11/12 unanswerable questions. The stricter policy was evaluated on the already-inspected dataset; it is an exploratory replay, not independent generalization.
- This is a retrieval/evidence system, not a validated generative QA or entailment model. Exact quotations do not by themselves prove answer correctness. The strict heuristic deliberately sacrifices paraphrase coverage.
- Index rebuilding re-embeds the entire corpus; no distributed or high-throughput scalability claim is made.
- External independent labels, additional language/domain coverage, a suitable local QA model, production threat assessment and independent browser and accessibility tests remain necessary before a production-readiness claim.

See [B.3.18 audit](AUDIT_B3_18.md), [B.4–B.5 audit](AUDIT_B4_B5.md), [C–E audit](AUDIT_C_E.md) and the [final audit](AUDIT_FINAL.md) for measured evidence and remaining limitations. Older reports are historical snapshots rather than current production claims.


## Local release validation

Validated on Windows 11 with Python 3.12.10.

- 382 automated tests passed, with no skipped tests.
- Strict MyPy: 35 source files, no issues.
- Ruff formatting: 62 Python files.
- Selected core lint gate passed; 163 full-lint findings remain.
- Offline wheel build and isolated target installation passed.
- Installed CLI, entry point and HTML resources passed.
- Chrome smoke tests: ingestion via local API, cited evidence,
  insufficient-evidence abstention and three-method comparison.

The browser demonstration used one fictional document.
The three retrieval scores use different scales and must not
be interpreted as directly comparable confidence values.

Web ingestion uses paths relative to the data/ingest inbox.
For example, submit demo.txt rather than data/ingest/demo.txt.
There is no graphical ingestion form in this release.

Full accessibility, clean-environment dependency resolution,
general QA accuracy and production readiness are not certified.
