# Final local research audit — B.4 to G

Date: 2026-12-30. Host: Windows validation host; branch: audit/evaluation-integrity. Starting checkpoint for this phase: 4927a17 (360 approved tests).

## Gate matrix

| Scope | Result | Evidence |
|---|---|---|
| B.4–B.5 persistent reconstruction, replacement, rollback | PASS for tested contracts | 86069d9, AUDIT_B4_B5.md |
| C–E independent corpus, source mapping, retrieval and citation fidelity | PASS for controlled datasets | b57a5a8, AUDIT_C_E.md |
| C–E answerability and broader QA accuracy | NOT PASSED | Conservative V2 policy: 12/52 answer-span hits, 12/12 negative abstentions per mode |
| F local interface boundary and API contracts | PASS for tested contracts | 3 boundary tests and 4 direct ASGI tests with no network or httpx |
| G full regression | PASS | 382 passed, 0 skipped, 82.80 s; Python 3.12.10 |
| G strict static typing | PASS | MyPy: 35 source files, no issues |
| G targeted F Ruff | PASS | Six changed/new Python files; no lint rules disabled |
| G full lint inventory | NOT PASSED | 204 findings across raglab, tests, scripts; predominantly TRY003 (67), PLC0415 (43), E501 (30) |
| G CLI entry smoke | PASS | python -m raglab.main --help, exit code 0 |
| G production readiness | NOT PASSED | Limitations below |

The full regression was executed after the web ASGI tests were installed in the repository, with no optional module skipped. The final packaging-only change moved Ruff's src setting to the correct table and removed the unused httpx extra; the targeted lint gate then passed. No packages or models were downloaded or installed. CLI help was validated; packaging installation/wheel build and actual browser accessibility were not validated.

## Independent scientific reproduction

- V1: 12 fictional documents, 24 questions, 24/24 reference occurrences. All 72 rankings reproduced across the initial two fresh reconstructions. A later B.4–B.5 replay reproduced aggregate metrics. See AUDIT_B3_18.md and AUDIT_B4_B5.md.
- V2: 24 fictional documents, 64 questions and 56/56 reference occurrences. Fresh SQLite corpus; reference mapping generated from pre-authored source labels, not retrieval. All retrieval modes achieved Recall@5=1.0 on the answerable subset in this dataset.
- V2 conservative-policy replay: all 192 per-question/mode rows and all summary fields except latency reproduced exactly, including ranking lists, qrels, citations, validity, abstention decisions and expected span hits. Dataset SHA-256: 7038a592b22473997fc96c43c25430b25847ad33ea600f46365c40b213ec00ee.
- Reports: audit-backups/sentinelx-validation-work/independent-v2-bbtv__lc/report.json and audit-backups/sentinelx-validation-work/independent-v2-6kprj1jc/report.json. Initial permissive policy report preserved at independent-v2-7r6n864j/report.json.
- Exact citation fidelity: 12/12 emitted citations per mode in the conservative run; this is not an answer correctness or entailment guarantee. Initial policy hit 52/52 positive spans but falsely accepted 11/12 negative queries; stricter policy abstained on all negatives but also on 40/52 positive queries (including 32/40 held-out positives). V2 policy revision was exploratory after inspecting the dataset; it cannot be represented as an untouched held-out result.

Historical A.3 reference coverage (8/468) remains invalid. Legacy datasets and databases were neither overwritten nor silently relabeled. No claim is made that the original historical corpus was recovered. The new corpora are independent of retrieved rankings but not independently authored or representative of external data.

## Interface and packaging

Local web interface removes external CDN dependencies, renders untrusted content as text and restricts Host headers to local addresses. Input fields have bounds; ingestion accepts only supported files inside a dedicated inbox, rejecting linked/indirect paths and enforcing 10 MiB per file, 50 MiB aggregate and 200 supported files. The directory boundary is not an operating-system sandbox: concurrent filesystem changes, OS-level access controls, parser safety and hostile PDF resource exhaustion require further review. No production authentication or remote deployment is provided. Run as a normal user, not SYSTEM, and bind only to loopback.

The README documents offline reproduction and actual limitations. The console script entry point and package template metadata were corrected, direct dependencies declared, and deprecated Ruff table placement updated without changing rule selection. Two obsolete scripts were retired rather than letting them mutate tests or pretend to be permanent tests. Legacy code is retained in Git and local backups.

## Remaining work before a production claim

- Broader QA quality: independently authored and blinded evaluation, representative external domains and languages, suitable local QA/entailment capability; precision/recall of abstention with confidence intervals and independently calibrated thresholds. No external model or API was called.
- Scale: incremental vector persistence and model version metadata; current rebuild re-embeds all stored chunks. Unknown-only token impact and experimental semantic chunking remain outside the validated evidence policy.
- Security: production threat model, authentication, resource limits and filesystem race mitigation, independent browser/accessibility verification. The older CLI inspect command is a placeholder; CLI configuration output was not exercised, and should be reviewed for secret redaction before use. Real installed distribution/wheel validation remains outstanding.
- Remaining lint findings require a separate regression-controlled cleanup. No metric gate or failing result was removed to declare success.

## Preservation and operating constraints

All remote work was confined to the authorized repository and its existing local embedding cache, using the project's pre-existing Python environment. Scratch runtime data and backup copies are in audit-backups; original historical data, config and other existing untracked files were not staged. No push, merge, publication, external inference, OpenCode, paid service, credential inspection or system configuration change. Local commits use the per-command audit identity under the service's SYSTEM context, without persistent Git configuration changes.

Conclusion: the lab is an operational, locally reproducible retrieval/evidence research prototype with validated core contracts. It is not a scientifically validated general-purpose QA or production-ready system. The final gate intentionally retains these failures rather than claiming all research objectives passed.


## Final release-validation addendum - 2026-12-30

This addendum supersedes earlier packaging and browser status
statements without deleting historical audit evidence.

| Gate | Result |
|---|---|
| Regression | 382 passed, zero skipped |
| Strict MyPy | PASS, 35 source files |
| Formatting | PASS, 62 files |
| Selected core lint | PASS |
| Full lint | NOT PASSED, 163 remaining findings |
| Offline wheel build | PASS |
| Isolated target installation | PASS |
| Installed CLI and templates | PASS |
| Chrome functional smoke tests | PASS |
| Full accessibility | NOT VALIDATED |
| General QA quality | NOT PASSED |
| Production readiness | NOT PASSED |

The initial validated wheel was 64,480 bytes.
SHA-256:
68414bb6ac4b402ae784c9f38c509a344f770a91841536ecf3e7e6383e3bd4c2

The wheel was installed into an isolated target using existing
dependencies. This does not establish clean-environment
dependency resolution.

Browser evidence:
- One fictional document and one indexed chunk.
- Location evidence: Recife.
- Telescope diameter evidence: 4 meters.
- Unrelated Microsoft question: insufficient evidence.
- Lexical, semantic and hybrid comparison completed.

Observed comparison scores: -0.9417, 0.5170 and 0.0164.
These scores are not directly comparable.

Lint findings decreased from 204 to 163.
Remaining findings are retained as technical debt, not hidden
by blanket rule exclusions. The public exception name has
one scoped compatibility exemption.

The pytest cache permission warning did not affect test results.
Protected historical backup directories were not modified.

The V2 dataset SHA-256 remains unchanged:
7038a592b22473997fc96c43c25430b25847ad33ea600f46365c40b213ec00ee

No external inference, paid API, push or merge was performed.
The conservative QA gate remains explicitly failed.
