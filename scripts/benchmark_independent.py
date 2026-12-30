"""Independent synthetic retrieval benchmark; no generation or external APIs."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import sqlite3
import statistics
import tempfile
import time
from pathlib import Path

from raglab.core.identity import logical_document_id
from raglab.ingestion.pipeline import IngestionPipeline
from raglab.ingestion.provenance import ProvenanceTracker
from raglab.pipeline import RAGPipeline, SearchMode

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "data" / "eval" / "independent_v1.json"
logger = logging.getLogger(__name__)
TOP_K = 5
CUTOFFS = (1, 3, 5)


def metrics(ranked: list[str], relevant: set[str], k: int) -> dict[str, float]:
    hits = [int(item in relevant) for item in ranked[:k]]
    dcg = sum(hit / math.log2(i + 2) for i, hit in enumerate(hits))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(relevant))))
    return {
        "precision": sum(hits) / k,
        "recall": sum(hits) / len(relevant),
        "mrr": next((1 / (i + 1) for i, hit in enumerate(hits) if hit), 0.0),
        "ndcg": dcg / ideal,
    }


def validate_dataset(docs: list[dict], queries: list[dict]) -> None:
    keys = {d["key"] for d in docs}
    assert len(keys) == len(docs)
    assert len({q["id"] for q in queries}) == len(queries)
    assert len({q["query"].casefold() for q in queries}) == len(queries)
    assert all(set(q["relevant"]) <= keys for q in queries)
    assert {q["split"] for q in queries} == {"dev", "held_out", "adversarial"}


def main() -> None:
    raw = DATASET.read_bytes()
    dataset = json.loads(raw)
    docs = dataset["documents"]
    queries = dataset["queries"]
    validate_dataset(docs, queries)
    run = Path(tempfile.mkdtemp(prefix="independent-v1-", dir=Path.cwd()))
    pipeline = RAGPipeline(db_path=run / "corpus.db")
    ingestion = IngestionPipeline(
        model_name=pipeline.embedding_provider.model_name,
        provenance_tracker=ProvenanceTracker(run / "provenance.jsonl"),
    )
    results = []
    mapping: dict[str, str] = {}
    for doc in docs:
        path = run / (doc["key"] + ".txt")
        path.write_bytes(doc["text"].encode("utf-8"))
        result = ingestion.ingest_file(
            path, logical_id=logical_document_id("raglab-independent-v1", doc["key"])
        )
        assert len(result.chunks) == 1
        chunk = result.chunks[0]
        assert chunk.text == doc["text"]
        assert chunk.source_span == (0, len(doc["text"]))
        assert result.document.id == result.provenance.document_id.value
        assert chunk.id in result.provenance.chunk_hashes
        mapping[doc["key"]] = chunk.id
        results.append(result)
    assert len(set(mapping.values())) == len(docs)
    qrels = {q["id"]: [mapping[key] for key in q["relevant"]] for q in queries}
    started = time.perf_counter()
    pipeline.index_documents(results)
    indexing_ms = (time.perf_counter() - started) * 1000
    with sqlite3.connect(run / "corpus.db") as conn:
        assert conn.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        indexed = {r[0] for r in conn.execute("SELECT chunk_id FROM chunks")}
        assert indexed == set(mapping.values())
    assert all(set(refs) <= indexed for refs in qrels.values())
    rows = []
    for mode in SearchMode:
        for q in queries:
            started = time.perf_counter()
            ranked = [r.chunk_id for r in pipeline.retrieve(q["query"], TOP_K, mode)]
            latency = (time.perf_counter() - started) * 1000
            assert len(ranked) == len(set(ranked))
            assert set(ranked) <= indexed
            refs = set(qrels[q["id"]])
            rows.append(
                {
                    "id": q["id"],
                    "split": q["split"],
                    "mode": mode.value,
                    "ranked": ranked,
                    "latency_ms": latency,
                    "metrics": {str(k): metrics(ranked, refs, k) for k in CUTOFFS}
                    if refs
                    else None,
                }
            )
    summary = []
    for mode in SearchMode:
        for split in ("dev", "held_out", "adversarial"):
            group = [r for r in rows if r["mode"] == mode.value and r["split"] == split]
            answered = [r for r in group if r["metrics"] is not None]
            unknown = [r for r in group if r["metrics"] is None]
            summary.append(
                {
                    "mode": mode.value,
                    "split": split,
                    "answerable": len(answered),
                    "unanswerable": len(unknown),
                    "unanswerable_with_results": sum(bool(r["ranked"]) for r in unknown),
                    "median_latency_ms": statistics.median(r["latency_ms"] for r in group),
                    "metrics": {
                        str(k): {
                            name: statistics.mean(r["metrics"][str(k)][name] for r in answered)
                            for name in ("precision", "recall", "mrr", "ndcg")
                        }
                        for k in CUTOFFS
                    },
                }
            )
    report = {
        "dataset_sha256": hashlib.sha256(raw).hexdigest(),
        "model": pipeline.embedding_provider.model_name,
        "documents": len(docs),
        "chunks": len(indexed),
        "queries": len(queries),
        "reference_count": sum(map(len, qrels.values())),
        "reference_coverage": 1.0,
        "indexing_ms": indexing_ms,
        "qrels": qrels,
        "summary": summary,
        "runs": rows,
    }
    pipeline.close()
    (run / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    brief = {k: v for k, v in report.items() if k not in ("qrels", "runs")}
    logger.info("%s", json.dumps(brief, indent=2))
    logger.info("REPORT: %s", run / "report.json")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
