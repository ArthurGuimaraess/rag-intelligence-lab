"""Frozen V2 synthetic benchmark for retrieval, abstention and exact citations."""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import statistics
import tempfile
from pathlib import Path
from typing import Any

from raglab.core.identity import logical_document_id
from raglab.ingestion.pipeline import IngestionPipeline
from raglab.ingestion.provenance import ProvenanceTracker
from raglab.pipeline import RAGPipeline, SearchMode
from scripts.benchmark_independent import metrics, validate_dataset

DATASET = Path(__file__).resolve().parent.parent / "data/eval/independent_v2.json"
TOP_K = 5
logger = logging.getLogger(__name__)


def validate_labels(dataset: dict[str, Any]) -> None:
    docs = dataset["documents"]
    queries = dataset["queries"]
    validate_dataset(docs, queries)
    by_key = {item["key"]: item["text"].casefold() for item in docs}
    for query in queries:
        assert bool(query["relevant"]) == bool(query["expected"])
        assert len(set(query["relevant"])) == len(query["relevant"])
        assert all(
            any(span.casefold() in by_key[key] for key in query["relevant"])
            for span in query["expected"]
        )


def build_corpus(pipeline: RAGPipeline, run: Path, docs: list[dict]) -> dict[str, str]:
    ingestion = IngestionPipeline(
        model_name=pipeline.embedding_provider.model_name,
        provenance_tracker=ProvenanceTracker(run / "provenance.jsonl"),
    )
    results = []
    mapping = {}
    for doc in docs:
        path = run / (doc["key"] + ".txt")
        path.write_bytes(doc["text"].encode("utf-8"))
        result = ingestion.ingest_file(
            path, logical_id=logical_document_id("raglab-independent-v2", doc["key"])
        )
        assert len(result.chunks) == 1
        assert result.chunks[0].text == doc["text"]
        assert result.chunks[0].source_span == (0, len(doc["text"]))
        mapping[doc["key"]] = result.chunks[0].id
        results.append(result)
    pipeline.index_documents(results)
    with sqlite3.connect(run / "corpus.db") as conn:
        assert conn.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert {r[0] for r in conn.execute("SELECT chunk_id FROM chunks")} == set(mapping.values())
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    return mapping


def evaluate(pipeline: RAGPipeline, queries: list[dict], mapping: dict[str, str]) -> list[dict]:
    rows = []
    for mode in SearchMode:
        for query in queries:
            refs = {mapping[key] for key in query["relevant"]}
            ranked = [r.chunk_id for r in pipeline.retrieve(query["query"], TOP_K, mode)]
            result = pipeline.query(query["query"], TOP_K, mode)
            citations = result["citations"]
            ids = [c["chunk_id"] for c in citations]
            valid = []
            for citation in citations:
                stored = pipeline.store.get_chunk(citation["chunk_id"])
                valid.append(
                    stored is not None
                    and stored.document_id == citation["document_id"]
                    and stored.text[citation["span_start"] : citation["span_end"]]
                    == citation["text"]
                    and citation["text"] in result["answer"]
                )
            answer = result["answer"].casefold()
            rows.append(
                {
                    "id": query["id"],
                    "split": query["split"],
                    "mode": mode.value,
                    "refs": sorted(refs),
                    "ranked": ranked,
                    "citations": ids,
                    "valid": valid,
                    "abstained": result["abstained"],
                    "answer_spans_present": bool(refs)
                    and all(x.casefold() in answer for x in query["expected"]),
                    "latency_ms": result["latency_ms"],
                    "retrieval": metrics(ranked, refs, TOP_K) if refs else None,
                }
            )
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    summary = []
    for mode in SearchMode:
        for split in ("dev", "held_out", "adversarial"):
            group = [r for r in rows if r["mode"] == mode.value and r["split"] == split]
            positive = [r for r in group if r["refs"]]
            negative = [r for r in group if not r["refs"]]
            citation_total = sum(len(r["citations"]) for r in group)
            summary.append(
                {
                    "mode": mode.value,
                    "split": split,
                    "answerable": len(positive),
                    "unanswerable": len(negative),
                    "answerable_abstentions": sum(r["abstained"] for r in positive),
                    "unanswerable_abstentions": sum(r["abstained"] for r in negative),
                    "answer_span_hits": sum(r["answer_spans_present"] for r in positive),
                    "citation_count": citation_total,
                    "citation_valid": sum(sum(r["valid"]) for r in group),
                    "citation_relevant": sum(
                        len(set(r["citations"]) & set(r["refs"])) for r in group
                    ),
                    "recall_at_5": statistics.mean(r["retrieval"]["recall"] for r in positive),
                    "mrr_at_5": statistics.mean(r["retrieval"]["mrr"] for r in positive),
                    "median_latency_ms": statistics.median(r["latency_ms"] for r in group),
                }
            )
    return summary


def main() -> None:
    raw = DATASET.read_bytes()
    dataset = json.loads(raw)
    validate_labels(dataset)
    run = Path(tempfile.mkdtemp(prefix="independent-v2-", dir=Path.cwd()))
    pipeline = RAGPipeline(db_path=run / "corpus.db")
    mapping = build_corpus(pipeline, run, dataset["documents"])
    pipeline.close()
    pipeline = RAGPipeline(db_path=run / "corpus.db")
    rows = evaluate(pipeline, dataset["queries"], mapping)
    report = {
        "dataset_sha256": hashlib.sha256(raw).hexdigest(),
        "model": pipeline.embedding_provider.model_name,
        "documents": len(mapping),
        "queries": len(dataset["queries"]),
        "reference_occurrences": sum(len(q["relevant"]) for q in dataset["queries"]),
        "reference_coverage": 1.0,
        "summary": summarize(rows),
        "rows": rows,
    }
    pipeline.close()
    (run / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("%s", json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))
    logger.info("REPORT: %s", run / "report.json")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
