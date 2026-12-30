from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from raglab.core import EvaluationSample
from raglab.generation import (
    RetrievalResult,
    SearchMode,
)
from raglab.pipeline import RAGPipeline

logger = logging.getLogger(__name__)


@dataclass
class EvaluationMetrics:
    recall_at_k: float
    precision_at_k: float
    precision_at_retrieved: float
    mrr: float
    ndcg: float
    avg_latency_ms: float
    avg_prompt_tokens: float
    avg_completion_tokens: float
    error_rate: float


@dataclass
class EvaluationResult:
    query: str
    method: str
    retrieved_chunks: list[RetrievalResult]
    ground_truth_chunks: tuple[str, ...]
    metrics: EvaluationMetrics
    timestamp: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class BenchmarkSuite:
    name: str
    total_queries: int
    avg_metrics: EvaluationMetrics
    results: list[EvaluationResult] = field(default_factory=list)
    per_k_metrics: dict[int, dict[str, float]] = field(default_factory=dict)


def compute_recall_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    if not relevant_ids:
        raise ValueError("Recall requires relevance judgments")
    hits = set(retrieved_ids[:k]) & relevant_ids
    return len(hits) / len(relevant_ids)


def compute_precision_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    hits = set(retrieved_ids[:k]) & relevant_ids
    return len(hits) / k


def compute_precision_at_retrieved(
    retrieved_ids: list[str],
    relevant_ids: set[str],
) -> float:
    if len(retrieved_ids) == 0:
        return 0.0
    intersection = set(retrieved_ids).intersection(relevant_ids)
    return len(intersection) / len(retrieved_ids)


def compute_mrr(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    for i, doc_id in enumerate(retrieved_ids):
        if doc_id in relevant_ids:
            return 1.0 / (i + 1)
    return 0.0


def compute_ndcg(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    if k <= 0:
        raise ValueError("k must be positive")

    seen: set[str] = set()
    dcg = 0.0

    for i, doc_id in enumerate(retrieved_ids[:k]):
        if doc_id in relevant_ids and doc_id not in seen:
            dcg += 1.0 / float(np.log2(i + 2))
        seen.add(doc_id)

    ideal_count = min(len(relevant_ids), k)
    idcg = sum(1.0 / float(np.log2(i + 2)) for i in range(ideal_count))

    return dcg / idcg if idcg > 0 else 0.0


def evaluate_pipeline(
    pipeline: RAGPipeline,
    samples: list[EvaluationSample],
    mode: SearchMode = SearchMode.HYBRID,
    top_k: int = 10,
    k_values: tuple[int, ...] | None = None,
) -> list[EvaluationResult]:
    from time import perf_counter

    if top_k <= 0:
        raise ValueError("top_k must be positive")

    cutoffs = k_values if k_values is not None else (top_k,)
    if not cutoffs or any(k <= 0 or k > top_k for k in cutoffs):
        raise ValueError("Invalid evaluation cutoffs")

    results: list[EvaluationResult] = []

    for sample in samples:
        if not sample.answerable:
            continue

        ground_truth_ids = set(sample.relevant_chunk_ids)
        if not ground_truth_ids:
            raise ValueError("Answerable sample requires relevance judgments")

        error_type: str | None = None
        start = perf_counter()

        try:
            retrieved = pipeline.retrieve(sample.question, top_k=top_k, mode=mode)[:top_k]
        except Exception as exc:
            retrieved = []
            error_type = type(exc).__name__

        latency_ms = (perf_counter() - start) * 1000
        retrieved_ids = [r.chunk_id for r in retrieved]

        all_metrics: dict[int, dict[str, float]] = {}

        for k in sorted(set(cutoffs)):
            ids = retrieved_ids[:k]
            all_metrics[k] = {
                "recall": compute_recall_at_k(ids, ground_truth_ids, k),
                "precision": compute_precision_at_k(ids, ground_truth_ids, k),
                "precision_at_retrieved": compute_precision_at_retrieved(ids, ground_truth_ids),
                "mrr": compute_mrr(ids, ground_truth_ids),
                "ndcg": compute_ndcg(ids, ground_truth_ids, k),
            }

        primary_k = 10 if 10 in all_metrics else max(all_metrics)
        primary = all_metrics[primary_k]

        metrics = EvaluationMetrics(
            recall_at_k=primary["recall"],
            precision_at_k=primary["precision"],
            precision_at_retrieved=primary["precision_at_retrieved"],
            mrr=primary["mrr"],
            ndcg=primary["ndcg"],
            avg_latency_ms=latency_ms,
            avg_prompt_tokens=0,
            avg_completion_tokens=0,
            error_rate=float(error_type is not None),
        )

        results.append(
            EvaluationResult(
                query=sample.question,
                method=mode.value,
                retrieved_chunks=retrieved,
                ground_truth_chunks=sample.relevant_chunk_ids,
                metrics=metrics,
                timestamp=datetime.now(UTC).isoformat(),
                metadata={
                    "top_k": top_k,
                    "primary_k": primary_k,
                    "answerable": True,
                    "per_k_metrics": all_metrics,
                    "error_type": error_type,
                },
            )
        )

    return results


class InvalidReferenceCoverageError(ValueError):
    def __init__(self, missing: int, invalid: int) -> None:
        super().__init__(
            f"Invalid benchmark reference coverage: {missing} missing IDs, "
            f"{invalid} inconsistent samples. Use independently labeled corpus."
        )


def require_valid_references(samples: list[EvaluationSample], available: set[str]) -> None:
    missing = sum(
        1
        for sample in samples
        for chunk_id in sample.relevant_chunk_ids
        if chunk_id not in available
    )
    invalid = sum(bool(sample.relevant_chunk_ids) != sample.answerable for sample in samples)
    if missing or invalid:
        raise InvalidReferenceCoverageError(missing, invalid)


def run_benchmark_suite(
    pipeline: RAGPipeline,
    samples: list[EvaluationSample],
    methods: list[SearchMode] | None = None,
    k_values: tuple[int, ...] = (1, 3, 5, 10, 20),
) -> dict[str, BenchmarkSuite]:
    if methods is None:
        methods = [SearchMode.SEMANTIC, SearchMode.LEXICAL, SearchMode.HYBRID]

    if not k_values or any(k <= 0 for k in k_values):
        raise ValueError("Invalid benchmark cutoffs")

    if not any(sample.answerable for sample in samples):
        raise ValueError("Benchmark requires answerable samples")

    if isinstance(pipeline, RAGPipeline):
        pipeline.initialize()
        require_valid_references(
            samples, {record.chunk_id for record in pipeline.store.list_indexed_chunks()}
        )

    suites: dict[str, BenchmarkSuite] = {}

    for method in methods:
        method_name = method.value
        logger.info("Running benchmark for method: %s", method_name)

        results = evaluate_pipeline(
            pipeline,
            samples,
            mode=method,
            top_k=max(k_values),
            k_values=k_values,
        )

        if results:
            total_recall = sum(r.metrics.recall_at_k for r in results)
            total_precision = sum(r.metrics.precision_at_k for r in results)
            total_mrr = sum(r.metrics.mrr for r in results)
            total_ndcg = sum(r.metrics.ndcg for r in results)
            total_latency = sum(r.metrics.avg_latency_ms for r in results)
            total_prompt = sum(r.metrics.avg_prompt_tokens for r in results)
            total_completion = sum(r.metrics.avg_completion_tokens for r in results)
            error_count = sum(1 for r in results if r.metrics.error_rate > 0)

            count = len(results)
            total_precision_retrieved = sum(r.metrics.precision_at_retrieved for r in results)

            avg_metrics = EvaluationMetrics(
                recall_at_k=total_recall / count,
                precision_at_k=total_precision / count,
                precision_at_retrieved=total_precision_retrieved / count,
                mrr=total_mrr / count,
                ndcg=total_ndcg / count,
                avg_latency_ms=total_latency / count,
                avg_prompt_tokens=total_prompt / count,
                avg_completion_tokens=total_completion / count,
                error_rate=error_count / count,
            )
        else:
            avg_metrics = EvaluationMetrics(
                recall_at_k=0.0,
                precision_at_k=0.0,
                precision_at_retrieved=0.0,
                mrr=0.0,
                ndcg=0.0,
                avg_latency_ms=0.0,
                avg_prompt_tokens=0,
                avg_completion_tokens=0,
                error_rate=0.0,
            )

        per_k_metrics: dict[int, dict[str, float]] = {
            k: {
                metric: sum(r.metadata["per_k_metrics"][k][metric] for r in results) / len(results)
                for metric in (
                    "recall",
                    "precision",
                    "precision_at_retrieved",
                    "mrr",
                    "ndcg",
                )
            }
            for k in sorted(set(k_values))
        }

        suite = BenchmarkSuite(
            name=f"{method_name}_benchmark",
            total_queries=len(results),
            avg_metrics=avg_metrics,
            results=results,
            per_k_metrics=per_k_metrics,
        )
        suites[method_name] = suite

    return suites


def compare_methods(
    pipeline: RAGPipeline,
    samples: list[EvaluationSample],
    methods: list[SearchMode] | None = None,
) -> dict[str, dict[str, float]]:
    suites = run_benchmark_suite(pipeline, samples, methods)

    comparison = {}
    for method_name, suite in suites.items():
        comparison[method_name] = {
            "recall@10": suite.avg_metrics.recall_at_k,
            "precision@10": suite.avg_metrics.precision_at_k,
            "mrr": suite.avg_metrics.mrr,
            "ndcg@10": suite.avg_metrics.ndcg,
            "latency_ms": suite.avg_metrics.avg_latency_ms,
            "tokens_total": suite.avg_metrics.avg_prompt_tokens
            + suite.avg_metrics.avg_completion_tokens,
            "error_rate": suite.avg_metrics.error_rate,
        }

    return comparison


def save_results(
    results: list[EvaluationResult],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    serializable_results = []
    for r in results:
        serializable_results.append(
            {
                "query": r.query,
                "method": r.method,
                "retrieved_chunks": [
                    {
                        "chunk_id": c.chunk_id,
                        "document_id": c.document_id,
                        "text": c.text,
                        "score": c.score,
                        "rank": c.rank,
                        "source": c.source.value,
                        "metadata": c.metadata,
                    }
                    for c in r.retrieved_chunks
                ],
                "ground_truth_chunks": r.ground_truth_chunks,
                "metrics": {
                    "recall_at_k": r.metrics.recall_at_k,
                    "precision_at_k": r.metrics.precision_at_k,
                    "precision_at_retrieved": r.metrics.precision_at_retrieved,
                    "mrr": r.metrics.mrr,
                    "ndcg": r.metrics.ndcg,
                    "avg_latency_ms": r.metrics.avg_latency_ms,
                    "avg_prompt_tokens": r.metrics.avg_prompt_tokens,
                    "avg_completion_tokens": r.metrics.avg_completion_tokens,
                    "error_rate": r.metrics.error_rate,
                },
                "timestamp": r.timestamp,
                "metadata": r.metadata,
            }
        )

    with output_path.open("w") as f:
        json.dump(serializable_results, f, indent=2)

    logger.info("Saved %d evaluation results to %s", len(results), output_path)


def save_benchmark_suites(
    suites: dict[str, BenchmarkSuite],
    output_path: Path,
) -> None:
    from dataclasses import asdict

    payload = {
        "schema_version": "1.0",
        "created_at": datetime.now(UTC).isoformat(),
        "evaluation_scope": "answerable_retrieval",
        "relevance_type": "binary",
        "methods": {method: asdict(suite) for method, suite in suites.items()},
    }

    content = json.dumps(
        payload,
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
        default=_benchmark_json_default,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")


def _benchmark_json_default(value: Any) -> Any:
    from enum import Enum

    if isinstance(value, Enum):
        return value.value
    if isinstance(value, np.generic):
        return value.item()

    raise TypeError(f"Unsupported JSON type: {type(value).__name__}")
