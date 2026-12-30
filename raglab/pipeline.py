from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from raglab.core import DocumentLoadError
from raglab.core.config import get_settings
from raglab.generation import (
    EmbeddingProvider,
    GenerationResult,
    RetrievalResult,
    SearchMode,
    get_llm_provider,
)
from raglab.generation.evidence import choose_evidence
from raglab.index import (
    BM25Index,
    NumpyVectorIndex,
    VectorIndex,
    create_store,
)
from raglab.index.store import ChunkRecord, DocumentRecord
from raglab.ingestion.pipeline import IngestionPipeline, IngestionResult
from raglab.retrieval import HybridRetriever


class InvalidIndexSnapshotError(ValueError):
    def __init__(self) -> None:
        super().__init__("Invalid, conflicting, or incomplete index snapshot")


class InvalidEmbeddingBatchError(ValueError):
    def __init__(self) -> None:
        super().__init__("Invalid embedding batch shape or non-finite values")


@dataclass
class RAGPipeline:
    vector_index: VectorIndex | None = field(default=None, init=False)
    lexical_index: BM25Index | None = field(default=None, init=False)
    store: Any = field(default=None, init=False)
    embedding_provider: EmbeddingProvider = field(default_factory=EmbeddingProvider)
    retriever: HybridRetriever | None = field(default=None)
    _next_index_id: int = field(default=0)

    def __init__(self, db_path: Path | None = None, store_path: Path | None = None) -> None:
        settings = get_settings()
        self._db_path = db_path or settings.storage.database_path
        self._store_path = store_path or settings.storage.database_path
        self._initialized = False
        self.embedding_provider = EmbeddingProvider()
        self._next_index_id = 0
        self._revision = -1
        self._lock = threading.RLock()

    def initialize(self) -> None:
        with self._lock:
            if self._initialized:
                return
            self.store = create_store(Path(self._db_path))
            try:
                with self.store.transaction(write=False):
                    self._restore_snapshot()
            except BaseException:
                self.store.close()
                raise
            self._initialized = True

    def _build_snapshot(
        self, records: list[ChunkRecord]
    ) -> tuple[NumpyVectorIndex, BM25Index, HybridRetriever]:
        vector = NumpyVectorIndex(dimension=self.embedding_provider.dimension, normalize=True)
        lex = get_settings().index.lexical
        lexical = BM25Index(
            k1=lex.k1, b=lex.b, tokenizer=lex.tokenizer, ngram_range=lex.ngram_range
        )
        ids: list[int] = []
        for record in records:
            index_id = record.vector_index_id
            if (
                index_id is None
                or index_id < 0
                or record.lexical_index_id != index_id
                or not record.text.strip()
            ):
                raise InvalidIndexSnapshotError()
            ids.append(index_id)
        if len(set(ids)) != len(ids):
            raise InvalidIndexSnapshotError()
        if records:
            texts = [record.text for record in records]
            embeddings = self.embedding_provider.embed(texts)
            if (
                embeddings.shape != (len(texts), self.embedding_provider.dimension)
                or not np.isfinite(embeddings).all()
                or (np.linalg.norm(embeddings, axis=1) == 0).any()
            ):
                raise InvalidEmbeddingBatchError()
            vector.add(embeddings, np.asarray(ids, dtype=np.int64))
            lexical.add(texts, ids)
        hybrid = get_settings().retrieval.hybrid
        retriever = HybridRetriever(
            vector_index=vector,
            lexical_index=lexical,
            store=self.store,
            vector_weight=hybrid.weights[0],
            lexical_weight=hybrid.weights[1],
            rrf_k=hybrid.rrf_k,
            model_name=self.embedding_provider.model_name,
        )
        return vector, lexical, retriever

    def _publish_snapshot(
        self,
        snapshot: tuple[NumpyVectorIndex, BM25Index, HybridRetriever],
        revision: int,
        records: list[ChunkRecord],
    ) -> None:
        self.vector_index, self.lexical_index, self.retriever = snapshot
        self._revision = revision
        self._next_index_id = (
            max(
                (r.vector_index_id for r in records if r.vector_index_id is not None),
                default=-1,
            )
            + 1
        )

    def _restore_snapshot(self) -> None:
        revision = self.store.index_revision()
        if revision != self._revision or self.retriever is None:
            records = self.store.list_indexed_chunks()
            self._publish_snapshot(self._build_snapshot(records), revision, records)

    def _write_result(self, result: IngestionResult, next_id: int) -> int:
        doc = result.document
        chunks = [
            chunk
            for chunk in result.chunks
            if chunk.text.strip() and chunk.metadata.get("indexable") is not False
        ]
        if not chunks:
            return next_id
        if (
            result.provenance.document_id.value != doc.id
            or result.provenance.content_hash.value != doc.content_hash
            or any(chunk.document_id != doc.id for chunk in chunks)
            or len({chunk.id for chunk in chunks}) != len(chunks)
            or tuple(chunk.id for chunk in chunks) != result.provenance.chunk_hashes
        ):
            raise InvalidIndexSnapshotError()
        previous = self.store.get_document_by_source(doc.source_path)
        existing = self.store.get_chunks_by_document(doc.id)
        stored = self.store.get_document(doc.id)
        if (
            stored is not None
            and stored.source_path == doc.source_path
            and stored.content_hash == doc.content_hash
            and self.store.get_provenance(doc.id) is not None
            and len(existing) == len(chunks)
            and all(
                old.chunk_id == new.id
                and old.text == new.text
                and old.ordinal == new.ordinal
                and old.token_count == new.token_count
                and old.metadata == json.dumps(new.metadata)
                and old.page_number == new.page_number
                and old.source_span
                == (
                    f"{new.source_span[0]}-{new.source_span[1]}"
                    if new.source_span is not None
                    else None
                )
                for old, new in zip(existing, chunks, strict=True)
            )
        ):
            return next_id
        old_ids = {chunk.chunk_id: chunk.vector_index_id for chunk in existing}
        # A source path represents the current indexed version, not a history.
        if previous is not None and previous.document_id != doc.id:
            self.store.delete_document(previous.document_id)
        for chunk in chunks:
            other = self.store.get_chunk(chunk.id)
            if other is not None and other.document_id != doc.id:
                raise InvalidIndexSnapshotError()
        self.store.upsert_document(
            DocumentRecord(
                document_id=doc.id,
                source_path=doc.source_path,
                content_hash=doc.content_hash,
                title=doc.metadata.get("title"),
                author=doc.metadata.get("author"),
                page_count=doc.metadata.get("page_count"),
                metadata=json.dumps(doc.metadata),
                created_at=result.provenance.ingested_at,
                updated_at=result.provenance.ingested_at,
            )
        )
        self.store.delete_chunks_by_document(doc.id)
        for chunk in chunks:
            index_id = old_ids.get(chunk.id)
            if index_id is None:
                index_id = next_id
                next_id += 1
            span = chunk.source_span
            self.store.upsert_chunk(
                ChunkRecord(
                    chunk_id=chunk.id,
                    document_id=doc.id,
                    ordinal=chunk.ordinal,
                    text=chunk.text,
                    token_count=chunk.token_count,
                    metadata=json.dumps(chunk.metadata),
                    page_number=chunk.page_number,
                    source_span=f"{span[0]}-{span[1]}" if span is not None else None,
                    vector_index_id=index_id,
                    lexical_index_id=index_id,
                    created_at=datetime.now(UTC),
                )
            )
        provenance = result.provenance.to_dict()
        provenance["metadata"] = json.dumps(provenance["metadata"])
        provenance["chunk_hashes"] = json.dumps(provenance["chunk_hashes"])
        self.store.upsert_provenance(provenance)
        return next_id

    def index_documents(self, results: list[IngestionResult]) -> None:
        with self._lock:
            self.initialize()
            pending = [
                result
                for result in results
                if not result.skipped
                and any(
                    chunk.text.strip() and chunk.metadata.get("indexable") is not False
                    for chunk in result.chunks
                )
            ]
            if not pending:
                return
            with self.store.transaction():
                current = self.store.list_indexed_chunks()
                next_id = (
                    max(
                        (r.vector_index_id for r in current if r.vector_index_id is not None),
                        default=-1,
                    )
                    + 1
                )
                for result in pending:
                    next_id = self._write_result(result, next_id)
                records = self.store.list_indexed_chunks()
                revision = self.store.index_revision()
                if revision == self._revision:
                    return
                snapshot = self._build_snapshot(records)
            # The previous in-memory snapshot remains untouched until commit succeeds.
            self._publish_snapshot(snapshot, revision, records)

    def retrieve(
        self, query: str, top_k: int = 10, mode: SearchMode = SearchMode.HYBRID
    ) -> list[RetrievalResult]:
        with self._lock:
            self.initialize()
            with self.store.transaction(write=False):
                self._restore_snapshot()
                assert self.retriever is not None
                return self.retriever.search(query, top_k=top_k, mode=mode)

    def generate(
        self,
        prompt: str,
        retrieved_chunks: list[RetrievalResult],
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> GenerationResult:
        provider = get_llm_provider()

        context = "\n\n".join(
            f"[Source {i + 1}] {chunk.text}" for i, chunk in enumerate(retrieved_chunks[:5])
        )

        full_prompt = f"""Context:
{context}

Question: {prompt}

Please answer the question based on the provided context. If the context doesn't contain relevant information, say "I don't have enough information to answer this question."

Answer:
"""

        start_time = time.perf_counter()
        result = provider.generate(
            prompt=full_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        latency_ms = (time.perf_counter() - start_time) * 1000
        return GenerationResult(
            text=result.text,
            model=result.model,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            latency_ms=latency_ms,
            finish_reason=result.finish_reason,
            metadata=result.metadata,
        )

    def query(
        self,
        question: str,
        top_k: int = 5,
        mode: SearchMode = SearchMode.HYBRID,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        # The normal QA path is offline and extractive. Explicit low-level
        # generate() remains available to callers choosing another provider.
        started = time.perf_counter()
        results = self.retrieve(question, top_k=top_k, mode=mode) if question.strip() else []
        policy = get_settings().generation.abstention
        evidence = choose_evidence(question, results, self.embedding_provider, policy)
        citations: list[dict[str, Any]] = []
        passages: list[str] = []
        remaining = max_tokens
        for item in evidence:
            chunk = item.result
            words = len(chunk.text.split())
            if words > remaining:
                continue
            remaining -= words
            rank = len(citations) + 1
            citations.append(
                {
                    "rank": rank,
                    "chunk_id": chunk.chunk_id,
                    "document_id": chunk.document_id,
                    "text": chunk.text,
                    "span_start": 0,
                    "span_end": len(chunk.text),
                    "verified": True,
                    "score": chunk.score,
                    "source": chunk.source.value,
                    "metadata": chunk.metadata,
                    "lexical_coverage": item.coverage,
                    "semantic_similarity": item.similarity,
                }
            )
            passages.append(f"[{rank}] {chunk.text}")
        abstained = not citations
        answer = (
            "I don't have enough evidence to answer this question."
            if abstained
            else "\n\n".join(passages)
        )
        return {
            "question": question,
            "answer": answer,
            "retrieved_chunks": citations,
            "citations": citations,
            "retrieval_candidate_count": len(results),
            "method": mode.value,
            "model": "local-extractive-evidence",
            "answer_mode": "extractive_evidence",
            "abstained": abstained,
            "abstention_reason": "insufficient_evidence_or_budget" if abstained else None,
            "latency_ms": (time.perf_counter() - started) * 1000,
            "tokens_used": {"prompt": 0, "completion": 0},
            "extractive_word_count": max_tokens - remaining,
        }

    def ingest(self, path: Path, force: bool = False) -> IngestionResult | list[IngestionResult]:
        pipeline = IngestionPipeline(model_name=self.embedding_provider.model_name)

        if path.is_file():
            return self._retry_uncommitted(pipeline, pipeline.ingest_file(path, force=force))
        elif path.is_dir():
            return [
                self._retry_uncommitted(pipeline, result)
                for result in pipeline.ingest_directory(path, force=force)
            ]
        else:
            raise DocumentLoadError(f"Path does not exist: {path}")

    def _retry_uncommitted(
        self, pipeline: IngestionPipeline, result: IngestionResult
    ) -> IngestionResult:
        if result.skipped and result.document.id:
            self.initialize()
            record = self.store.get_document(result.document.id)
            chunks = self.store.get_chunks_by_document(result.document.id)
            if record is None or {chunk.chunk_id for chunk in chunks} != set(
                result.provenance.chunk_hashes
            ):
                return pipeline.ingest_file(Path(result.document.source_path), force=True)
        return result

    def full_pipeline(
        self,
        path: Path,
        query: str,
        top_k: int = 5,
        force_reindex: bool = False,
    ) -> dict[str, Any]:
        results = self.ingest(path, force=force_reindex)
        batch = results if isinstance(results, list) else [results]
        self.index_documents(batch)

        query_result = self.query(query, top_k=top_k)
        query_result["documents_ingested"] = len([result for result in batch if not result.skipped])

        return query_result

    def close(self) -> None:
        with self._lock:
            if self._initialized and self.store:
                self.store.close()
            self._initialized = False
            self._revision = -1
            self.retriever = None
            self.vector_index = None
            self.lexical_index = None

    @property
    def stats(self) -> dict[str, Any]:
        with self._lock:
            if not self._initialized:
                return {"status": "not initialized"}
            with self.store.transaction(write=False):
                self._restore_snapshot()
                return {
                    "vector_index_size": self.vector_index.size if self.vector_index else 0,
                    "lexical_index_size": self.lexical_index.size if self.lexical_index else 0,
                    "store_stats": self.store.get_stats(),
                }


def reset_pipeline() -> None:
    pass
