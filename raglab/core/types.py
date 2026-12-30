from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from raglab.core.identity import (
    chunk_identity,
    document_version_id,
)


class RetrievalMethod(StrEnum):
    LEXICAL = "lexical"
    SEMANTIC = "semantic"
    HYBRID = "hybrid"
    RERANKED = "reranked"


class GenerationProviderType(StrEnum):
    DETERMINISTIC = "deterministic"
    FREELLM_API = "freellmapi"


class ChunkingStrategy(StrEnum):
    FIXED = "fixed"
    RECURSIVE = "recursive"
    SEMANTIC = "semantic"


class AdversarialType(StrEnum):
    INJECTION = "injection"
    NEGATION = "negation"
    DISTRACTION = "distraction"
    UNANSWERABLE = "unanswerable"
    MULTI_HOP = "multi_hop"
    MULTI_DOCUMENT = "multi_document"
    AMBIGUOUS = "ambiguous"


@dataclass(frozen=True, slots=True)
class Document:
    id: str
    source_path: str
    content_hash: str
    metadata: dict[str, Any]
    created_at: datetime
    title: str | None = None
    author: str | None = None
    page_count: int | None = None

    @classmethod
    def create(
        cls,
        source_path: str | Path,
        content: bytes,
        metadata: dict[str, Any] | None = None,
        title: str | None = None,
        author: str | None = None,
        page_count: int | None = None,
        *,
        logical_id: str | None = None,
    ) -> Document:
        content_hash = hashlib.blake2b(content, digest_size=32).hexdigest()
        if logical_id is None:
            payload = f"{source_path}:{content_hash}".encode()
            doc_id = hashlib.sha256(payload).hexdigest()[:32]
        else:
            doc_id = document_version_id(logical_id, content)
        return cls(
            id=doc_id,
            source_path=str(source_path),
            content_hash=content_hash,
            metadata=metadata or {},
            created_at=datetime.utcnow(),
            title=title,
            author=author,
            page_count=page_count,
        )


@dataclass(frozen=True, slots=True)
class Chunk:
    id: str
    document_id: str
    ordinal: int
    text: str
    token_count: int
    metadata: dict[str, Any]
    embedding: list[float] | None = None
    page_number: int | None = None
    source_span: tuple[int, int] | None = None

    @classmethod
    def create(
        cls,
        document_id: str,
        ordinal: int,
        text: str,
        token_count: int,
        metadata: dict[str, Any] | None = None,
        page_number: int | None = None,
        source_span: tuple[int, int] | None = None,
        *,
        versioned_identity: bool = False,
    ) -> Chunk:
        if versioned_identity:
            chunk_id = chunk_identity(document_id, ordinal, text)
        else:
            payload = f"{document_id}:{ordinal}:{text[:100]}".encode()
            chunk_id = hashlib.sha256(payload).hexdigest()[:32]
        return cls(
            id=chunk_id,
            document_id=document_id,
            ordinal=ordinal,
            text=text,
            token_count=token_count,
            metadata=metadata or {},
            page_number=page_number,
            source_span=source_span,
        )


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    chunk_id: str
    score: float
    rank: int
    method: RetrievalMethod
    document_id: str | None = None
    text_preview: str | None = None


@dataclass(frozen=True, slots=True)
class Citation:
    chunk_id: str
    span_start: int
    span_end: int
    text_span: str
    verified: bool
    document_id: str | None = None
    page_number: int | None = None


@dataclass(frozen=True, slots=True)
class GenerationResult:
    answer: str
    citations: tuple[Citation, ...]
    abstained: bool
    confidence: float
    evidence_coverage: float
    provider: GenerationProviderType
    model: str
    retrieval_results: tuple[RetrievalResult, ...] = field(default_factory=tuple)
    abstention_reason: str | None = None

    @property
    def has_valid_citations(self) -> bool:
        return all(c.verified for c in self.citations)


@dataclass(frozen=True, slots=True)
class EvaluationSample:
    question: str
    answerable: bool
    relevant_chunk_ids: tuple[str, ...]
    adversarial_type: AdversarialType | None = None
    graded_relevance: dict[str, int] | None = None
    expected_answer: str | None = None


@dataclass(frozen=True, slots=True)
class RetrievalMetrics:
    recall_at_k: dict[int, float]
    precision_at_k: dict[int, float]
    mrr: float
    ndcg_at_k: dict[int, float]
    latency_ms: float
    queries_evaluated: int


@dataclass(frozen=True, slots=True)
class GenerationMetrics:
    citation_validity_rate: float
    abstention_accuracy: float
    evidence_coverage_mean: float
    answer_length_mean: float
    queries_evaluated: int
