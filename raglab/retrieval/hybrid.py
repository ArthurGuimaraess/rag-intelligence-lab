from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from raglab.core import RetrievalError as CoreRetrievalError
from raglab.index import LexicalIndex, VectorIndex


class RetrievalError(CoreRetrievalError):
    pass


logger = logging.getLogger(__name__)


class SearchMode(StrEnum):
    LEXICAL = "lexical"
    SEMANTIC = "semantic"
    HYBRID = "hybrid"


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    chunk_id: str
    document_id: str
    text: str
    score: float
    rank: int
    source: SearchMode
    metadata: dict[str, Any]


def rrf_fuse(
    result_lists: list[list[tuple[str, float]]],
    k: int = 60,
    weights: list[float] | None = None,
) -> list[tuple[str, float]]:
    """
    Reciprocal Rank Fusion (RRF) for combining ranked result lists.

    Args:
        result_lists: List of (doc_id, score) lists from different retrievers
        k: RRF constant (default 60)
        weights: Optional weights for each retriever (must sum to 1.0)

    Returns:
        Fused list of (doc_id, fused_score) sorted by fused score descending
    """
    if not result_lists:
        return []

    num_retrievers = len(result_lists)
    if weights is None:
        weights = [1.0 / num_retrievers] * num_retrievers
    elif len(weights) != num_retrievers:
        raise RetrievalError("Weights length must match number of result lists")
    elif abs(sum(weights) - 1.0) > 1e-6:
        raise RetrievalError("Weights must sum to 1.0")

    rrf_scores: dict[str, float] = {}

    for retriever_idx, results in enumerate(result_lists):
        weight = weights[retriever_idx]
        for rank, (doc_id, _) in enumerate(results):
            rrf_score = weight / (k + rank + 1)
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + rrf_score

    sorted_results = sorted(rrf_scores.items(), key=lambda x: (-x[1], x[0]))
    return sorted_results


class HybridRetriever:
    def __init__(
        self,
        vector_index: VectorIndex | None = None,
        lexical_index: LexicalIndex | None = None,
        store: Any = None,
        vector_weight: float = 0.5,
        lexical_weight: float = 0.5,
        rrf_k: int = 60,
        default_top_k: int = 10,
        *,
        model_name: str | None = None,
    ) -> None:
        if vector_index is None and lexical_index is None:
            raise RetrievalError("At least one index must be provided")

        if abs(vector_weight + lexical_weight - 1.0) > 1e-6:
            raise RetrievalError("Vector and lexical weights must sum to 1.0")

        self.vector_index = vector_index
        self.lexical_index = lexical_index
        self.store = store
        self.vector_weight = vector_weight
        self.lexical_weight = lexical_weight
        self.rrf_k = rrf_k
        self.default_top_k = default_top_k
        self.model_name = model_name

        self._weights = [vector_weight, lexical_weight]

    def search(
        self,
        query: str,
        top_k: int | None = None,
        mode: SearchMode = SearchMode.HYBRID,
    ) -> list[RetrievalResult]:
        top_k = top_k or self.default_top_k

        if mode == SearchMode.SEMANTIC:
            if self.vector_index is None:
                raise RetrievalError("Semantic search requested but vector index not available")
            return self._semantic_search(query, top_k)

        elif mode == SearchMode.LEXICAL:
            if self.lexical_index is None:
                raise RetrievalError("Lexical search requested but lexical index not available")
            return self._lexical_search(query, top_k)

        elif mode == SearchMode.HYBRID:
            if self.vector_index is None:
                return self._lexical_search(query, top_k)
            if self.lexical_index is None:
                return self._semantic_search(query, top_k)
            return self._hybrid_search(query, top_k)

        else:
            raise RetrievalError(f"Unknown search mode: {mode}")

    def _semantic_search(self, query: str, top_k: int) -> list[RetrievalResult]:
        assert self.vector_index is not None
        from raglab.generation.embeddings import embed_query

        query_embedding = embed_query(query, model_name=self.model_name)

        vector_ids, scores = self.vector_index.search(query_embedding.reshape(1, -1), top_k * 2)

        results = []
        if self.store:
            chunks = self.store.get_chunks_by_vector_ids(vector_ids[0].tolist())
            chunk_map = {c.vector_index_id: c for c in chunks}
        else:
            chunk_map = {}

        for rank, (vector_id, score) in enumerate(zip(vector_ids[0], scores[0], strict=False)):
            if vector_id == -1:
                continue
            chunk = chunk_map.get(int(vector_id))
            if chunk:
                results.append(
                    RetrievalResult(
                        chunk_id=chunk.chunk_id,
                        document_id=chunk.document_id,
                        text=chunk.text,
                        score=float(score),
                        rank=rank,
                        source=SearchMode.SEMANTIC,
                        metadata={"vector_index_id": int(vector_id)},
                    )
                )

        return results[:top_k]

    def _lexical_search(self, query: str, top_k: int) -> list[RetrievalResult]:
        assert self.lexical_index is not None
        lexical_ids, scores = self.lexical_index.search([query], top_k * 2)

        results = []
        if self.store:
            chunks = self.store.get_chunks_by_lexical_ids(lexical_ids[0].tolist())
            chunk_map = {c.lexical_index_id: c for c in chunks}
        else:
            chunk_map = {}

        for rank, (lexical_id, score) in enumerate(zip(lexical_ids[0], scores[0], strict=False)):
            if lexical_id == -1:
                continue
            chunk = chunk_map.get(int(lexical_id))
            if chunk:
                results.append(
                    RetrievalResult(
                        chunk_id=chunk.chunk_id,
                        document_id=chunk.document_id,
                        text=chunk.text,
                        score=float(score),
                        rank=rank,
                        source=SearchMode.LEXICAL,
                        metadata={"lexical_index_id": int(lexical_id)},
                    )
                )

        return results[:top_k]

    def _hybrid_search(self, query: str, top_k: int) -> list[RetrievalResult]:
        assert self.vector_index is not None
        assert self.lexical_index is not None
        from raglab.generation.embeddings import embed_query

        query_embedding = embed_query(query, model_name=self.model_name)

        vector_ids, vector_scores = self.vector_index.search(
            query_embedding.reshape(1, -1), top_k * 2
        )
        lexical_ids, lexical_scores = self.lexical_index.search([query], top_k * 2)

        vector_results = [
            (str(vid), float(score))
            for vid, score in zip(vector_ids[0], vector_scores[0], strict=False)
            if vid != -1
        ]
        lexical_results = [
            (str(lid), float(score))
            for lid, score in zip(lexical_ids[0], lexical_scores[0], strict=False)
            if lid != -1
        ]

        fused = rrf_fuse([vector_results, lexical_results], k=self.rrf_k, weights=self._weights)

        results = []
        all_index_ids = [int(cid) for cid, _ in fused if cid.isdigit()]
        if self.store:
            chunks = self.store.get_chunks_by_vector_ids(all_index_ids)
            chunk_map = {c.vector_index_id: c for c in chunks}
        else:
            chunk_map = {}

        for rank, (chunk_id, fused_score) in enumerate(fused):
            if not chunk_id.isdigit():
                continue
            chunk = chunk_map.get(int(chunk_id))
            if chunk:
                results.append(
                    RetrievalResult(
                        chunk_id=chunk.chunk_id,
                        document_id=chunk.document_id,
                        text=chunk.text,
                        score=fused_score,
                        rank=rank,
                        source=SearchMode.HYBRID,
                        metadata={"fused_score": fused_score},
                    )
                )

        return results[:top_k]
