from __future__ import annotations

from dataclasses import replace

from raglab.core.embedding_capacity import EmbeddingCapacity
from raglab.core.model_capacity import (
    CapacityDiscoveryError,
    discover_capacity,
)
from raglab.ingestion.chunking import ChunkerConfig, get_tokenizer


class IncompatibleChunkCapacityError(ValueError):
    def __init__(self) -> None:
        super().__init__("Chunk overlap or minimum size exceeds model capacity")


def constrain_chunk_config(
    config: ChunkerConfig,
    capacity: EmbeddingCapacity,
) -> ChunkerConfig:
    size = capacity.effective_chunk_size(config.chunk_size)

    if config.chunk_overlap >= size or config.min_chunk_size > size:
        raise IncompatibleChunkCapacityError()

    return replace(config, chunk_size=size)


def resolve_chunk_config(
    config: ChunkerConfig,
    model_name: str,
) -> ChunkerConfig:
    tokenizer = get_tokenizer(model_name)

    if not tokenizer.is_exact:
        raise CapacityDiscoveryError(model_name)

    capacity = discover_capacity(
        model_name,
        tokenizer.tokenizer,
    )

    return constrain_chunk_config(config, capacity)
