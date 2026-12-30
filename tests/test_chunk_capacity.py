from unittest.mock import Mock, patch

import pytest
from raglab.core.embedding_capacity import EmbeddingCapacity
from raglab.core.model_capacity import CapacityDiscoveryError
from raglab.ingestion.capacity import (
    IncompatibleChunkCapacityError,
    constrain_chunk_config,
    resolve_chunk_config,
)
from raglab.ingestion.chunking import ChunkerConfig

MODEL = "audit-model"
REQUESTED_SIZE = 512
CONTENT_LIMIT = 254
SMALL_SIZE = 128


def capacity():
    return EmbeddingCapacity(MODEL, 256, 2)


def test_requested_size_is_constrained():
    config = ChunkerConfig(chunk_size=REQUESTED_SIZE)
    effective = constrain_chunk_config(config, capacity())

    assert effective.chunk_size == CONTENT_LIMIT
    assert config.chunk_size == REQUESTED_SIZE
    assert effective is not config


def test_smaller_requested_size_is_preserved():
    config = ChunkerConfig(chunk_size=SMALL_SIZE)
    effective = constrain_chunk_config(config, capacity())

    assert effective.chunk_size == SMALL_SIZE


@pytest.mark.parametrize("strategy", ["fixed", "recursive"])
def test_other_configuration_is_preserved(strategy):
    config = ChunkerConfig(
        strategy=strategy,
        chunk_size=REQUESTED_SIZE,
        chunk_overlap=32,
        min_chunk_size=16,
    )

    effective = constrain_chunk_config(config, capacity())

    assert effective.strategy == config.strategy
    assert effective.chunk_overlap == config.chunk_overlap
    assert effective.min_chunk_size == config.min_chunk_size
    assert effective.experimental == config.experimental


@pytest.mark.parametrize("overlap", [254, 255, 300])
def test_incompatible_overlap_is_rejected(overlap):
    config = ChunkerConfig(
        chunk_size=REQUESTED_SIZE,
        chunk_overlap=overlap,
    )

    with pytest.raises(IncompatibleChunkCapacityError):
        constrain_chunk_config(config, capacity())


@pytest.mark.parametrize("minimum", [255, 300, 512])
def test_incompatible_minimum_is_rejected(minimum):
    config = ChunkerConfig(
        chunk_size=REQUESTED_SIZE,
        min_chunk_size=minimum,
    )

    with pytest.raises(IncompatibleChunkCapacityError):
        constrain_chunk_config(config, capacity())


def test_approximate_tokenizer_is_rejected():
    tokenizer = Mock()
    tokenizer.is_exact = False

    with (
        patch(
            "raglab.ingestion.capacity.get_tokenizer",
            return_value=tokenizer,
        ),
        patch("raglab.ingestion.capacity.discover_capacity") as discover,
        pytest.raises(CapacityDiscoveryError),
    ):
        resolve_chunk_config(ChunkerConfig(), MODEL)

    discover.assert_not_called()


def test_resolution_uses_selected_model():
    tokenizer = Mock()
    tokenizer.is_exact = True

    with (
        patch(
            "raglab.ingestion.capacity.get_tokenizer",
            return_value=tokenizer,
        ) as get,
        patch(
            "raglab.ingestion.capacity.discover_capacity",
            return_value=capacity(),
        ) as discover,
    ):
        effective = resolve_chunk_config(
            ChunkerConfig(),
            MODEL,
        )

    get.assert_called_once_with(MODEL)
    discover.assert_called_once_with(
        MODEL,
        tokenizer.tokenizer,
    )

    assert effective.chunk_size == CONTENT_LIMIT
