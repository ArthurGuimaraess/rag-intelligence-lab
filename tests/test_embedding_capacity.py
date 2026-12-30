import pytest
from raglab.core.embedding_capacity import (
    EmbeddingCapacity,
    EmbeddingCapacityExceededError,
    InvalidEmbeddingCapacityError,
    InvalidTokenCountError,
)

MINILM_SEQUENCE_LIMIT = 256
MINILM_CONTENT_LIMIT = 254
REQUESTED_CHUNK_SIZE = 512


def minilm_capacity():
    return EmbeddingCapacity(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        sequence_limit=MINILM_SEQUENCE_LIMIT,
        special_tokens=2,
    )


def test_minilm_content_capacity():
    assert minilm_capacity().content_limit == MINILM_CONTENT_LIMIT


@pytest.mark.parametrize(
    "requested,expected",
    [
        (64, 64),
        (128, 128),
        (254, 254),
        (255, 254),
        (512, 254),
        (8192, 254),
    ],
)
def test_effective_chunk_size(requested, expected):
    assert minilm_capacity().effective_chunk_size(requested) == expected


@pytest.mark.parametrize(
    "sequence,special,expected",
    [
        (128, 2, 126),
        (256, 2, 254),
        (512, 2, 510),
        (1024, 4, 1020),
        (8192, 0, 8192),
    ],
)
def test_model_independent_capacity(sequence, special, expected):
    capacity = EmbeddingCapacity("test-model", sequence, special)
    assert capacity.content_limit == expected


@pytest.mark.parametrize(
    "name,sequence,special",
    [
        ("", 256, 2),
        (" ", 256, 2),
        ("model", 0, 0),
        ("model", -1, 0),
        ("model", 256, -1),
        ("model", 256, 256),
        ("model", 256, 257),
        ("model", True, 0),
        ("model", 256, False),
        ("model", 256.0, 2),
    ],
)
def test_invalid_capacity(name, sequence, special):
    with pytest.raises(InvalidEmbeddingCapacityError):
        EmbeddingCapacity(name, sequence, special)


@pytest.mark.parametrize("requested", [0, -1, True, 1.5])
def test_invalid_requested_chunk_size(requested):
    with pytest.raises(InvalidEmbeddingCapacityError):
        minilm_capacity().effective_chunk_size(requested)


@pytest.mark.parametrize("count", [0, 1, 253, 254])
def test_valid_token_count(count):
    minilm_capacity().validate_token_count(count)


@pytest.mark.parametrize("count", [255, 256, 400, 512])
def test_oversized_content_rejected(count):
    with pytest.raises(EmbeddingCapacityExceededError) as error:
        minilm_capacity().validate_token_count(count)

    assert error.value.actual == count
    assert error.value.maximum == MINILM_CONTENT_LIMIT


@pytest.mark.parametrize("count", [-1, True, False, 1.5])
def test_invalid_token_count(count):
    with pytest.raises(InvalidTokenCountError):
        minilm_capacity().validate_token_count(count)


def test_model_capacity_is_not_hardcoded():
    capacity = EmbeddingCapacity("another-model", 1024, 4)

    assert capacity.effective_chunk_size(REQUESTED_CHUNK_SIZE) == REQUESTED_CHUNK_SIZE
