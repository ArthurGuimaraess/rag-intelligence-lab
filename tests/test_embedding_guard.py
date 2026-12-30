from unittest.mock import Mock

import pytest
from raglab.core.embedding_capacity import (
    EmbeddingCapacity,
    EmbeddingCapacityExceededError,
)
from raglab.generation.embedding_guard import (
    UnsupportedEmbeddingInputError,
    validate_embedding_inputs,
)

MODEL = "audit-model"
CONTENT_LIMIT = 254


def capacity():
    return EmbeddingCapacity(MODEL, 256, 2)


def tokenizer():
    backend = Mock()
    backend.encode.side_effect = lambda text, **kwargs: list(range(len(text.split())))
    return backend


@pytest.mark.parametrize("count", [1, 128, 253, 254])
def test_accepts_valid_token_counts(count):
    validate_embedding_inputs(
        ["evidence " * count],
        tokenizer(),
        capacity(),
    )


@pytest.mark.parametrize("count", [255, 256, 512, 1000])
def test_rejects_oversized_inputs(count):
    with pytest.raises(EmbeddingCapacityExceededError):
        validate_embedding_inputs(
            ["evidence " * count],
            tokenizer(),
            capacity(),
        )


@pytest.mark.parametrize("text", ["", " ", "\n\t"])
def test_rejects_empty_evidence(text):
    with pytest.raises(UnsupportedEmbeddingInputError):
        validate_embedding_inputs(
            [text],
            tokenizer(),
            capacity(),
        )


def test_validates_every_input_in_batch():
    with pytest.raises(EmbeddingCapacityExceededError):
        validate_embedding_inputs(
            ["valid evidence", "evidence " * 255],
            tokenizer(),
            capacity(),
        )


def test_uses_nontruncating_tokenization():
    backend = tokenizer()

    validate_embedding_inputs(
        ["valid evidence"],
        backend,
        capacity(),
    )

    backend.encode.assert_called_once_with(
        "valid evidence",
        add_special_tokens=False,
        truncation=False,
        verbose=False,
    )


def test_empty_batch_does_not_tokenize():
    backend = tokenizer()

    validate_embedding_inputs([], backend, capacity())

    backend.encode.assert_not_called()


def test_capacity_is_model_independent():
    other_capacity = EmbeddingCapacity(
        "other-model",
        1024,
        2,
    )

    validate_embedding_inputs(
        ["evidence " * 512],
        tokenizer(),
        other_capacity,
    )


def test_exact_boundary_is_accepted():
    backend = tokenizer()

    validate_embedding_inputs(
        ["evidence " * CONTENT_LIMIT],
        backend,
        capacity(),
    )
