from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from raglab.core.embedding_capacity import EmbeddingCapacity


class UnsupportedEmbeddingInputError(ValueError):
    def __init__(self) -> None:
        super().__init__("Embedding input must contain nonempty text")


class ExactTokenizer(Protocol):
    def encode(
        self,
        text: str,
        *,
        add_special_tokens: bool,
        truncation: bool,
        verbose: bool,
    ) -> list[int]: ...


def validate_embedding_inputs(
    texts: Sequence[str],
    tokenizer: ExactTokenizer,
    capacity: EmbeddingCapacity,
) -> None:
    for text in texts:
        if not isinstance(text, str) or not text.strip():
            raise UnsupportedEmbeddingInputError()

        tokens = tokenizer.encode(
            text,
            add_special_tokens=False,
            truncation=False,
            verbose=False,
        )

        capacity.validate_token_count(len(tokens))
