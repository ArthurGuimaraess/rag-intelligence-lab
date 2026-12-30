from __future__ import annotations

from dataclasses import dataclass


class InvalidEmbeddingCapacityError(ValueError):
    def __init__(self) -> None:
        super().__init__("Invalid embedding capacity configuration")


class EmbeddingCapacityExceededError(ValueError):
    def __init__(self, actual: int, maximum: int) -> None:
        self.actual = actual
        self.maximum = maximum
        super().__init__(f"Content requires {actual} tokens; maximum is {maximum}")


class InvalidTokenCountError(ValueError):
    def __init__(self) -> None:
        super().__init__("Token count must be a nonnegative integer")


@dataclass(frozen=True, slots=True)
class EmbeddingCapacity:
    model_name: str
    sequence_limit: int
    special_tokens: int

    def __post_init__(self) -> None:
        if (
            not isinstance(self.model_name, str)
            or not self.model_name.strip()
            or type(self.sequence_limit) is not int
            or type(self.special_tokens) is not int
            or self.sequence_limit <= 0
            or self.special_tokens < 0
            or self.special_tokens >= self.sequence_limit
        ):
            raise InvalidEmbeddingCapacityError()

    @property
    def content_limit(self) -> int:
        return self.sequence_limit - self.special_tokens

    def effective_chunk_size(self, requested: int) -> int:
        if type(requested) is not int or requested <= 0:
            raise InvalidEmbeddingCapacityError()

        return min(requested, self.content_limit)

    def validate_token_count(self, count: int) -> None:
        if type(count) is not int or count < 0:
            raise InvalidTokenCountError()

        if count > self.content_limit:
            raise EmbeddingCapacityExceededError(
                actual=count,
                maximum=self.content_limit,
            )
