from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from raglab.core import ChunkingError
from raglab.core.config import get_settings

logger = logging.getLogger(__name__)


class InvalidChunkSizeError(ValueError):
    def __init__(self) -> None:
        super().__init__("chunk_size must be positive")


class InvalidChunkOverlapError(ValueError):
    def __init__(self) -> None:
        super().__init__("chunk_overlap must be nonnegative")


class InvalidMinimumChunkSizeError(ValueError):
    def __init__(self) -> None:
        super().__init__("min_chunk_size must be positive")


class ChunkCharacterBudgetError(ChunkingError):
    def __init__(self) -> None:
        super().__init__("Cannot fit a source character within the token budget")


class EmptyEvidenceChunkError(ChunkingError):
    def __init__(self) -> None:
        super().__init__("Cannot produce a nonempty evidence chunk")


class InvalidChunkWindowError(ChunkingError):
    def __init__(self) -> None:
        super().__init__("Invalid chunk window")


@dataclass(frozen=True, slots=True)
class ChunkerConfig:
    strategy: str = "recursive"
    chunk_size: int = 512
    chunk_overlap: int = 64
    min_chunk_size: int = 64
    experimental: bool = False

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise InvalidChunkSizeError()
        if self.chunk_overlap < 0:
            raise InvalidChunkOverlapError()
        if self.min_chunk_size <= 0:
            raise InvalidMinimumChunkSizeError()
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be less than chunk_size")
        if self.min_chunk_size > self.chunk_size:
            raise ValueError("min_chunk_size must not exceed chunk_size")
        if self.strategy == "semantic" and not self.experimental:
            raise ValueError("Semantic chunking is experimental. Set experimental=True to enable.")


class Tokenizer:
    def __init__(self, model_name: str | None = None) -> None:
        self._model_name = model_name or get_settings().retrieval.semantic.model
        self._tokenizer: Any = None
        self._max_length = 512
        self._load_attempted = False

    @property
    def tokenizer(self) -> Any:
        self._ensure_loaded()
        return self._tokenizer

    @property
    def max_length(self) -> int:
        self._ensure_loaded()
        return self._max_length

    @property
    def is_exact(self) -> bool:
        self._ensure_loaded()
        return self._tokenizer is not None

    def _load_tokenizer(self) -> None:
        if self._load_attempted:
            return

        self._load_attempted = True

        try:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                self._model_name,
                local_files_only=True,
                trust_remote_code=False,
            )

            self._tokenizer = tokenizer
            self._max_length = int(tokenizer.model_max_length)

        except Exception as exc:
            logger.warning(
                "Local tokenizer unavailable for %s: %s",
                self._model_name,
                exc,
            )
            self._tokenizer = None
            self._max_length = 512

    def _ensure_loaded(self) -> None:
        if not self._load_attempted:
            self._load_tokenizer()

    def count_tokens(self, text: str) -> int:
        self._ensure_loaded()

        if self._tokenizer is not None:
            return len(self.encode(text))

        return len(text.split())

    def encode(self, text: str) -> list[int]:
        self._ensure_loaded()

        if self._tokenizer is not None:
            tokens: list[int] = self._tokenizer.encode(
                text,
                add_special_tokens=False,
                truncation=False,
                verbose=False,
            )
            return tokens

        return []

    def decode(self, tokens: list[int]) -> str:
        self._ensure_loaded()

        if self._tokenizer is not None:
            decoded: str = self._tokenizer.decode(tokens)
            return decoded

        return " ".join(str(token) for token in tokens)

    def truncate(self, text: str, max_tokens: int) -> str:
        self._ensure_loaded()

        if self._tokenizer is not None:
            tokens = self.encode(text)
            return self.decode(tokens[:max_tokens])

        words = text.split()

        if len(words) > max_tokens:
            return " ".join(words[:max_tokens])

        return text


_tokenizer_cache: dict[str, Tokenizer] = {}


def get_tokenizer(model_name: str | None = None) -> Tokenizer:
    name = model_name or get_settings().retrieval.semantic.model

    if name not in _tokenizer_cache:
        _tokenizer_cache[name] = Tokenizer(name)

    return _tokenizer_cache[name]


class BaseChunker(ABC):
    def __init__(self, config: ChunkerConfig) -> None:
        self.config = config
        self._tokenizer = get_tokenizer()

    @abstractmethod
    def chunk(
        self, text: str, metadata: dict[str, Any] | None = None
    ) -> list[tuple[str, dict[str, Any]]]:
        pass

    def _create_chunk_metadata(
        self,
        base_metadata: dict[str, Any],
        chunk_index: int,
        token_count: int,
        start_char: int,
        end_char: int,
    ) -> dict[str, Any]:
        return {
            **base_metadata,
            "chunk_index": chunk_index,
            "token_count": token_count,
            "char_start": start_char,
            "char_end": end_char,
        }


class LosslessWindowChunker(BaseChunker):
    """Bounded windows over exact source character intervals."""

    SEPARATORS: tuple[str, ...] = ()

    def _count(self, text: str) -> int:
        return self._tokenizer.count_tokens(text)

    def _bounded_end(self, text: str, start: int) -> int:
        """Find a fitting local window using bounded growth."""
        limit = self.config.chunk_size
        length = len(text)

        low = start
        high = min(length, start + max(1, limit))

        while self._count(text[start:high]) <= limit:
            low = high

            if high == length:
                return high

            width = high - start
            high = min(length, start + width * 2)

        while low + 1 < high:
            middle = (low + high) // 2

            if self._count(text[start:middle]) <= limit:
                low = middle
            else:
                high = middle

        if low == start:
            raise ChunkCharacterBudgetError()

        return low

    def _preferred_end(self, text: str, start: int, maximum: int) -> int:
        if maximum == len(text):
            return maximum

        minimum = self.config.min_chunk_size
        midpoint = start + (maximum - start) // 2

        for separator in self.SEPARATORS:
            position = text.rfind(separator, midpoint, maximum)

            if position < midpoint:
                continue

            candidate = position + len(separator)
            count = self._count(text[start:candidate])

            if minimum <= count <= self.config.chunk_size:
                return candidate

        return maximum

    def _overlap_start(self, text: str, start: int, end: int) -> int:
        budget = self.config.chunk_overlap

        if budget == 0:
            return end

        low = start + 1
        high = end

        while low < high:
            middle = (low + high) // 2

            if self._count(text[middle:end]) <= budget:
                high = middle
            else:
                low = middle + 1

        if self._count(text[low:end]) > budget:
            return end

        return low

    def chunk(
        self, text: str, metadata: dict[str, Any] | None = None
    ) -> list[tuple[str, dict[str, Any]]]:
        if not text.strip():
            return []

        result: list[tuple[str, dict[str, Any]]] = []
        start = 0
        previous_end = 0

        while start < len(text):
            maximum = self._bounded_end(text, start)
            end = self._preferred_end(text, start, maximum)

            if end <= previous_end:
                start = previous_end
                maximum = self._bounded_end(text, start)
                end = self._preferred_end(text, start, maximum)

            value = text[start:end]
            count = self._count(value)

            if count > self.config.chunk_size or end <= start:
                raise InvalidChunkWindowError()

            chunk_metadata = self._create_chunk_metadata(
                metadata or {}, len(result), count, start, end
            )

            chunk_metadata["source_span"] = (start, end)
            chunk_metadata["indexable"] = bool(value.strip())

            result.append((value, chunk_metadata))

            if end == len(text):
                break

            previous_end = end
            start = self._overlap_start(text, start, end)

        return result


class FixedSizeChunker(LosslessWindowChunker):
    """Prefer full token-budget windows."""


class RecursiveChunker(LosslessWindowChunker):
    """Prefer hierarchical textual boundaries within bounded windows."""

    SEPARATORS = (
        "\n\n",
        "\n",
        ". ",
        "? ",
        "! ",
        "; ",
        ": ",
        ", ",
        " ",
    )


class SemanticChunker(BaseChunker):
    def __init__(self, config: ChunkerConfig, similarity_threshold: float = 0.7) -> None:
        super().__init__(config)
        self.similarity_threshold = similarity_threshold
        self._embedding_model: Any = None

    @property
    def embedding_model(self) -> Any:
        if self._embedding_model is None:
            try:
                from sentence_transformers import SentenceTransformer

                self._embedding_model = SentenceTransformer(
                    "sentence-transformers/all-MiniLM-L6-v2"
                )
            except Exception as e:
                logger.warning("Failed to load embedding model for semantic chunking: %s", e)
                self._embedding_model = None
        return self._embedding_model

    def chunk(
        self, text: str, metadata: dict[str, Any] | None = None
    ) -> list[tuple[str, dict[str, Any]]]:
        if not text.strip():
            return []

        sentences = self._split_sentences(text)
        if len(sentences) <= 1:
            token_count = self._tokenizer.count_tokens(text)
            return [
                (text, self._create_chunk_metadata(metadata or {}, 0, token_count, 0, len(text)))
            ]

        if self.embedding_model is None:
            logger.warning(
                "Semantic chunking requested but embedding model unavailable; falling back to recursive"
            )
            return RecursiveChunker(self.config).chunk(text, metadata)

        chunks = self._semantic_split(sentences)
        return self._finalize_chunks(chunks, metadata or {})

    def _split_sentences(self, text: str) -> list[str]:
        sentence_endings = re.compile(r"(?<=[.!?])\s+")
        sentences = sentence_endings.split(text.strip())
        return [s.strip() for s in sentences if s.strip()]

    def _semantic_split(self, sentences: list[str]) -> list[str]:
        embeddings = self.embedding_model.encode(sentences)
        chunks = []
        current_chunk = [sentences[0]]
        current_embedding = embeddings[0:1]

        for i in range(1, len(sentences)):
            sentence_embedding = embeddings[i : i + 1]
            similarity = self._cosine_similarity(
                current_embedding.mean(axis=0), sentence_embedding[0]
            )

            if similarity < self.similarity_threshold:
                chunks.append(" ".join(current_chunk))
                current_chunk = [sentences[i]]
                current_embedding = sentence_embedding
            else:
                current_chunk.append(sentences[i])
                current_embedding = embeddings[i : i + 1]

        if current_chunk:
            chunks.append(" ".join(current_chunk))

        return chunks

    def _cosine_similarity(self, a: list[float], b: list[float]) -> float:
        import numpy as np

        a_arr = np.array(a)
        b_arr = np.array(b)
        return float(np.dot(a_arr, b_arr) / (np.linalg.norm(a_arr) * np.linalg.norm(b_arr)))

    def _finalize_chunks(
        self, chunks: list[str], metadata: dict[str, Any]
    ) -> list[tuple[str, dict[str, Any]]]:
        result: list[tuple[str, dict[str, Any]]] = []
        char_offset = 0

        for i, chunk_text in enumerate(chunks):
            token_count = self._tokenizer.count_tokens(chunk_text)
            if token_count > self.config.chunk_size:
                sub_chunks = RecursiveChunker(self.config).chunk(chunk_text, {})
                for sub_text, sub_meta in sub_chunks:
                    result.append(
                        (
                            sub_text,
                            self._create_chunk_metadata(
                                {**metadata, **sub_meta},
                                len(result),
                                sub_meta["token_count"],
                                char_offset + sub_meta["char_start"],
                                char_offset + sub_meta["char_end"],
                            ),
                        )
                    )
            else:
                result.append(
                    (
                        chunk_text,
                        self._create_chunk_metadata(
                            metadata, i, token_count, char_offset, char_offset + len(chunk_text)
                        ),
                    )
                )
            char_offset += len(chunk_text)

        return result


def create_chunker(
    config: ChunkerConfig | None = None, *, model_name: str | None = None
) -> BaseChunker:
    if config is None:
        settings = get_settings()
        config = ChunkerConfig(
            strategy=settings.ingestion.chunking.strategy,
            chunk_size=settings.ingestion.chunking.chunk_size,
            chunk_overlap=settings.ingestion.chunking.chunk_overlap,
            min_chunk_size=settings.ingestion.chunking.min_chunk_size,
        )

    if config.strategy == "fixed":
        chunker: BaseChunker = FixedSizeChunker(config)
    elif config.strategy == "recursive":
        chunker = RecursiveChunker(config)
    elif config.strategy == "semantic":
        chunker = SemanticChunker(config)
    else:
        raise ChunkingError(f"Unknown chunking strategy: {config.strategy}")

    if model_name is not None:
        chunker._tokenizer = get_tokenizer(model_name)
    return chunker
