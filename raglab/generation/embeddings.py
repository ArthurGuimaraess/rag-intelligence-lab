from __future__ import annotations

import logging
import threading

import numpy as np
from sentence_transformers import SentenceTransformer

from raglab.core import ModelLoadError
from raglab.core.config import get_settings
from raglab.core.embedding_capacity import EmbeddingCapacity
from raglab.core.model_capacity import discover_capacity
from raglab.generation.embedding_guard import validate_embedding_inputs

logger = logging.getLogger(__name__)


class _EmbeddingModelCache:
    def __init__(self) -> None:
        self.model: SentenceTransformer | None = None
        self.name: str | None = None


_model_cache = _EmbeddingModelCache()
_model_lock = threading.Lock()


class LocalEmbeddingModelLoadError(ModelLoadError):
    def __init__(self, model_name: str) -> None:
        super().__init__(f"Failed to load local embedding model: {model_name}")


class InvalidRuntimeCapacityError(ValueError):
    def __init__(self) -> None:
        super().__init__("Embedding model has no valid runtime sequence limit")


def get_embedding_model(
    model_name: str | None = None,
) -> SentenceTransformer:
    name = model_name or get_settings().retrieval.semantic.model

    with _model_lock:
        if _model_cache.model is None or _model_cache.name != name:
            model = _load_model(name)
            _model_cache.model = model
            _model_cache.name = name

        assert _model_cache.model is not None
        return _model_cache.model


def _load_model(
    model_name: str | None = None,
) -> SentenceTransformer:
    name = model_name or get_settings().retrieval.semantic.model

    try:
        model = SentenceTransformer(
            name,
            local_files_only=True,
            trust_remote_code=False,
        )
    except Exception as exc:
        raise LocalEmbeddingModelLoadError(name) from exc

    logger.info("Loaded local embedding model: %s", name)

    return model


class UnsupportedEmbeddingPromptError(ValueError):
    def __init__(self) -> None:
        super().__init__("Default embedding prompts require explicit capacity validation")


def _validate_model_inputs(
    model: SentenceTransformer,
    model_name: str,
    texts: list[str],
) -> None:
    if getattr(model, "default_prompt_name", None) is not None:
        raise UnsupportedEmbeddingPromptError()

    tokenizer = model.tokenizer

    capacity = discover_capacity(model_name, tokenizer)

    runtime_limit = model.max_seq_length

    if type(runtime_limit) is not int or runtime_limit <= 0:
        raise InvalidRuntimeCapacityError()

    runtime_capacity = EmbeddingCapacity(
        model_name=model_name,
        sequence_limit=min(
            capacity.sequence_limit,
            runtime_limit,
        ),
        special_tokens=capacity.special_tokens,
    )

    validate_embedding_inputs(
        texts,
        tokenizer,
        runtime_capacity,
    )


def embed_texts(
    texts: list[str], model_name: str | None = None, batch_size: int = 32, normalize: bool = True
) -> np.ndarray:
    name = model_name or get_settings().retrieval.semantic.model
    model = get_embedding_model(name)
    _validate_model_inputs(model, name, texts)
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=normalize,
        show_progress_bar=False,
    )
    return embeddings.astype(np.float32)


def embed_query(query: str, model_name: str | None = None, normalize: bool = True) -> np.ndarray:
    embeddings = embed_texts([query], model_name=model_name, normalize=normalize)
    result: np.ndarray = embeddings[0]
    return result


class EmbeddingProvider:
    def __init__(
        self, model_name: str | None = None, batch_size: int = 32, normalize: bool = True
    ) -> None:
        self.model_name = model_name or get_settings().retrieval.semantic.model
        self.batch_size = batch_size
        self.normalize = normalize
        self._model = get_embedding_model(self.model_name)

    @property
    def dimension(self) -> int:
        dim = self._model.get_embedding_dimension()
        assert dim is not None
        return dim

    def embed(self, texts: list[str]) -> np.ndarray:
        return embed_texts(
            texts, model_name=self.model_name, batch_size=self.batch_size, normalize=self.normalize
        )

    def embed_query(self, query: str) -> np.ndarray:
        return embed_query(query, model_name=self.model_name, normalize=self.normalize)
