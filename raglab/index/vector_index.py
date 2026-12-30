from __future__ import annotations

import importlib.util
import logging
import pickle
import struct
import threading
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from raglab.core import RetrievalError

logger = logging.getLogger(__name__)

IndexBackend = Literal["numpy", "faiss"]

DEFAULT_DTYPE = np.dtype(np.float32)
EXPECTED_NDIM = 2


class VectorIndexError(RetrievalError):
    pass


class VectorIndex(ABC):
    def __init__(self, dimension: int, dtype: np.dtype = DEFAULT_DTYPE) -> None:
        if dimension <= 0:
            raise VectorIndexError("Dimension must be positive")
        self.dimension = dimension
        self.dtype = dtype
        self._size = 0
        self._lock = threading.RLock()

    @property
    def size(self) -> int:
        return self._size

    @abstractmethod
    def add(self, vectors: np.ndarray, ids: np.ndarray | None = None) -> np.ndarray:
        pass

    @abstractmethod
    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        pass

    @abstractmethod
    def remove(self, ids: np.ndarray) -> int:
        pass

    @abstractmethod
    def save(self, path: Path) -> None:
        pass

    @classmethod
    @abstractmethod
    def load(cls, path: Path) -> VectorIndex:
        pass

    def _validate_vectors(self, vectors: np.ndarray) -> np.ndarray:
        if vectors.ndim != 2:
            raise VectorIndexError(f"Expected 2D array, got {vectors.ndim}D")
        if vectors.shape[1] != self.dimension:
            raise VectorIndexError(
                f"Vector dimension mismatch: expected {self.dimension}, got {vectors.shape[1]}"
            )
        if not np.isfinite(vectors).all():
            raise VectorIndexError("Vectors contain NaN or infinity")
        return vectors.astype(self.dtype, copy=False)

    def _validate_queries(self, queries: np.ndarray) -> np.ndarray:
        if queries.ndim == 1:
            queries = queries.reshape(1, -1)
        return self._validate_vectors(queries)

    def _l2_normalize(self, vectors: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        zero_mask = norms == 0
        if zero_mask.any():
            logger.warning("Zero-norm vectors detected, leaving as zeros")
            norms = np.where(zero_mask, 1.0, norms)
        normalized = vectors / norms
        normalized[zero_mask.squeeze(axis=1)] = 0.0
        return normalized  # type: ignore[no-any-return]


class NumpyVectorIndex(VectorIndex):
    MAGIC = b"RAGLAB_VEC"
    VERSION = 1

    def __init__(
        self,
        dimension: int,
        dtype: np.dtype = DEFAULT_DTYPE,
        normalize: bool = True,
    ) -> None:
        super().__init__(dimension, dtype)
        self.normalize = normalize
        self._vectors: NDArray[Any] = np.empty((0, dimension), dtype=dtype)
        self._ids: NDArray[np.int64] = np.empty(0, dtype=np.int64)
        self._id_to_idx: dict[int, int] = {}

    def add(self, vectors: np.ndarray, ids: np.ndarray | None = None) -> np.ndarray:
        vectors = self._validate_vectors(vectors)
        if self.normalize:
            vectors = self._l2_normalize(vectors)

        n = vectors.shape[0]
        if ids is None:
            ids = np.arange(self._size, self._size + n, dtype=np.int64)
        else:
            ids = np.asarray(ids, dtype=np.int64)
            if ids.shape != (n,):
                raise VectorIndexError("IDs shape must match vectors shape")
            if len(set(ids)) != n:
                raise VectorIndexError("Duplicate IDs provided")
            if any(id_val in self._id_to_idx for id_val in ids):
                raise VectorIndexError("One or more IDs already exist")

        with self._lock:
            self._vectors = np.vstack([self._vectors, vectors])
            self._ids = np.concatenate([self._ids, ids])
            for i, id_val in enumerate(ids):
                self._id_to_idx[int(id_val)] = self._size + i
            self._size += n

        return ids

    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        queries = self._validate_queries(queries)
        if self.normalize:
            queries = self._l2_normalize(queries)

        if self._size == 0:
            return (
                np.full((queries.shape[0], k), -1, dtype=np.int64),
                np.full((queries.shape[0], k), -1.0, dtype=self.dtype),
            )

        k = min(k, self._size)
        with self._lock:
            scores = queries @ self._vectors.T

        indices = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        row_indices = np.arange(queries.shape[0])[:, None]
        top_scores = scores[row_indices, indices]

        sort_order = np.argsort(-top_scores, axis=1)
        sorted_indices = indices[row_indices, sort_order]
        sorted_scores = top_scores[row_indices, sort_order]

        result_ids = self._ids[sorted_indices]
        result_scores = sorted_scores.astype(self.dtype)

        return result_ids, result_scores

    def remove(self, ids: np.ndarray) -> int:
        ids = np.asarray(ids, dtype=np.int64)
        with self._lock:
            mask = np.isin(self._ids, ids, invert=True)
            removed = int((~mask).sum())
            if removed == 0:
                return 0
            self._vectors = self._vectors[mask]
            self._ids = self._ids[mask]
            self._id_to_idx = {int(id_val): i for i, id_val in enumerate(self._ids)}
            self._size = len(self._ids)
        return removed

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, path.open("wb") as f:
            f.write(self.MAGIC)
            f.write(struct.pack("<II", self.VERSION, self.dimension))
            f.write(struct.pack("<?", self.normalize))
            f.write(struct.pack("<Q", self._size))
            if self._size > 0:
                f.write(self._ids.astype(np.int64).tobytes())
                f.write(self._vectors.astype(self.dtype).tobytes())
        logger.info("Saved NumpyVectorIndex to %s (size=%d)", path, self._size)

    @classmethod
    def load(cls, path: Path) -> NumpyVectorIndex:
        with path.open("rb") as f:
            magic = f.read(len(cls.MAGIC))
            if magic != cls.MAGIC:
                raise VectorIndexError(f"Invalid file format: expected magic {cls.MAGIC!r}")

            version, dimension = struct.unpack("<II", f.read(8))
            if version != cls.VERSION:
                raise VectorIndexError(f"Unsupported version: {version}")

            normalize = struct.unpack("<?", f.read(1))[0]
            size = struct.unpack("<Q", f.read(8))[0]

            index = cls(dimension=dimension, normalize=normalize)
            if size > 0:
                ids_bytes = f.read(size * 8)
                vec_dtype = np.dtype(np.float32)
                vectors_bytes = f.read(size * dimension * vec_dtype.itemsize)
                index._ids = np.frombuffer(ids_bytes, dtype=np.int64)
                index._vectors = np.frombuffer(vectors_bytes, dtype=vec_dtype).reshape(
                    size, dimension
                )
                index._id_to_idx = {int(id_val): i for i, id_val in enumerate(index._ids)}
                index._size = size
        logger.info("Loaded NumpyVectorIndex from %s (size=%d)", path, index._size)
        return index

    def get_vector(self, id_val: int) -> NDArray[Any] | None:
        with self._lock:
            idx = self._id_to_idx.get(id_val)
            if idx is None:
                return None
            return self._vectors[idx].copy()  # type: ignore[no-any-return]


class FaissVectorIndex(VectorIndex):
    def __init__(
        self,
        dimension: int,
        dtype: np.dtype = DEFAULT_DTYPE,
        normalize: bool = True,
    ) -> None:
        super().__init__(dimension, dtype)
        self.normalize = normalize
        self._index: Any = None
        self._ids: NDArray[np.int64] = np.empty(0, dtype=np.int64)
        self._id_to_idx: dict[int, int] = {}
        self._init_faiss()

    def _init_faiss(self) -> None:
        try:
            import faiss

            self._faiss = faiss
            self._index = faiss.IndexFlatIP(self.dimension)
        except ImportError as e:
            raise VectorIndexError("FAISS not available") from e

    def add(self, vectors: np.ndarray, ids: np.ndarray | None = None) -> np.ndarray:
        vectors = self._validate_vectors(vectors)
        if self.normalize:
            vectors = self._l2_normalize(vectors)

        n = vectors.shape[0]
        if ids is None:
            ids = np.arange(self._size, self._size + n, dtype=np.int64)
        else:
            ids = np.asarray(ids, dtype=np.int64)
            if ids.shape != (n,):
                raise VectorIndexError("IDs shape must match vectors shape")
            if len(set(ids)) != n:
                raise VectorIndexError("Duplicate IDs provided")
            if any(id_val in self._id_to_idx for id_val in ids):
                raise VectorIndexError("One or more IDs already exist")

        with self._lock:
            self._index.add(vectors.astype(np.float32))
            self._ids = np.concatenate([self._ids, ids])
            for i, id_val in enumerate(ids):
                self._id_to_idx[int(id_val)] = self._size + i
            self._size += n

        return ids

    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        queries = self._validate_queries(queries)
        if self.normalize:
            queries = self._l2_normalize(queries)

        if self._size == 0:
            return (
                np.full((queries.shape[0], k), -1, dtype=np.int64),
                np.full((queries.shape[0], k), -1.0, dtype=self.dtype),
            )

        k = min(k, self._size)
        with self._lock:
            scores, indices = self._index.search(queries.astype(np.float32), k)

        result_ids = np.full((queries.shape[0], k), -1, dtype=np.int64)
        result_scores = np.full((queries.shape[0], k), -1.0, dtype=self.dtype)

        for i in range(queries.shape[0]):
            valid = indices[i] >= 0
            if valid.any():
                result_ids[i, valid] = self._ids[indices[i, valid]]
                result_scores[i, valid] = scores[i, valid].astype(self.dtype)

        return result_ids, result_scores

    def remove(self, ids: np.ndarray) -> int:
        raise VectorIndexError("FAISS IndexFlatIP does not support removal; rebuild index instead")

    def save(self, path: Path) -> None:
        import faiss

        path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            faiss.write_index(self._index, str(path.with_suffix(".faiss")))
            metadata = {
                "dimension": self.dimension,
                "normalize": self.normalize,
                "dtype": self.dtype,
                "ids": self._ids,
            }
            with path.with_suffix(".meta").open("wb") as f:
                pickle.dump(metadata, f)
        logger.info("Saved FaissVectorIndex to %s (size=%d)", path, self._size)

    @classmethod
    def load(cls, path: Path) -> FaissVectorIndex:
        import faiss

        index = cls.__new__(cls)
        index._faiss = faiss
        index._index = faiss.read_index(str(path.with_suffix(".faiss")))
        with path.with_suffix(".meta").open("rb") as f:
            metadata = pickle.load(f)
        index.dimension = metadata["dimension"]
        index.normalize = metadata["normalize"]
        index.dtype = np.dtype(metadata.get("dtype", np.float32))
        index._ids = metadata["ids"]
        index._id_to_idx = {int(id_val): i for i, id_val in enumerate(index._ids)}
        index._size = len(index._ids)
        index._lock = threading.RLock()
        logger.info("Loaded FaissVectorIndex from %s (size=%d)", path, index._size)
        return index


def create_vector_index(
    backend: IndexBackend,
    dimension: int,
    dtype: np.dtype = DEFAULT_DTYPE,
    normalize: bool = True,
) -> VectorIndex:
    if backend == "numpy":
        return NumpyVectorIndex(dimension=dimension, dtype=dtype, normalize=normalize)
    elif backend == "faiss":
        return FaissVectorIndex(dimension=dimension, dtype=dtype, normalize=normalize)
    else:
        raise VectorIndexError(f"Unknown backend: {backend}")


def is_faiss_available() -> bool:
    return importlib.util.find_spec("faiss") is not None
