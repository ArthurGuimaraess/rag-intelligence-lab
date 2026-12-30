from __future__ import annotations

import logging
import struct
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from raglab.core import RetrievalError

logger = logging.getLogger(__name__)


class LexicalIndexError(RetrievalError):
    pass


class LexicalIndex(ABC):
    def __init__(self) -> None:
        self._size = 0
        self._doc_ids: list[int] = []
        self._documents: list[str] = []

    @property
    def size(self) -> int:
        return self._size

    @abstractmethod
    def add(self, documents: list[str], doc_ids: list[int]) -> list[int]:
        pass

    @abstractmethod
    def search(self, queries: list[str], k: int) -> tuple[np.ndarray, np.ndarray]:
        pass

    @abstractmethod
    def remove(self, doc_ids: list[int]) -> int:
        pass

    @abstractmethod
    def save(self, path: Path) -> None:
        pass

    @classmethod
    @abstractmethod
    def load(cls, path: Path) -> LexicalIndex:
        pass


class BM25Index(LexicalIndex):
    MAGIC = b"RAGLAB_BM25"
    VERSION = 1

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        tokenizer: str = "word",
        ngram_range: tuple[int, int] = (1, 2),
    ) -> None:
        super().__init__()
        self.k1 = k1
        self.b = b
        self.tokenizer = tokenizer
        self.ngram_range = ngram_range
        self._bm25: BM25Okapi | None = None
        self._tokenized_docs: list[list[str]] = []

    def _tokenize(self, text: str) -> list[str]:
        if self.tokenizer == "word":
            tokens = text.lower().split()
        elif self.tokenizer == "char":
            tokens = list(text.lower())
        else:
            raise LexicalIndexError(f"Unknown tokenizer: {self.tokenizer}")

        if self.ngram_range == (1, 1):
            return tokens

        ngrams = []
        n_min, n_max = self.ngram_range
        for n in range(n_min, n_max + 1):
            for i in range(len(tokens) - n + 1):
                ngrams.append(" ".join(tokens[i : i + n]))
        return ngrams

    def add(self, documents: list[str], doc_ids: list[int]) -> list[int]:
        if len(documents) != len(doc_ids):
            raise LexicalIndexError("Documents and IDs length mismatch")
        if len(set(doc_ids)) != len(doc_ids):
            raise LexicalIndexError("Duplicate IDs provided")
        if any(id_val in self._doc_ids for id_val in doc_ids):
            raise LexicalIndexError("One or more IDs already exist")

        tokenized = [self._tokenize(doc) for doc in documents]
        self._tokenized_docs.extend(tokenized)
        self._doc_ids.extend(doc_ids)
        self._documents.extend(documents)
        self._size = len(self._doc_ids)

        self._bm25 = BM25Okapi(self._tokenized_docs, k1=self.k1, b=self.b)
        return doc_ids

    def search(self, queries: list[str], k: int) -> tuple[np.ndarray, np.ndarray]:
        if self._size == 0 or self._bm25 is None:
            return (
                np.full((len(queries), k), -1, dtype=np.int64),
                np.full((len(queries), k), -1.0, dtype=np.float32),
            )

        k = min(k, self._size)
        result_ids = np.full((len(queries), k), -1, dtype=np.int64)
        result_scores = np.full((len(queries), k), -1.0, dtype=np.float32)

        for i, query in enumerate(queries):
            tokenized_query = self._tokenize(query)
            scores = self._bm25.get_scores(tokenized_query)

            top_indices = np.argpartition(-scores, k - 1)[:k]
            top_indices = top_indices[np.argsort(-scores[top_indices])]

            result_ids[i, : len(top_indices)] = [self._doc_ids[idx] for idx in top_indices]
            result_scores[i, : len(top_indices)] = scores[top_indices].astype(np.float32)

        return result_ids, result_scores

    def remove(self, doc_ids: list[int]) -> int:
        doc_ids_set = set(doc_ids)
        keep_indices = [i for i, id_val in enumerate(self._doc_ids) if id_val not in doc_ids_set]
        removed = self._size - len(keep_indices)

        if removed == 0:
            return 0

        self._doc_ids = [self._doc_ids[i] for i in keep_indices]
        self._documents = [self._documents[i] for i in keep_indices]
        self._tokenized_docs = [self._tokenized_docs[i] for i in keep_indices]
        self._size = len(self._doc_ids)

        if self._size > 0:
            self._bm25 = BM25Okapi(self._tokenized_docs, k1=self.k1, b=self.b)
        else:
            self._bm25 = None

        return removed

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            f.write(self.MAGIC)
            f.write(struct.pack("<II", self.VERSION, self._size))
            f.write(struct.pack("<ff", self.k1, self.b))
            f.write(struct.pack("<HH", self.ngram_range[0], self.ngram_range[1]))
            f.write(self.tokenizer.encode() + b"\x00")

            for doc_id in self._doc_ids:
                f.write(struct.pack("<q", doc_id))

            for doc in self._documents:
                doc_bytes = doc.encode()
                f.write(struct.pack("<I", len(doc_bytes)))
                f.write(doc_bytes)

        logger.info("Saved BM25Index to %s (size=%d)", path, self._size)

    @classmethod
    def load(cls, path: Path) -> BM25Index:
        with path.open("rb") as f:
            magic = f.read(len(cls.MAGIC))
            if magic != cls.MAGIC:
                raise LexicalIndexError(f"Invalid file format: expected magic {cls.MAGIC!r}")

            version, size = struct.unpack("<II", f.read(8))
            if version != cls.VERSION:
                raise LexicalIndexError(f"Unsupported version: {version}")

            k1, b = struct.unpack("<ff", f.read(8))
            n_min, n_max = struct.unpack("<HH", f.read(4))
            tokenizer_bytes = bytearray()
            while True:
                byte = f.read(1)
                if not byte or byte == b"\x00":
                    break
                tokenizer_bytes.extend(byte)
            tokenizer = tokenizer_bytes.decode()

            index = cls(k1=k1, b=b, tokenizer=tokenizer, ngram_range=(n_min, n_max))
            if size > 0:
                index._doc_ids = []
                for _ in range(size):
                    index._doc_ids.append(struct.unpack("<q", f.read(8))[0])

                index._documents = []
                for _ in range(size):
                    doc_len = struct.unpack("<I", f.read(4))[0]
                    doc_bytes = f.read(doc_len)
                    index._documents.append(doc_bytes.decode())

            index._tokenized_docs = [index._tokenize(doc) for doc in index._documents]
            index._size = len(index._doc_ids)
            if index._size > 0:
                index._bm25 = BM25Okapi(index._tokenized_docs, k1=index.k1, b=index.b)

        logger.info("Loaded BM25Index from %s (size=%d)", path, index._size)
        return index


def create_lexical_index(
    backend: str = "bm25",
    **kwargs: Any,
) -> LexicalIndex:
    if backend == "bm25":
        return BM25Index(**kwargs)
    else:
        raise LexicalIndexError(f"Unknown lexical backend: {backend}")
