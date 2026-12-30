"""Versioned identities independent of physical source locations."""

from __future__ import annotations

import hashlib
import json
import unicodedata

IDENTITY_VERSION = "raglab.identity.v1"


class InvalidLogicalSourceError(ValueError):
    """Namespace and source key must be non-empty."""

    def __init__(self) -> None:
        super().__init__("Namespace and source key must be non-empty")


class InvalidLogicalDocumentError(ValueError):
    """Logical document ID must be non-empty."""

    def __init__(self) -> None:
        super().__init__("Logical document ID must be non-empty")


class InvalidDocumentVersionError(ValueError):
    """Document version ID must be non-empty."""

    def __init__(self) -> None:
        super().__init__("Document version ID must be non-empty")


class InvalidChunkOrdinalError(ValueError):
    """Ordinal must be a non-negative integer."""

    def __init__(self) -> None:
        super().__init__("Ordinal must be a non-negative integer")


class EmptyChunkError(ValueError):
    """Chunk text must be non-empty."""

    def __init__(self) -> None:
        super().__init__("Chunk text must be non-empty")


def _digest(domain: str, *parts: str) -> str:
    payload = json.dumps(
        [IDENTITY_VERSION, domain, *parts],
        ensure_ascii=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def logical_document_id(namespace: str, source_key: str) -> str:
    """Identify a logical source without using its physical path."""
    namespace = unicodedata.normalize("NFC", namespace)
    source_key = unicodedata.normalize("NFC", source_key)

    if not namespace.strip() or not source_key.strip():
        raise InvalidLogicalSourceError()

    return _digest("logical-document", namespace, source_key)


def document_version_id(logical_id: str, content: bytes) -> str:
    """Identify a particular byte-exact version of a logical source."""
    if not logical_id.strip():
        raise InvalidLogicalDocumentError()

    content_hash = hashlib.sha256(content).hexdigest()
    return _digest("document-version", logical_id, content_hash)


def chunk_identity(
    version_id: str,
    ordinal: int,
    text: str,
) -> str:
    """Identify a chunk using its complete, unmodified text."""
    if not version_id.strip():
        raise InvalidDocumentVersionError()

    if type(ordinal) is not int or ordinal < 0:
        raise InvalidChunkOrdinalError()

    if not text.strip():
        raise EmptyChunkError()

    text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()

    return _digest("chunk", version_id, str(ordinal), text_hash)
