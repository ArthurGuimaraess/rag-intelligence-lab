from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from raglab.core.identity import document_version_id

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class DocumentID:
    value: str

    @classmethod
    def generate(cls, source_path: str | Path, content_hash: str) -> DocumentID:
        combined = f"{source_path}:{content_hash}".encode()
        doc_id = hashlib.sha256(combined).hexdigest()[:32]
        return cls(doc_id)

    @classmethod
    def from_string(cls, value: str) -> DocumentID:
        return cls(value)


@dataclass(frozen=True, slots=True)
class ContentHash:
    value: str
    algorithm: str = "blake2b-256"

    @classmethod
    def compute(cls, content: bytes, algorithm: str = "blake2b-256") -> ContentHash:
        if algorithm == "blake2b-256":
            h: Any = hashlib.blake2b(content, digest_size=32)
        elif algorithm == "sha256":
            h = hashlib.sha256(content)
        else:
            raise ValueError(f"Unsupported hash algorithm: {algorithm}")
        return cls(h.hexdigest(), algorithm)

    def verify(self, content: bytes) -> bool:
        return self.compute(content, self.algorithm).value == self.value


@dataclass(frozen=True, slots=True)
class ProvenanceRecord:
    document_id: DocumentID
    source_path: str
    content_hash: ContentHash
    metadata: dict[str, Any]
    ingested_at: datetime
    file_size: int
    file_modified: datetime
    loader_used: str
    chunk_count: int
    chunk_hashes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id.value,
            "source_path": self.source_path,
            "content_hash": self.content_hash.value,
            "content_hash_algorithm": self.content_hash.algorithm,
            "metadata": self.metadata,
            "ingested_at": self.ingested_at.isoformat(),
            "file_size": self.file_size,
            "file_modified": self.file_modified.isoformat(),
            "loader_used": self.loader_used,
            "chunk_count": self.chunk_count,
            "chunk_hashes": list(self.chunk_hashes),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProvenanceRecord:
        return cls(
            document_id=DocumentID(data["document_id"]),
            source_path=data["source_path"],
            content_hash=ContentHash(
                data["content_hash"], data.get("content_hash_algorithm", "blake2b-256")
            ),
            metadata=data["metadata"],
            ingested_at=datetime.fromisoformat(data["ingested_at"]),
            file_size=data["file_size"],
            file_modified=datetime.fromisoformat(data["file_modified"]),
            loader_used=data["loader_used"],
            chunk_count=data["chunk_count"],
            chunk_hashes=tuple(data.get("chunk_hashes", [])),
        )


@dataclass(frozen=True, slots=True)
class IngestionEvidence:
    source_path: str | Path
    content: bytes
    metadata: dict[str, Any]
    chunk_hashes: tuple[str, ...]
    loader_used: str
    logical_id: str | None = None


class ProvenanceTracker:
    def __init__(self, storage_path: Path | None = None) -> None:
        self.storage_path = storage_path or Path("data/provenance.jsonl")
        self._records: dict[str, ProvenanceRecord] = {}
        self._load()

    def _load(self) -> None:
        if not self.storage_path.exists():
            return
        try:
            with self.storage_path.open("r", encoding="utf-8") as f:
                for raw_line in f:
                    line = raw_line.strip()
                    if not line:
                        continue
                    record = ProvenanceRecord.from_dict(json.loads(line))
                    self._records[record.document_id.value] = record
        except Exception as e:
            logger.warning("Failed to load provenance records: %s", e)

    def _save(self, record: ProvenanceRecord) -> None:
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        with self.storage_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record.to_dict()) + "\n")

    def record_ingestion(
        self,
        source_path: str | Path,
        content: bytes,
        metadata: dict[str, Any],
        chunk_hashes: list[str],
        loader_used: str,
    ) -> ProvenanceRecord:
        return self.record_evidence(
            IngestionEvidence(
                source_path=source_path,
                content=content,
                metadata=metadata,
                chunk_hashes=tuple(chunk_hashes),
                loader_used=loader_used,
            )
        )

    def record_evidence(self, evidence: IngestionEvidence) -> ProvenanceRecord:
        content_hash = ContentHash.compute(evidence.content)
        source_path = str(evidence.source_path)

        if evidence.logical_id is None:
            document_id = DocumentID.generate(source_path, content_hash.value)
        else:
            document_id = DocumentID(document_version_id(evidence.logical_id, evidence.content))

        stat = Path(source_path).stat()

        record = ProvenanceRecord(
            document_id=document_id,
            source_path=source_path,
            content_hash=content_hash,
            metadata=evidence.metadata,
            ingested_at=datetime.utcnow(),
            file_size=stat.st_size,
            file_modified=datetime.fromtimestamp(stat.st_mtime),
            loader_used=evidence.loader_used,
            chunk_count=len(evidence.chunk_hashes),
            chunk_hashes=evidence.chunk_hashes,
        )

        self._save(record)
        self._records[document_id.value] = record

        logger.info(
            "Recorded provenance for document %s (%s)",
            document_id.value,
            source_path,
        )

        return record

    def get_record(self, document_id: str | DocumentID) -> ProvenanceRecord | None:
        key = document_id.value if isinstance(document_id, DocumentID) else document_id
        return self._records.get(key)

    def get_record_by_source(self, source_path: str | Path) -> ProvenanceRecord | None:
        path_str = str(source_path)
        return max(
            (record for record in self._records.values() if record.source_path == path_str),
            key=lambda record: record.ingested_at,
            default=None,
        )

    def is_unchanged(self, source_path: str | Path, content: bytes) -> bool:
        record = self.get_record_by_source(source_path)
        if record is None:
            return False

        content_hash = ContentHash.compute(content)
        expected = DocumentID.generate(str(source_path), content_hash.value)

        return record.document_id == expected and record.content_hash == content_hash

    def list_all(self) -> list[ProvenanceRecord]:
        return list(self._records.values())

    def remove(self, document_id: str | DocumentID) -> bool:
        key = document_id.value if isinstance(document_id, DocumentID) else document_id
        if key in self._records:
            del self._records[key]
            self._rewrite_all()
            return True
        return False

    def _rewrite_all(self) -> None:
        with self.storage_path.open("w", encoding="utf-8") as f:
            for record in self._records.values():
                f.write(json.dumps(record.to_dict()) + "\n")


_default_tracker: ProvenanceTracker | None = None


def get_provenance_tracker() -> ProvenanceTracker:
    global _default_tracker
    if _default_tracker is None:
        _default_tracker = ProvenanceTracker()
    return _default_tracker
