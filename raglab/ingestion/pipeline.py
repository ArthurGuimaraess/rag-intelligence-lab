from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from raglab.core import Chunk, ChunkingError, Document, DocumentLoadError, IngestionError
from raglab.core.config import get_settings
from raglab.ingestion.capacity import resolve_chunk_config
from raglab.ingestion.chunking import ChunkerConfig, create_chunker
from raglab.ingestion.loaders import get_default_registry
from raglab.ingestion.provenance import (
    ContentHash,
    DocumentID,
    IngestionEvidence,
    ProvenanceRecord,
    get_provenance_tracker,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class IngestionResult:
    document: Document
    chunks: list[Chunk]
    provenance: ProvenanceRecord
    skipped: bool = False
    skip_reason: str | None = None


class IngestionPipeline:
    def __init__(
        self,
        chunker_config: ChunkerConfig | None = None,
        registry: Any | None = None,
        provenance_tracker: Any | None = None,
        *,
        model_name: str | None = None,
    ) -> None:
        self.chunker_config = chunker_config
        self.registry = registry or get_default_registry()
        self.provenance_tracker = provenance_tracker or get_provenance_tracker()
        name = model_name or get_settings().retrieval.semantic.model
        requested = chunker_config or create_chunker().config
        effective = resolve_chunk_config(requested, name)
        self._chunker = create_chunker(effective, model_name=name)

    def ingest_file(
        self,
        path: Path,
        force: bool = False,
        *,
        logical_id: str | None = None,
    ) -> IngestionResult:
        logger.info("Ingesting file: %s", path)

        if not path.exists():
            raise DocumentLoadError("File does not exist", source_path=str(path))

        if not path.is_file():
            raise DocumentLoadError("Path is not a file", source_path=str(path))

        content = path.read_bytes()

        if logical_id is None and not force and self.provenance_tracker.is_unchanged(path, content):
            logger.info("File unchanged since last ingestion, skipping: %s", path)
            existing_record = self.provenance_tracker.get_record_by_source(path)
            if existing_record:
                return IngestionResult(
                    document=Document(
                        id=existing_record.document_id.value,
                        source_path=existing_record.source_path,
                        content_hash=existing_record.content_hash.value,
                        metadata=existing_record.metadata,
                        created_at=existing_record.ingested_at,
                    ),
                    chunks=[],
                    provenance=existing_record,
                    skipped=True,
                    skip_reason="File unchanged since last ingestion",
                )

        try:
            loader = self.registry.get_loader(path)
            if loader is None:
                raise DocumentLoadError(
                    f"No loader available for {path.suffix}",
                    source_path=str(path),
                )

            text, metadata = loader.load(path)

        except DocumentLoadError:
            raise
        except Exception as e:
            raise DocumentLoadError(
                f"Failed to load document: {e}",
                source_path=str(path),
                details={"error": str(e)},
            ) from e

        try:
            chunk_results = self._chunker.chunk(text, metadata)
        except Exception as e:
            raise ChunkingError(
                f"Failed to chunk document: {e}",
                details={"error": str(e)},
            ) from e

        if not chunk_results:
            raise ChunkingError("No chunks produced from document")

        # Preserve non-indexable spans in document metadata, not as evidence IDs.
        intervals = [
            {"text": value, "source_span": meta.get("source_span"), "ordinal": i}
            for i, (value, meta) in enumerate(chunk_results)
            if not value.strip()
        ]
        metadata = {**metadata, "non_indexable_intervals": intervals}

        doc = Document.create(
            source_path=str(path),
            content=content,
            metadata=metadata,
            title=metadata.get("title"),
            author=metadata.get("author"),
            page_count=metadata.get("page_count"),
            logical_id=logical_id,
        )

        chunks = []
        chunk_hashes = []
        indexable = (
            (i, value, meta) for i, (value, meta) in enumerate(chunk_results) if value.strip()
        )
        for i, chunk_text, chunk_metadata in indexable:
            token_count = chunk_metadata.get("token_count", 0)

            chunk = Chunk.create(
                document_id=doc.id,
                ordinal=i,
                text=chunk_text,
                token_count=token_count,
                metadata=chunk_metadata,
                page_number=chunk_metadata.get("page_number"),
                source_span=chunk_metadata.get("source_span"),
                versioned_identity=logical_id is not None,
            )
            chunks.append(chunk)
            chunk_hashes.append(chunk.id)

        if logical_id is None:
            provenance = self.provenance_tracker.record_ingestion(
                source_path=str(path),
                content=content,
                metadata=metadata,
                chunk_hashes=chunk_hashes,
                loader_used=loader.__class__.__name__,
            )
        else:
            provenance = self.provenance_tracker.record_evidence(
                IngestionEvidence(
                    source_path=str(path),
                    content=content,
                    metadata=metadata,
                    chunk_hashes=tuple(chunk_hashes),
                    loader_used=loader.__class__.__name__,
                    logical_id=logical_id,
                )
            )

        return IngestionResult(
            document=doc,
            chunks=chunks,
            provenance=provenance,
        )

    def ingest_directory(
        self,
        path: Path,
        recursive: bool = True,
        force: bool = False,
        extensions: set[str] | None = None,
    ) -> list[IngestionResult]:
        if not path.exists():
            raise IngestionError(f"Directory does not exist: {path}")
        if not path.is_dir():
            raise IngestionError(f"Path is not a directory: {path}")

        if extensions is None:
            extensions = {".pdf", ".txt", ".md", ".markdown"}

        results = []
        pattern = "**/*" if recursive else "*"

        for file_path in path.glob(pattern):
            if file_path.is_file() and file_path.suffix.lower() in extensions:
                try:
                    result = self.ingest_file(file_path, force=force)
                    results.append(result)
                except (DocumentLoadError, ChunkingError) as e:
                    logger.exception("Failed to ingest %s", file_path)
                    results.append(
                        IngestionResult(
                            document=Document(
                                id="",
                                source_path=str(file_path),
                                content_hash="",
                                metadata={},
                                created_at=datetime.utcnow(),
                            ),
                            chunks=[],
                            provenance=ProvenanceRecord(
                                document_id=DocumentID.from_string(""),
                                source_path=str(file_path),
                                content_hash=ContentHash(value="", algorithm="blake2b-256"),
                                metadata={},
                                ingested_at=datetime.utcnow(),
                                file_size=0,
                                file_modified=datetime.utcnow(),
                                loader_used="",
                                chunk_count=0,
                                chunk_hashes=(),
                            ),
                            skipped=True,
                            skip_reason=str(e),
                        )
                    )

        return results
