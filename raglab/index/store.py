from __future__ import annotations

import logging
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class DocumentRecord:
    document_id: str
    source_path: str
    content_hash: str
    title: str | None
    author: str | None
    page_count: int | None
    metadata: str
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True, slots=True)
class ChunkRecord:
    chunk_id: str
    document_id: str
    ordinal: int
    text: str
    token_count: int
    metadata: str
    page_number: int | None
    source_span: str | None
    vector_index_id: int | None
    lexical_index_id: int | None
    created_at: datetime


class SQLiteStore:
    SCHEMA_VERSION = 2

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._local = threading.local()
        self._init_db()

    def _get_conn(self) -> sqlite3.Connection:
        if not hasattr(self._local, "conn") or self._local.conn is None:
            self._local.conn = sqlite3.connect(
                self.db_path,
                check_same_thread=False,
                isolation_level="IMMEDIATE",
            )
            self._local.conn.execute("PRAGMA foreign_keys = ON")
            self._local.conn.execute("PRAGMA journal_mode = WAL")
            self._local.conn.row_factory = sqlite3.Row
        return self._local.conn  # type: ignore[no-any-return]

    @contextmanager
    def transaction(self, *, write: bool = True) -> Iterator[sqlite3.Connection]:
        """Keep nested store operations within their caller's transaction."""
        conn = self._get_conn()
        nested = conn.in_transaction
        if nested:
            conn.execute("SAVEPOINT raglab_nested")
        else:
            conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        try:
            yield conn
            if nested:
                conn.execute("RELEASE SAVEPOINT raglab_nested")
            else:
                conn.commit()
        except BaseException:
            if nested:
                conn.execute("ROLLBACK TO SAVEPOINT raglab_nested")
                conn.execute("RELEASE SAVEPOINT raglab_nested")
            else:
                conn.rollback()
            raise

    def _init_db(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self.transaction() as conn:
            conn.executescript("""
                BEGIN IMMEDIATE;
                CREATE TABLE IF NOT EXISTS schema_info (
                    version INTEGER PRIMARY KEY,
                    applied_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    source_path TEXT NOT NULL UNIQUE,
                    content_hash TEXT NOT NULL,
                    title TEXT,
                    author TEXT,
                    page_count INTEGER,
                    metadata TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_documents_source_path ON documents(source_path);
                CREATE INDEX IF NOT EXISTS idx_documents_content_hash ON documents(content_hash);

                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    ordinal INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    token_count INTEGER NOT NULL,
                    metadata TEXT NOT NULL,
                    page_number INTEGER,
                    source_span TEXT,
                    vector_index_id INTEGER,
                    lexical_index_id INTEGER,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (document_id) REFERENCES documents(document_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks(document_id);
                CREATE INDEX IF NOT EXISTS idx_chunks_vector_index_id ON chunks(vector_index_id);
                CREATE INDEX IF NOT EXISTS idx_chunks_lexical_index_id ON chunks(lexical_index_id);

                CREATE TABLE IF NOT EXISTS index_revision (
                    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                    revision INTEGER NOT NULL
                );
                INSERT OR IGNORE INTO index_revision VALUES (1, 0);

                CREATE TRIGGER IF NOT EXISTS chunks_revision_insert
                AFTER INSERT ON chunks BEGIN
                    UPDATE index_revision SET revision = revision + 1 WHERE singleton = 1;
                END;
                CREATE TRIGGER IF NOT EXISTS chunks_revision_update
                AFTER UPDATE ON chunks BEGIN
                    UPDATE index_revision SET revision = revision + 1 WHERE singleton = 1;
                END;
                CREATE TRIGGER IF NOT EXISTS chunks_revision_delete
                AFTER DELETE ON chunks BEGIN
                    UPDATE index_revision SET revision = revision + 1 WHERE singleton = 1;
                END;

                CREATE TABLE IF NOT EXISTS provenance (
                    document_id TEXT PRIMARY KEY,
                    source_path TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    content_hash_algorithm TEXT NOT NULL,
                    metadata TEXT NOT NULL,
                    ingested_at TEXT NOT NULL,
                    file_size INTEGER NOT NULL,
                    file_modified TEXT NOT NULL,
                    loader_used TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    chunk_hashes TEXT NOT NULL,
                    FOREIGN KEY (document_id) REFERENCES documents(document_id) ON DELETE CASCADE
                );
            """)

            cursor = conn.execute(
                "SELECT version FROM schema_info WHERE version = ?", (self.SCHEMA_VERSION,)
            )
            if not cursor.fetchone():
                conn.execute(
                    "INSERT INTO schema_info (version, applied_at) VALUES (?, ?)",
                    (self.SCHEMA_VERSION, datetime.utcnow().isoformat()),
                )

    def upsert_document(self, record: DocumentRecord) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO documents (document_id, source_path, content_hash, title, author, page_count, metadata, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(document_id) DO UPDATE SET
                    source_path = excluded.source_path,
                    content_hash = excluded.content_hash,
                    title = excluded.title,
                    author = excluded.author,
                    page_count = excluded.page_count,
                    metadata = excluded.metadata,
                    updated_at = excluded.updated_at
            """,
                (
                    record.document_id,
                    record.source_path,
                    record.content_hash,
                    record.title,
                    record.author,
                    record.page_count,
                    record.metadata,
                    record.created_at.isoformat(),
                    record.updated_at.isoformat(),
                ),
            )

    def get_document(self, document_id: str) -> DocumentRecord | None:
        conn = self._get_conn()
        cursor = conn.execute("SELECT * FROM documents WHERE document_id = ?", (document_id,))
        row = cursor.fetchone()
        if row is None:
            return None
        return DocumentRecord(
            document_id=row["document_id"],
            source_path=row["source_path"],
            content_hash=row["content_hash"],
            title=row["title"],
            author=row["author"],
            page_count=row["page_count"],
            metadata=row["metadata"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    def get_document_by_source(self, source_path: str) -> DocumentRecord | None:
        conn = self._get_conn()
        cursor = conn.execute("SELECT * FROM documents WHERE source_path = ?", (source_path,))
        row = cursor.fetchone()
        if row is None:
            return None
        return DocumentRecord(
            document_id=row["document_id"],
            source_path=row["source_path"],
            content_hash=row["content_hash"],
            title=row["title"],
            author=row["author"],
            page_count=row["page_count"],
            metadata=row["metadata"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    def delete_document(self, document_id: str) -> bool:
        with self.transaction() as conn:
            cursor = conn.execute("DELETE FROM documents WHERE document_id = ?", (document_id,))
            return bool(cursor.rowcount > 0)

    def list_documents(self, limit: int = 100, offset: int = 0) -> list[DocumentRecord]:
        conn = self._get_conn()
        cursor = conn.execute(
            "SELECT * FROM documents ORDER BY created_at DESC LIMIT ? OFFSET ?", (limit, offset)
        )
        return [
            DocumentRecord(
                document_id=row["document_id"],
                source_path=row["source_path"],
                content_hash=row["content_hash"],
                title=row["title"],
                author=row["author"],
                page_count=row["page_count"],
                metadata=row["metadata"],
                created_at=datetime.fromisoformat(row["created_at"]),
                updated_at=datetime.fromisoformat(row["updated_at"]),
            )
            for row in cursor.fetchall()
        ]

    def upsert_chunk(self, record: ChunkRecord) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO chunks (chunk_id, document_id, ordinal, text, token_count, metadata, page_number, source_span, vector_index_id, lexical_index_id, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(chunk_id) DO UPDATE SET
                    document_id = excluded.document_id,
                    ordinal = excluded.ordinal,
                    text = excluded.text,
                    token_count = excluded.token_count,
                    metadata = excluded.metadata,
                    page_number = excluded.page_number,
                    source_span = excluded.source_span,
                    vector_index_id = excluded.vector_index_id,
                    lexical_index_id = excluded.lexical_index_id
            """,
                (
                    record.chunk_id,
                    record.document_id,
                    record.ordinal,
                    record.text,
                    record.token_count,
                    record.metadata,
                    record.page_number,
                    record.source_span,
                    record.vector_index_id,
                    record.lexical_index_id,
                    record.created_at.isoformat(),
                ),
            )

    def get_chunk(self, chunk_id: str) -> ChunkRecord | None:
        conn = self._get_conn()
        cursor = conn.execute("SELECT * FROM chunks WHERE chunk_id = ?", (chunk_id,))
        row = cursor.fetchone()
        if row is None:
            return None
        return ChunkRecord(
            chunk_id=row["chunk_id"],
            document_id=row["document_id"],
            ordinal=row["ordinal"],
            text=row["text"],
            token_count=row["token_count"],
            metadata=row["metadata"],
            page_number=row["page_number"],
            source_span=row["source_span"],
            vector_index_id=row["vector_index_id"],
            lexical_index_id=row["lexical_index_id"],
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    def get_chunks_by_document(self, document_id: str) -> list[ChunkRecord]:
        conn = self._get_conn()
        cursor = conn.execute(
            "SELECT * FROM chunks WHERE document_id = ? ORDER BY ordinal", (document_id,)
        )
        return [
            ChunkRecord(
                chunk_id=row["chunk_id"],
                document_id=row["document_id"],
                ordinal=row["ordinal"],
                text=row["text"],
                token_count=row["token_count"],
                metadata=row["metadata"],
                page_number=row["page_number"],
                source_span=row["source_span"],
                vector_index_id=row["vector_index_id"],
                lexical_index_id=row["lexical_index_id"],
                created_at=datetime.fromisoformat(row["created_at"]),
            )
            for row in cursor.fetchall()
        ]

    def index_revision(self) -> int:
        row = (
            self._get_conn()
            .execute("SELECT revision FROM index_revision WHERE singleton = 1")
            .fetchone()
        )
        return int(row[0])

    def list_indexed_chunks(self) -> list[ChunkRecord]:
        cursor = self._get_conn().execute("SELECT * FROM chunks ORDER BY vector_index_id, chunk_id")
        return [
            ChunkRecord(
                chunk_id=row["chunk_id"],
                document_id=row["document_id"],
                ordinal=row["ordinal"],
                text=row["text"],
                token_count=row["token_count"],
                metadata=row["metadata"],
                page_number=row["page_number"],
                source_span=row["source_span"],
                vector_index_id=row["vector_index_id"],
                lexical_index_id=row["lexical_index_id"],
                created_at=datetime.fromisoformat(row["created_at"]),
            )
            for row in cursor.fetchall()
        ]

    def get_chunks_by_vector_ids(self, vector_ids: list[int]) -> list[ChunkRecord]:
        if not vector_ids:
            return []
        placeholders = ",".join("?" * len(vector_ids))
        conn = self._get_conn()
        cursor = conn.execute(
            f"SELECT * FROM chunks WHERE vector_index_id IN ({placeholders})", vector_ids
        )
        return [
            ChunkRecord(
                chunk_id=row["chunk_id"],
                document_id=row["document_id"],
                ordinal=row["ordinal"],
                text=row["text"],
                token_count=row["token_count"],
                metadata=row["metadata"],
                page_number=row["page_number"],
                source_span=row["source_span"],
                vector_index_id=row["vector_index_id"],
                lexical_index_id=row["lexical_index_id"],
                created_at=datetime.fromisoformat(row["created_at"]),
            )
            for row in cursor.fetchall()
        ]

    def get_chunks_by_lexical_ids(self, lexical_ids: list[int]) -> list[ChunkRecord]:
        if not lexical_ids:
            return []
        placeholders = ",".join("?" * len(lexical_ids))
        conn = self._get_conn()
        cursor = conn.execute(
            f"SELECT * FROM chunks WHERE lexical_index_id IN ({placeholders})", lexical_ids
        )
        return [
            ChunkRecord(
                chunk_id=row["chunk_id"],
                document_id=row["document_id"],
                ordinal=row["ordinal"],
                text=row["text"],
                token_count=row["token_count"],
                metadata=row["metadata"],
                page_number=row["page_number"],
                source_span=row["source_span"],
                vector_index_id=row["vector_index_id"],
                lexical_index_id=row["lexical_index_id"],
                created_at=datetime.fromisoformat(row["created_at"]),
            )
            for row in cursor.fetchall()
        ]

    def delete_chunks_by_document(self, document_id: str) -> int:
        with self.transaction() as conn:
            cursor = conn.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
            return int(cursor.rowcount)

    def upsert_provenance(self, record: dict[str, Any]) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO provenance (document_id, source_path, content_hash, content_hash_algorithm, metadata, ingested_at, file_size, file_modified, loader_used, chunk_count, chunk_hashes)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(document_id) DO UPDATE SET
                    source_path = excluded.source_path,
                    content_hash = excluded.content_hash,
                    content_hash_algorithm = excluded.content_hash_algorithm,
                    metadata = excluded.metadata,
                    ingested_at = excluded.ingested_at,
                    file_size = excluded.file_size,
                    file_modified = excluded.file_modified,
                    loader_used = excluded.loader_used,
                    chunk_count = excluded.chunk_count,
                    chunk_hashes = excluded.chunk_hashes
            """,
                (
                    record["document_id"],
                    record["source_path"],
                    record["content_hash"],
                    record["content_hash_algorithm"],
                    record["metadata"],
                    record["ingested_at"],
                    record["file_size"],
                    record["file_modified"],
                    record["loader_used"],
                    record["chunk_count"],
                    record["chunk_hashes"],
                ),
            )

    def get_provenance(self, document_id: str) -> dict[str, Any] | None:
        conn = self._get_conn()
        cursor = conn.execute("SELECT * FROM provenance WHERE document_id = ?", (document_id,))
        row = cursor.fetchone()
        if row is None:
            return None
        return dict(row)

    def delete_provenance(self, document_id: str) -> bool:
        with self.transaction() as conn:
            cursor = conn.execute("DELETE FROM provenance WHERE document_id = ?", (document_id,))
            return bool(cursor.rowcount > 0)

    def get_stats(self) -> dict[str, int]:
        conn = self._get_conn()
        cursor = conn.execute("SELECT COUNT(*) as count FROM documents")
        doc_count = int(cursor.fetchone()["count"])
        cursor = conn.execute("SELECT COUNT(*) as count FROM chunks")
        chunk_count = int(cursor.fetchone()["count"])
        cursor = conn.execute("SELECT COUNT(*) as count FROM provenance")
        prov_count = int(cursor.fetchone()["count"])
        return {"documents": doc_count, "chunks": chunk_count, "provenance": prov_count}

    def close(self) -> None:
        if hasattr(self._local, "conn") and self._local.conn is not None:
            self._local.conn.close()
            self._local.conn = None

    def __del__(self) -> None:
        self.close()


def create_store(db_path: Path) -> SQLiteStore:
    return SQLiteStore(db_path)
