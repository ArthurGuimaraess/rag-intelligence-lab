"""Framework-independent boundary for the local web ingestion inbox."""

from __future__ import annotations

from http import HTTPStatus
from pathlib import Path

MAX_INGEST_BYTES = 10 * 1024 * 1024
MAX_TOTAL_BYTES = 50 * 1024 * 1024
MAX_INGEST_FILES = 200
ALLOWED_EXTENSIONS = frozenset({".txt", ".md", ".markdown", ".pdf"})


class IngestPathError(ValueError):
    def __init__(self, status: HTTPStatus, detail: str) -> None:
        super().__init__(detail)
        self.status = status


def _validate_entry(entry: Path, root: Path) -> None:
    if entry.is_symlink() or entry.is_junction() or not entry.resolve().is_relative_to(root):
        raise IngestPathError(HTTPStatus.FORBIDDEN, "Linked path not allowed")


def allowed_ingest_path(requested: str, root: Path) -> Path:
    resolved_root = root.resolve()
    if root.absolute() != resolved_root:
        raise IngestPathError(HTTPStatus.FORBIDDEN, "Linked ingestion directory not allowed")
    raw = Path(requested)
    candidate = raw if raw.is_absolute() else resolved_root / raw
    path = candidate.resolve()
    if not path.is_relative_to(resolved_root):
        raise IngestPathError(HTTPStatus.FORBIDDEN, "Path outside ingestion directory")
    if candidate.absolute() != path:
        raise IngestPathError(HTTPStatus.FORBIDDEN, "Indirect path not allowed")
    if not path.exists():
        raise IngestPathError(HTTPStatus.NOT_FOUND, "Path not found")
    if path.is_file() and path.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise IngestPathError(HTTPStatus.BAD_REQUEST, "Unsupported file type")
    files = 0
    total = 0
    for entry in [path] if path.is_file() else path.rglob("*"):
        _validate_entry(entry, resolved_root)
        if entry.is_file() and entry.suffix.lower() in ALLOWED_EXTENSIONS:
            files += 1
            size = entry.stat().st_size
            total += size
            if size > MAX_INGEST_BYTES or files > MAX_INGEST_FILES or total > MAX_TOTAL_BYTES:
                raise IngestPathError(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "Ingestion limit exceeded"
                )
    if not files:
        raise IngestPathError(HTTPStatus.BAD_REQUEST, "No supported files")
    return path
