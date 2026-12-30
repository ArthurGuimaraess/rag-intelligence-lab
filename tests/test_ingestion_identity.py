from unittest.mock import Mock

from raglab.core.identity import logical_document_id
from raglab.ingestion.pipeline import IngestionPipeline
from raglab.ingestion.provenance import ProvenanceTracker


def make_pipeline(tmp_path):
    tracker = ProvenanceTracker(tmp_path / "provenance.jsonl")
    registry = Mock()
    registry.get_loader.return_value.load.side_effect = lambda path: (
        path.read_text(encoding="utf-8"),
        {},
    )

    pipeline = IngestionPipeline(
        registry=registry,
        provenance_tracker=tracker,
    )

    pipeline._chunker = Mock()
    pipeline._chunker.chunk.side_effect = lambda text, metadata: [
        (text, {"token_count": len(text.split())})
    ]

    return pipeline, tracker


def test_versioned_ingestion_provenance_matches_document(tmp_path):
    pipeline, tracker = make_pipeline(tmp_path)
    path = tmp_path / "source.txt"
    path.write_text("scientific evidence", encoding="utf-8")

    result = pipeline.ingest_file(path, logical_id=logical_document_id("corpus", "source"))

    assert result.document.id == result.provenance.document_id.value
    assert result.chunks[0].document_id == result.document.id
    assert tracker.get_record(result.document.id) == result.provenance
    assert result.provenance.chunk_hashes == tuple(chunk.id for chunk in result.chunks)


def test_versioned_ingestion_survives_relocation(tmp_path):
    pipeline, _ = make_pipeline(tmp_path)

    a = tmp_path / "a.txt"
    b = tmp_path / "b.txt"

    for path in (a, b):
        path.write_text("same scientific evidence", encoding="utf-8")

    logical = logical_document_id("corpus", "source")

    first = pipeline.ingest_file(a, logical_id=logical)
    second = pipeline.ingest_file(b, logical_id=logical)

    assert first.document.id == second.document.id
    assert first.chunks[0].id == second.chunks[0].id
    assert first.document.source_path != second.document.source_path


def test_versioned_ingestion_content_change(tmp_path):
    pipeline, _ = make_pipeline(tmp_path)
    path = tmp_path / "source.txt"
    logical = logical_document_id("corpus", "source")

    path.write_text("first evidence", encoding="utf-8")
    first = pipeline.ingest_file(path, logical_id=logical)

    path.write_text("second evidence", encoding="utf-8")
    second = pipeline.ingest_file(path, logical_id=logical)

    assert first.document.id != second.document.id
    assert first.chunks[0].id != second.chunks[0].id


def test_versioned_ingestion_is_not_skipped_by_legacy_cache(tmp_path):
    pipeline, _ = make_pipeline(tmp_path)
    path = tmp_path / "source.txt"
    path.write_text("scientific evidence", encoding="utf-8")

    legacy = pipeline.ingest_file(path)

    versioned = pipeline.ingest_file(path, logical_id=logical_document_id("corpus", "source"))

    assert not versioned.skipped
    assert versioned.document.id != legacy.document.id


def test_legacy_ingestion_provenance_remains_compatible(tmp_path):
    pipeline, _ = make_pipeline(tmp_path)
    path = tmp_path / "source.txt"
    path.write_text("scientific evidence", encoding="utf-8")

    first = pipeline.ingest_file(path)
    second = pipeline.ingest_file(path)

    assert first.document.id == first.provenance.document_id.value
    assert second.skipped
    assert second.document.id == first.document.id


def test_versioned_provenance_survives_reload(tmp_path):
    pipeline, tracker = make_pipeline(tmp_path)
    path = tmp_path / "source.txt"
    path.write_text("scientific evidence", encoding="utf-8")

    result = pipeline.ingest_file(path, logical_id=logical_document_id("corpus", "source"))

    reloaded = ProvenanceTracker(tracker.storage_path)

    assert reloaded.get_record(result.document.id) == result.provenance


def test_legacy_ingestion_after_versioned_ingestion(tmp_path):
    pipeline, _ = make_pipeline(tmp_path)
    path = tmp_path / "source.txt"
    path.write_text("evidence", encoding="utf-8")

    versioned = pipeline.ingest_file(path, logical_id=logical_document_id("corpus", "source"))

    legacy = pipeline.ingest_file(path)

    assert not legacy.skipped
    assert legacy.document.id != versioned.document.id

    repeated = pipeline.ingest_file(path)
    assert repeated.skipped
    assert repeated.document.id == legacy.document.id


def test_latest_provenance_selected_after_content_change(tmp_path):
    pipeline, tracker = make_pipeline(tmp_path)
    path = tmp_path / "source.txt"

    path.write_text("first evidence", encoding="utf-8")
    first = pipeline.ingest_file(path)

    path.write_text("second evidence", encoding="utf-8")
    second = pipeline.ingest_file(path)

    assert first.document.id != second.document.id
    assert tracker.get_record_by_source(path) == second.provenance

    repeated = pipeline.ingest_file(path)
    assert repeated.skipped
    assert repeated.document.id == second.document.id


def test_latest_provenance_preserved_after_reload(tmp_path):
    pipeline, tracker = make_pipeline(tmp_path)
    path = tmp_path / "source.txt"

    path.write_text("first evidence", encoding="utf-8")
    pipeline.ingest_file(path)

    path.write_text("second evidence", encoding="utf-8")
    latest = pipeline.ingest_file(path)

    reloaded = ProvenanceTracker(tracker.storage_path)

    assert reloaded.get_record_by_source(path) == latest.provenance
    assert reloaded.is_unchanged(path, b"second evidence")


def test_return_to_previous_content(tmp_path):
    pipeline, tracker = make_pipeline(tmp_path)
    path = tmp_path / "source.txt"

    path.write_text("first evidence", encoding="utf-8")
    first = pipeline.ingest_file(path)

    path.write_text("second evidence", encoding="utf-8")
    pipeline.ingest_file(path)

    path.write_text("first evidence", encoding="utf-8")
    restored = pipeline.ingest_file(path)

    assert not restored.skipped
    assert restored.document.id == first.document.id
    assert tracker.get_record_by_source(path) == restored.provenance
