from unittest.mock import patch

import pytest
from raglab.pipeline import RAGPipeline, SearchMode


def ingest(pipeline, path, text):
    path.write_text(text, encoding="utf-8")
    result = pipeline.ingest(path, force=True)
    pipeline.index_documents([result])
    return result


def rankings(pipeline):
    return {
        mode: [r.chunk_id for r in pipeline.retrieve("orchid experiment", 5, mode)]
        for mode in SearchMode
    }


def test_restart_restores_all_modes_and_does_not_duplicate(tmp_path):
    database = tmp_path / "corpus.db"
    pipeline = RAGPipeline(db_path=database)
    source = tmp_path / "a.txt"
    result = ingest(pipeline, source, "The orchid experiment measures sunlight.")
    ingest(pipeline, tmp_path / "b.txt", "The ocean experiment measures salinity.")
    expected = rankings(pipeline)
    old_revision = pipeline.store.index_revision()
    pipeline.index_documents([result])
    assert pipeline.store.index_revision() == old_revision
    pipeline.close()

    reopened = RAGPipeline(db_path=database)
    assert rankings(reopened) == expected
    assert reopened.stats["store_stats"] == {"documents": 2, "chunks": 2, "provenance": 2}
    reopened.close()


def test_failed_replacement_rolls_back_and_retry_after_ingestion(tmp_path):
    database = tmp_path / "corpus.db"
    source = tmp_path / "a.txt"
    pipeline = RAGPipeline(db_path=database)
    original = ingest(pipeline, source, "The orchid experiment measures sunlight.")
    before = rankings(pipeline)
    original_revision = pipeline.store.index_revision()
    source.write_text("The orchid experiment measures humidity.", encoding="utf-8")
    candidate = pipeline.ingest(source, force=True)
    with (
        patch.object(pipeline.embedding_provider, "embed", side_effect=RuntimeError("failed")),
        pytest.raises(RuntimeError, match="failed"),
    ):
        pipeline.index_documents([candidate])
    assert pipeline.store.index_revision() == original_revision
    assert rankings(pipeline) == before
    assert pipeline.store.get_document(original.document.id) is not None
    retry = pipeline.ingest(source)
    assert not retry.skipped
    pipeline.index_documents([retry])
    assert pipeline.store.get_document(original.document.id) is None
    assert pipeline.store.get_chunk(retry.chunks[0].id) is not None
    pipeline.close()


def test_two_live_instances_refresh_revision(tmp_path):
    database = tmp_path / "corpus.db"
    first = RAGPipeline(db_path=database)
    second = RAGPipeline(db_path=database)
    source = tmp_path / "a.txt"
    old = ingest(first, source, "The orchid experiment measures sunlight.")
    assert rankings(second) == rankings(first)
    new = ingest(first, source, "The orchid experiment measures humidity.")
    assert old.chunks[0].id != new.chunks[0].id
    assert rankings(second) == rankings(first)
    assert all(new.chunks[0].id in rank for rank in rankings(second).values())
    first.close()
    second.close()


def test_lexical_build_failure_does_not_commit(tmp_path):
    pipeline = RAGPipeline(db_path=tmp_path / "corpus.db")
    ingest(pipeline, tmp_path / "a.txt", "The orchid experiment measures sunlight.")
    before = rankings(pipeline)
    source = tmp_path / "b.txt"
    source.write_text("The orchid experiment measures soil.", encoding="utf-8")
    candidate = pipeline.ingest(source, force=True)
    with (
        patch("raglab.pipeline.BM25Index.add", side_effect=RuntimeError("index failure")),
        pytest.raises(RuntimeError, match="index failure"),
    ):
        pipeline.index_documents([candidate])
    assert rankings(pipeline) == before
    assert pipeline.store.get_document(candidate.document.id) is None
    pipeline.close()


def test_failed_provenance_write_rolls_back_entire_batch(tmp_path):
    pipeline = RAGPipeline(db_path=tmp_path / "corpus.db")
    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"
    first.write_text("An orchid grows in the garden.", encoding="utf-8")
    second.write_text("A fern grows in the forest.", encoding="utf-8")
    batch = [pipeline.ingest(path, force=True) for path in (first, second)]
    pipeline.initialize()
    with (
        patch.object(pipeline.store, "upsert_provenance", side_effect=RuntimeError("write failed")),
        pytest.raises(RuntimeError, match="write failed"),
    ):
        pipeline.index_documents(batch)
    assert pipeline.store.get_stats() == {"documents": 0, "chunks": 0, "provenance": 0}
    assert pipeline.vector_index.size == pipeline.lexical_index.size == 0
    pipeline.close()
