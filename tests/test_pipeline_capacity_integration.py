from unittest.mock import Mock, patch

import numpy as np
import pytest
from raglab.core.embedding_capacity import (
    EmbeddingCapacity,
    EmbeddingCapacityExceededError,
)
from raglab.generation import embeddings
from raglab.pipeline import InvalidEmbeddingBatchError, RAGPipeline


def test_embedding_rejection_precedes_encode():
    model = Mock()
    model.default_prompt_name = None
    model.max_seq_length = 256
    model.tokenizer.encode.side_effect = lambda text, **kwargs: list(range(len(text.split())))
    with (
        patch.object(embeddings, "get_embedding_model", return_value=model),
        patch.object(
            embeddings,
            "discover_capacity",
            return_value=EmbeddingCapacity("audit-model", 256, 2),
        ),
        pytest.raises(EmbeddingCapacityExceededError),
    ):
        embeddings.embed_texts(["word " * 255], "audit-model")
    model.encode.assert_not_called()


@pytest.mark.parametrize("limit", [None, 0, -1, True])
def test_invalid_runtime_limit_rejected(limit):
    model = Mock()
    model.default_prompt_name = None
    model.max_seq_length = limit
    with (
        patch.object(embeddings, "get_embedding_model", return_value=model),
        patch.object(
            embeddings,
            "discover_capacity",
            return_value=EmbeddingCapacity("audit-model", 256, 2),
        ),
        pytest.raises(embeddings.InvalidRuntimeCapacityError),
    ):
        embeddings.embed_texts(["evidence"], "audit-model")
    model.encode.assert_not_called()


def test_single_file_pipeline_forwards_force(tmp_path):
    pipeline = RAGPipeline.__new__(RAGPipeline)
    result = Mock(skipped=False)
    with (
        patch.object(pipeline, "ingest", return_value=result) as ingest,
        patch.object(pipeline, "index_documents") as index,
        patch.object(pipeline, "query", return_value={}),
    ):
        output = pipeline.full_pipeline(tmp_path / "source.txt", "question", force_reindex=True)
    ingest.assert_called_once_with(tmp_path / "source.txt", force=True)
    index.assert_called_once_with([result])
    assert output["documents_ingested"] == 1


def _make_pipeline(tmp_path):
    pipeline = RAGPipeline(db_path=tmp_path / "test.db")
    pipeline.initialize()
    path = tmp_path / "source.txt"
    path.write_text("The stored evidence is a unique sentence.", encoding="utf-8")
    result = pipeline.ingest(path, force=True)
    return pipeline, result


def test_embedding_failure_leaves_store_and_indexes_unchanged(tmp_path):
    pipeline, result = _make_pipeline(tmp_path)
    with (
        patch.object(pipeline.embedding_provider, "embed", side_effect=ValueError("test failure")),
        pytest.raises(ValueError, match="test failure"),
    ):
        pipeline.index_documents([result])
    assert pipeline.store.get_stats() == {"documents": 0, "chunks": 0, "provenance": 0}
    assert pipeline.vector_index.size == pipeline.lexical_index.size == pipeline._next_index_id == 0
    pipeline.close()


@pytest.mark.parametrize("array", [np.ones((1, 3)), np.array([[float("nan"), 1]])])
def test_invalid_embedding_batch_does_not_write(tmp_path, array):
    pipeline, result = _make_pipeline(tmp_path)
    with (
        patch.object(pipeline.embedding_provider, "embed", return_value=array),
        pytest.raises(InvalidEmbeddingBatchError),
    ):
        pipeline.index_documents([result])
    assert pipeline.store.get_stats() == {"documents": 0, "chunks": 0, "provenance": 0}
    assert pipeline.vector_index.size == pipeline.lexical_index.size == 0
    pipeline.close()


def test_whitespace_does_not_reach_embedding_model(tmp_path):
    pipeline, _ = _make_pipeline(tmp_path)
    result = Mock(skipped=False)
    result.chunks = [Mock(text="   ", metadata={"indexable": False})]
    with patch.object(pipeline.embedding_provider, "embed") as embed:
        pipeline.index_documents([result])
        embed.assert_not_called()
    assert pipeline.vector_index.size == pipeline.lexical_index.size == 0
    pipeline.close()
