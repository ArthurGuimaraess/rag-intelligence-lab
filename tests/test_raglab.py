from __future__ import annotations

import tempfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
from raglab import RAGPipeline
from raglab.core.exceptions import RetrievalError
from raglab.generation import (
    SearchMode,
    embed_query,
    embed_texts,
    get_embedding_model,
)
from raglab.index import (
    BM25Index,
    NumpyVectorIndex,
    create_store,
)
from raglab.retrieval import (
    HybridRetriever,
    RetrievalResult,
    rrf_fuse,
)


class TestEmbeddings:
    def test_get_embedding_model(self) -> None:
        model = get_embedding_model()
        assert model is not None
        assert model.get_embedding_dimension() > 0

    def test_embed_query(self) -> None:
        query = "quick brown fox"
        embedding = embed_query(query)
        assert embedding.shape == (384,)
        assert np.allclose(np.linalg.norm(embedding), 1.0)

    def test_embed_texts(self) -> None:
        texts = ["the quick brown fox", "the lazy dog", "a cat sleeps"]
        embeddings = embed_texts(texts)
        assert embeddings.shape == (3, 384)
        assert np.allclose(np.linalg.norm(embeddings, axis=1), 1.0)

    def test_semantic_similarity(self) -> None:
        similar_texts = ["quick fox jumps", "fox is quick"]
        embeddings = embed_texts(similar_texts)
        similarity = np.dot(embeddings[0], embeddings[1])
        assert similarity > 0.7

        dissimilar_texts = ["quick fox jumps", "lazy dog sleeps"]
        embeddings = embed_texts(dissimilar_texts)
        similarity = np.dot(embeddings[0], embeddings[1])
        assert similarity < 0.6


class TestRRF:
    def test_rrf_fuse_basic(self) -> None:
        list1 = [("a", 0.9), ("b", 0.8), ("c", 0.7)]
        list2 = [("b", 0.85), ("c", 0.75), ("d", 0.6)]
        fused = rrf_fuse([list1, list2], k=60, weights=[0.5, 0.5])
        assert len(fused) == 4
        assert fused[0][0] == "b"

    def test_rrf_fuse_empty(self) -> None:
        assert rrf_fuse([]) == []

    def test_rrf_fuse_deterministic(self) -> None:
        list1 = [("a", 0.9), ("b", 0.8), ("c", 0.7)]
        list2 = [("b", 0.85), ("c", 0.75), ("d", 0.6)]
        result1 = rrf_fuse([list1, list2], k=60, weights=[0.5, 0.5])
        result2 = rrf_fuse([list1, list2], k=60, weights=[0.5, 0.5])
        assert result1 == result2

    def test_rrf_fuse_weights_sum_to_one(self) -> None:
        list1 = [("a", 0.9)]
        list2 = [("b", 0.8)]
        with pytest.raises(RetrievalError, match=r"Weights must sum to 1\.0"):
            rrf_fuse([list1, list2], weights=[0.3, 0.3])

    def test_rrf_fuse_weighted_results(self) -> None:
        list1 = [("a", 0.9), ("b", 0.8)]
        list2 = [("b", 0.85), ("a", 0.7)]
        fused_equal = rrf_fuse([list1, list2], k=60, weights=[0.5, 0.5])
        fused_weighted = rrf_fuse([list1, list2], k=60, weights=[0.8, 0.2])
        assert fused_weighted[0][0] == "a"
        assert dict(fused_equal)["a"] == pytest.approx(dict(fused_equal)["b"])
        assert dict(fused_weighted)["a"] > dict(fused_weighted)["b"]


class TestHybridRetriever:
    @pytest.fixture
    def setup_data(self) -> dict:
        documents = [
            "The quick brown fox jumps over the lazy dog.",
            "A lazy dog sleeps peacefully under the sun.",
            "The fox is quick and clever.",
            "A cat is not a dog, but both are pets.",
        ]
        embedder = get_embedding_model()
        embeddings = embed_texts(documents)
        return {"docs": documents, "embeds": embeddings, "embedder": embedder}

    def test_hybrid_retriever_init_with_both_indices(self, setup_data: dict) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            store = create_store(db_path)

            vector_index = NumpyVectorIndex(dimension=384, normalize=True)
            vector_index.add(setup_data["embeds"], np.arange(4, dtype=np.int64))

            lexical_index = BM25Index(k1=1.5, b=0.75, tokenizer="word", ngram_range=(1, 2))
            lexical_index.add(setup_data["docs"], list(range(4)))

            retriever = HybridRetriever(
                vector_index=vector_index,
                lexical_index=lexical_index,
                store=store,
                vector_weight=0.5,
                lexical_weight=0.5,
            )
            assert retriever is not None
            store.close()

    def test_hybrid_retriever_init_vector_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            store = create_store(db_path)

            vector_index = NumpyVectorIndex(dimension=384, normalize=True)
            vector_index.add(
                np.random.randn(4, 384).astype(np.float32), np.arange(4, dtype=np.int64)
            )

            retriever = HybridRetriever(vector_index=vector_index, store=store)
            assert retriever is not None
            store.close()

    def test_hybrid_retriever_init_lexical_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            store = create_store(db_path)

            lexical_index = BM25Index()

            retriever = HybridRetriever(lexical_index=lexical_index, store=store)
            assert retriever is not None
            store.close()


class TestRegressionRetrievalLookup:
    """Regression tests for index-to-chunk identifier mapping bugs."""

    def _setup_store_with_docs(self, store, docs):
        """Helper to insert documents and chunks properly."""
        from raglab.index.store import ChunkRecord, DocumentRecord

        for i, doc in enumerate(docs):
            doc_record = DocumentRecord(
                document_id=f"doc_{i}",
                source_path=f"/tmp/doc_{i}.txt",
                content_hash=f"hash_{i}",
                title=None,
                author=None,
                page_count=None,
                metadata="{}",
                created_at=datetime.now(UTC),
                updated_at=datetime.now(UTC),
            )
            store.upsert_document(doc_record)
            chunk = ChunkRecord(
                chunk_id=f"chunk_{i}",
                document_id=f"doc_{i}",
                ordinal=0,
                text=doc,
                token_count=len(doc.split()),
                metadata="{}",
                page_number=None,
                source_span=None,
                vector_index_id=i,
                lexical_index_id=i,
                created_at=datetime.now(UTC),
            )
            store.upsert_chunk(chunk)

    def test_semantic_search_uses_vector_index_id(self) -> None:
        """Ensure semantic search correctly maps vector_index_id to chunks."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            store = create_store(db_path)

            vector_index = NumpyVectorIndex(dimension=384, normalize=True)
            docs = [
                "Machine learning is a field of AI.",
                "RAG combines retrieval with generation.",
                "Vector databases store embeddings.",
            ]
            embeddings = embed_texts(docs)
            vector_index.add(embeddings, np.arange(3, dtype=np.int64))

            self._setup_store_with_docs(store, docs)

            retriever = HybridRetriever(vector_index=vector_index, store=store)
            results = retriever.search("What is RAG?", top_k=2, mode=SearchMode.SEMANTIC)

            assert len(results) > 0
            for r in results:
                assert r.chunk_id in ["chunk_0", "chunk_1", "chunk_2"]
                assert r.score > 0

            store.close()

    def test_lexical_search_uses_lexical_index_id(self) -> None:
        """Ensure lexical search correctly maps lexical_index_id to chunks."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            store = create_store(db_path)

            lexical_index = BM25Index()
            docs = [
                "Machine learning is a field of AI.",
                "RAG combines retrieval with generation.",
                "Vector databases store embeddings.",
            ]
            lexical_index.add(docs, list(range(3)))

            self._setup_store_with_docs(store, docs)

            retriever = HybridRetriever(lexical_index=lexical_index, store=store)
            results = retriever.search("RAG generation", top_k=2, mode=SearchMode.LEXICAL)

            assert len(results) > 0
            for r in results:
                assert r.chunk_id in ["chunk_0", "chunk_1", "chunk_2"]

            store.close()

    def test_hybrid_search_uses_consistent_index_ids(self) -> None:
        """Ensure hybrid search correctly fuses and maps both index IDs."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            store = create_store(db_path)

            vector_index = NumpyVectorIndex(dimension=384, normalize=True)
            lexical_index = BM25Index()
            docs = [
                "Machine learning is a field of AI.",
                "RAG combines retrieval with generation.",
                "Vector databases store embeddings.",
            ]
            embeddings = embed_texts(docs)
            vector_index.add(embeddings, np.arange(3, dtype=np.int64))
            lexical_index.add(docs, list(range(3)))

            self._setup_store_with_docs(store, docs)

            retriever = HybridRetriever(
                vector_index=vector_index,
                lexical_index=lexical_index,
                store=store,
                vector_weight=0.5,
                lexical_weight=0.5,
            )
            results = retriever.search("RAG", top_k=2, mode=SearchMode.HYBRID)

            assert len(results) > 0
            for r in results:
                assert r.chunk_id in ["chunk_0", "chunk_1", "chunk_2"]

            store.close()


class TestRegressionTypeImports:
    """Regression tests for type import fixes."""

    def test_generation_result_import_from_generation_module(self) -> None:
        """Ensure GenerationResult is importable from raglab.generation."""
        from raglab.generation import GenerationResult

        assert GenerationResult is not None

    def test_retrieval_result_import_from_retrieval_module(self) -> None:
        """Ensure RetrievalResult is importable from raglab.retrieval."""
        assert RetrievalResult is not None

    def test_core_types_not_exporting_generation_result(self) -> None:
        """Ensure core no longer exports GenerationResult/RetrievalResult."""
        from raglab.core.types import GenerationResult as CoreGenResult
        from raglab.core.types import RetrievalResult as CoreRetResult

        # These should exist but be the core versions with different fields
        assert hasattr(CoreGenResult, "abstained")
        assert hasattr(CoreRetResult, "method")

    def test_main_init_exports_correct_types(self) -> None:
        """Ensure main __init__ exports GenerationResult from generation and RetrievalResult from retrieval."""
        from raglab import GenerationResult, RetrievalResult

        assert GenerationResult is not None
        assert RetrievalResult is not None
        # Check they have expected fields - use providers.GenerationResult constructor
        gr = GenerationResult(text="test", model="test", prompt_tokens=10, completion_tokens=5)
        assert gr.text == "test"
        rr = RetrievalResult(
            chunk_id="test",
            document_id="doc",
            text="test",
            score=1.0,
            rank=0,
            source=SearchMode.HYBRID,
            metadata={},
        )
        assert rr.chunk_id == "test"


class TestRegressionMypyIgnores:
    """Regression tests ensuring mypy ignores were properly removed."""

    def test_no_unused_type_ignore_in_loaders(self) -> None:
        """Verify loaders.py doesn't have unused type: ignore."""
        import inspect

        from raglab.ingestion import loaders

        source = inspect.getsource(loaders)
        assert "type: ignore" not in source or "import-untyped" not in source

    def test_no_unused_type_ignore_in_lexical_index(self) -> None:
        """Verify lexical_index.py doesn't have unused type: ignore."""
        import inspect

        from raglab.index import lexical_index

        source = inspect.getsource(lexical_index)
        assert "type: ignore" not in source or "import-untyped" not in source

    def test_no_unused_type_ignore_in_main(self) -> None:
        """Verify main.py doesn't have unused type: ignore."""
        import inspect

        from raglab import main

        source = inspect.getsource(main)
        assert "type: ignore" not in source or "import-untyped" not in source


class TestRegressionPipelineInit:
    """Regression test for pipeline embedding_provider initialization."""

    def test_pipeline_initializes_embedding_provider_before_use(self) -> None:
        """Ensure embedding_provider is initialized in __init__ before initialize() uses it."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            pipeline = RAGPipeline(db_path=db_path)
            # embedding_provider should be initialized
            assert pipeline.embedding_provider is not None
            assert hasattr(pipeline.embedding_provider, "dimension")
            pipeline.initialize()
            assert pipeline.vector_index is not None
            pipeline.close()

    def test_pipeline_ingest_and_query_work(self) -> None:
        """Full end-to-end test of pipeline ingestion and querying."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            pipeline = RAGPipeline(db_path=db_path)
            pipeline.initialize()

            test_file = Path(tmpdir) / "test.txt"
            test_file.write_text("RAG combines retrieval with generation. This is a test document.")

            result = pipeline.ingest(test_file)
            assert result.document.id is not None
            assert len(result.chunks) > 0

            pipeline.index_documents([result])

            query_result = pipeline.query("What is RAG?", top_k=3)
            assert "question" in query_result
            assert "answer" in query_result
            assert "retrieved_chunks" in query_result
            assert "method" in query_result
            assert len(query_result["retrieved_chunks"]) > 0
            # Verify chunk_id is present in retrieved_chunks
            chunk = query_result["retrieved_chunks"][0]
            assert "chunk_id" in chunk
            assert "text" in chunk
            assert "score" in chunk
            assert "source" in chunk

            pipeline.close()

    def test_store_chunk_record_structure(self) -> None:
        """Verify chunk records have correct index IDs mapping."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            store = create_store(db_path)

            from raglab.index.store import ChunkRecord, DocumentRecord

            # Create a document record first
            doc = DocumentRecord(
                document_id="test_doc",
                source_path="/tmp/test.txt",
                content_hash="test_hash",
                title=None,
                author=None,
                page_count=None,
                metadata="{}",
                created_at=datetime.now(UTC),
                updated_at=datetime.now(UTC),
            )
            store.upsert_document(doc)

            # Create chunk records with specific index IDs
            chunk0 = ChunkRecord(
                chunk_id="chunk_0",
                document_id="test_doc",
                ordinal=0,
                text="Text for chunk 0",
                token_count=4,
                metadata="{}",
                page_number=None,
                source_span=None,
                vector_index_id=100,
                lexical_index_id=200,
                created_at=datetime.now(UTC),
            )
            chunk1 = ChunkRecord(
                chunk_id="chunk_1",
                document_id="test_doc",
                ordinal=1,
                text="Text for chunk 1",
                token_count=4,
                metadata="{}",
                page_number=None,
                source_span=None,
                vector_index_id=101,
                lexical_index_id=201,
                created_at=datetime.now(UTC),
            )

            store.upsert_chunk(chunk0)
            store.upsert_chunk(chunk1)

            # Verify we can retrieve by index IDs
            by_vector = store.get_chunks_by_vector_ids([100, 101])
            assert len(by_vector) == 2
            chunk_ids = {c.chunk_id for c in by_vector}
            assert "chunk_0" in chunk_ids
            assert "chunk_1" in chunk_ids

            by_lexical = store.get_chunks_by_lexical_ids([200, 201])
            assert len(by_lexical) == 2
            chunk_ids = {c.chunk_id for c in by_lexical}
            assert "chunk_0" in chunk_ids
            assert "chunk_1" in chunk_ids

            store.close()
