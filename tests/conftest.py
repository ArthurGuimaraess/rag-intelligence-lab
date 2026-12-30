from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "unit: Unit tests")
    config.addinivalue_line("markers", "integration: Integration tests")
    config.addinivalue_line("markers", "regression: Regression tests")
    config.addinivalue_line("markers", "adversarial: Adversarial tests")
    config.addinivalue_line("markers", "slow: Slow tests")


@pytest.fixture(scope="session", autouse=True)
def set_deterministic_seeds() -> None:
    seed = 42
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


@pytest.fixture(scope="session")
def test_data_dir() -> Path:
    return Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def mini_corpus_dir(test_data_dir: Path) -> Path:
    corpus_dir = test_data_dir / "mini_corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    return corpus_dir


@pytest.fixture(scope="session")
def fixed_embeddings_path(test_data_dir: Path) -> Path:
    return test_data_dir / "fixed_embeddings.npy"


@pytest.fixture(scope="session")
def fixed_bm25_scores_path(test_data_dir: Path) -> Path:
    return test_data_dir / "fixed_bm25_scores.pkl"


@pytest.fixture
def sample_documents() -> list[dict[str, str]]:
    return [
        {
            "id": "doc1",
            "text": "The quick brown fox jumps over the lazy dog. This is a test document for retrieval.",
            "title": "Test Document 1",
        },
        {
            "id": "doc2",
            "text": "Machine learning is a subset of artificial intelligence that focuses on algorithms.",
            "title": "Test Document 2",
        },
        {
            "id": "doc3",
            "text": "Python is a high-level programming language known for its readability.",
            "title": "Test Document 3",
        },
    ]


@pytest.fixture
def sample_chunks() -> list[dict[str, str]]:
    return [
        {
            "id": "chunk1",
            "document_id": "doc1",
            "text": "The quick brown fox jumps over the lazy dog.",
        },
        {"id": "chunk2", "document_id": "doc1", "text": "This is a test document for retrieval."},
        {
            "id": "chunk3",
            "document_id": "doc2",
            "text": "Machine learning is a subset of artificial intelligence.",
        },
        {
            "id": "chunk4",
            "document_id": "doc2",
            "text": "It focuses on algorithms that learn from data.",
        },
        {
            "id": "chunk5",
            "document_id": "doc3",
            "text": "Python is a high-level programming language.",
        },
        {
            "id": "chunk6",
            "document_id": "doc3",
            "text": "It is known for its readability and simplicity.",
        },
    ]


@pytest.fixture
def mock_embeddings() -> np.ndarray:
    np.random.seed(42)
    return np.random.randn(6, 384).astype(np.float32)


@pytest.fixture
def evaluation_questions() -> list[dict]:
    return [
        {
            "question": "What animal jumps over the lazy dog?",
            "answerable": True,
            "relevant_chunk_ids": ["chunk1"],
            "adversarial_type": None,
        },
        {
            "question": "What is machine learning?",
            "answerable": True,
            "relevant_chunk_ids": ["chunk3", "chunk4"],
            "adversarial_type": None,
        },
        {
            "question": "What is the meaning of life?",
            "answerable": False,
            "relevant_chunk_ids": [],
            "adversarial_type": "unanswerable",
        },
    ]
