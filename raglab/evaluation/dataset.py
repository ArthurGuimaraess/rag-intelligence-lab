from __future__ import annotations

import json
from pathlib import Path

from raglab.core import AdversarialType, EvaluationSample

FIXED_EMBEDDINGS_VERSION = "1.0"
FIXED_BM25_VERSION = "1.0"


def load_evaluation_dataset(path: Path) -> list[EvaluationSample]:
    if not path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {path}")

    with path.open("r") as f:
        data = json.load(f)

    samples = []
    for item in data:
        sample = EvaluationSample(
            question=item["question"],
            answerable=item.get("answerable", True),
            relevant_chunk_ids=tuple(item.get("relevant_chunk_ids", [])),
            adversarial_type=AdversarialType(item["adversarial_type"])
            if item.get("adversarial_type")
            else None,
            graded_relevance=item.get("graded_relevance"),
            expected_answer=item.get("expected_answer"),
        )
        samples.append(sample)

    return samples


def save_evaluation_dataset(samples: list[EvaluationSample], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    serializable = []
    for s in samples:
        serializable.append(
            {
                "question": s.question,
                "answerable": s.answerable,
                "relevant_chunk_ids": list(s.relevant_chunk_ids),
                "adversarial_type": s.adversarial_type.value if s.adversarial_type else None,
                "graded_relevance": s.graded_relevance,
                "expected_answer": s.expected_answer,
            }
        )

    with path.open("w") as f:
        json.dump(serializable, f, indent=2)


def get_sample_questions() -> list[dict[str, str]]:
    return [
        {"question": "What is machine learning?", "category": "retrieval"},
        {"question": "How does RAG work?", "category": "retrieval"},
        {"question": "What are vector databases?", "category": "retrieval"},
        {"question": "Explain neural networks briefly", "category": "retrieval"},
        {"question": "What is attention mechanism?", "category": "retrieval"},
    ]


def get_sample_queries() -> list[str]:
    return [
        "machine learning",
        "RAG systems",
        "vector databases",
        "neural networks",
        "transformers",
        "attention mechanism",
    ]
