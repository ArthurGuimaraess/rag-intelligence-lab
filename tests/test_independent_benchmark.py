import json
import math

import pytest
from scripts.benchmark_independent import DATASET, metrics, validate_dataset


def test_independent_dataset_schema_and_references():
    dataset = json.loads(DATASET.read_bytes())
    validate_dataset(dataset["documents"], dataset["queries"])
    assert all(query["relevant"] or query["split"] == "adversarial" for query in dataset["queries"])
    assert any(len(query["relevant"]) > 1 for query in dataset["queries"])
    assert any(not query["relevant"] for query in dataset["queries"])


def test_retrieval_metrics_exact_reference():
    actual = metrics(["wrong", "right"], {"right"}, 2)
    assert actual == pytest.approx(
        {
            "precision": 0.5,
            "recall": 1.0,
            "mrr": 0.5,
            "ndcg": 1 / math.log2(3),
        }
    )


def test_retrieval_metrics_partial_multireference():
    actual = metrics(["a", "wrong"], {"a", "b"}, 2)
    assert actual == pytest.approx(
        {
            "precision": 0.5,
            "recall": 0.5,
            "mrr": 1.0,
            "ndcg": 1 / (1 + 1 / math.log2(3)),
        }
    )


def test_missing_reference_metrics_are_zero():
    assert metrics(["wrong"], {"right"}, 1) == {
        "precision": 0.0,
        "recall": 0.0,
        "mrr": 0.0,
        "ndcg": 0.0,
    }
