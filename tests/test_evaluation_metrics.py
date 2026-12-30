import math

import pytest
from raglab.evaluation.benchmark import (
    compute_mrr,
    compute_ndcg,
    compute_precision_at_k,
    compute_precision_at_retrieved,
    compute_recall_at_k,
)


def test_recall_known_result():
    assert compute_recall_at_k(["a", "x", "b"], {"a", "b", "c"}, 3) == pytest.approx(2 / 3)


def test_precision_known_result():
    assert compute_precision_at_k(["a", "x", "b"], {"a", "b"}, 5) == pytest.approx(2 / 5)


def test_precision_at_retrieved():
    assert compute_precision_at_retrieved(["a", "x", "b"], {"a", "b"}) == pytest.approx(2 / 3)


def test_mrr_known_result():
    assert compute_mrr(["x", "y", "a"], {"a"}) == pytest.approx(1 / 3)


def test_ndcg_known_result():
    expected = (1 + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
    assert compute_ndcg(["a", "x", "b"], {"a", "b"}, 3) == pytest.approx(expected)


def test_ndcg_duplicate_cannot_inflate_score():
    assert compute_ndcg(["a", "a"], {"a"}, 2) <= 1.0


@pytest.mark.parametrize(
    "metric",
    [
        compute_recall_at_k,
        compute_precision_at_k,
        compute_ndcg,
    ],
)
@pytest.mark.parametrize("k", [0, -1])
def test_invalid_k(metric, k):
    with pytest.raises(ValueError):
        metric(["a"], {"a"}, k)


def test_recall_missing_ground_truth():
    with pytest.raises(ValueError):
        compute_recall_at_k(["a"], set(), 1)
