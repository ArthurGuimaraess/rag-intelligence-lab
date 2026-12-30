from unittest.mock import Mock

import pytest
from raglab.core import EvaluationSample
from raglab.evaluation.benchmark import (
    evaluate_pipeline,
    run_benchmark_suite,
    save_results,
)
from raglab.generation import SearchMode


def make_sample(question="Test query", answerable=True):
    return EvaluationSample(
        question=question,
        answerable=answerable,
        relevant_chunk_ids=("a", "b") if answerable else (),
    )


def make_pipeline():
    pipeline = Mock()
    pipeline.retrieve.return_value = [
        Mock(chunk_id="a"),
        Mock(chunk_id="x"),
        Mock(chunk_id="b"),
    ]
    return pipeline


def test_multiple_cutoffs():
    pipeline = make_pipeline()
    results = evaluate_pipeline(
        pipeline,
        [make_sample()],
        top_k=3,
        k_values=(1, 2, 3),
    )
    metrics = results[0].metadata["per_k_metrics"]

    assert metrics[1]["recall"] == pytest.approx(0.5)
    assert metrics[2]["precision"] == pytest.approx(0.5)
    assert metrics[3]["recall"] == pytest.approx(1.0)
    assert metrics[3]["precision"] == pytest.approx(2 / 3)
    assert pipeline.retrieve.call_count == 1


def test_retrieval_failure_is_counted():
    pipeline = make_pipeline()
    pipeline.retrieve.side_effect = RuntimeError("test")
    results = evaluate_pipeline(pipeline, [make_sample()])

    assert results[0].metrics.error_rate == 1.0
    assert results[0].metrics.recall_at_k == 0.0
    assert results[0].metadata["error_type"] == "RuntimeError"


def test_unanswerable_excluded_from_retrieval():
    pipeline = make_pipeline()
    results = evaluate_pipeline(pipeline, [make_sample(answerable=False)])

    assert results == []
    pipeline.retrieve.assert_not_called()


def test_macro_average_with_failure():
    pipeline = make_pipeline()
    retrieved = pipeline.retrieve.return_value
    pipeline.retrieve.side_effect = [retrieved, RuntimeError("test")]

    suite = run_benchmark_suite(
        pipeline,
        [make_sample("Q1"), make_sample("Q2")],
        methods=[SearchMode.HYBRID],
        k_values=(3,),
    )["hybrid"]

    assert suite.total_queries == 2
    assert suite.avg_metrics.recall_at_k == pytest.approx(0.5)
    assert suite.avg_metrics.precision_at_k == pytest.approx(1 / 3)
    assert suite.avg_metrics.error_rate == pytest.approx(0.5)


def test_invalid_cutoff():
    with pytest.raises(ValueError):
        evaluate_pipeline(
            make_pipeline(),
            [make_sample()],
            top_k=3,
            k_values=(5,),
        )


def test_serialization(tmp_path):
    import json

    pipeline = make_pipeline()
    pipeline.retrieve.return_value = []
    results = evaluate_pipeline(pipeline, [make_sample()])
    output = tmp_path / "results.json"

    save_results(results, output)
    data = json.loads(output.read_text())

    assert len(data) == 1
    assert data[0]["metrics"]["recall_at_k"] == 0.0
    assert "10" in data[0]["metadata"]["per_k_metrics"]
    assert data[0]["ground_truth_chunks"] == ["a", "b"]


def test_global_per_k_aggregation():
    pipeline = make_pipeline()
    retrieved = pipeline.retrieve.return_value
    pipeline.retrieve.side_effect = [retrieved, RuntimeError("test")]

    suite = run_benchmark_suite(
        pipeline,
        [make_sample("Q1"), make_sample("Q2")],
        methods=[SearchMode.HYBRID],
        k_values=(1, 2, 3),
    )["hybrid"]

    assert set(suite.per_k_metrics) == {1, 2, 3}

    expected = {
        1: (0.25, 0.5),
        2: (0.25, 0.25),
        3: (0.5, 1 / 3),
    }

    for k, (recall, precision) in expected.items():
        metrics = suite.per_k_metrics[k]
        assert metrics["recall"] == pytest.approx(recall)
        assert metrics["precision"] == pytest.approx(precision)
        assert 0 <= metrics["ndcg"] <= 1

    assert suite.avg_metrics.error_rate == pytest.approx(0.5)
    assert pipeline.retrieve.call_count == 2


def test_suite_rejects_empty_samples():
    with pytest.raises(ValueError):
        run_benchmark_suite(make_pipeline(), [])


def test_suite_rejects_only_unanswerable():
    with pytest.raises(ValueError):
        run_benchmark_suite(
            make_pipeline(),
            [make_sample(answerable=False)],
        )


def test_suite_rejects_empty_cutoffs():
    with pytest.raises(ValueError):
        run_benchmark_suite(
            make_pipeline(),
            [make_sample()],
            k_values=(),
        )
