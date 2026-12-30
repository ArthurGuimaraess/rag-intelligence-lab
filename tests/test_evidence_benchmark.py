import json

from scripts.benchmark_evidence import DATASET, validate_labels


def test_v2_source_labels_and_answer_spans_are_independent():
    dataset = json.loads(DATASET.read_bytes())
    validate_labels(dataset)
    assert len(dataset["documents"]) == len({item["key"] for item in dataset["documents"]})
    assert any(not item["relevant"] for item in dataset["queries"])
    assert any(len(item["relevant"]) > 1 for item in dataset["queries"])
