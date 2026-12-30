import pytest
from raglab.core import EvaluationSample
from raglab.evaluation.benchmark import InvalidReferenceCoverageError, require_valid_references


def test_valid_labels_pass_reference_gate():
    samples = [
        EvaluationSample("Question", True, ("chunk1",)),
        EvaluationSample("Unknown", False, ()),
    ]
    require_valid_references(samples, {"chunk1"})


@pytest.mark.parametrize(
    "sample",
    [
        EvaluationSample("Question", True, ("missing",)),
        EvaluationSample("Question", True, ()),
        EvaluationSample("Unknown", False, ("chunk1",)),
    ],
)
def test_invalid_reference_labels_fail_closed(sample):
    with pytest.raises(InvalidReferenceCoverageError):
        require_valid_references([sample], {"chunk1"})
