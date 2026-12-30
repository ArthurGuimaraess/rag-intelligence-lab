from http import HTTPStatus
from pathlib import Path
from unittest.mock import patch

import pytest
from raglab.core.ingest_boundary import IngestPathError, allowed_ingest_path


def test_local_inbox_boundary(tmp_path):
    root = tmp_path / "inbox"
    root.mkdir()
    allowed = root / "document.txt"
    allowed.write_text("allowed", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    assert allowed_ingest_path("document.txt", root) == allowed.resolve()
    with pytest.raises(IngestPathError) as error:
        allowed_ingest_path(str(outside), root)
    assert error.value.status == HTTPStatus.FORBIDDEN
    with pytest.raises(IngestPathError):
        allowed_ingest_path("../outside.txt", root)


def test_inbox_rejects_oversized_and_unsupported_files(tmp_path):
    source = tmp_path / "a.txt"
    source.write_bytes(b"abc")
    with (
        patch("raglab.core.ingest_boundary.MAX_INGEST_BYTES", 2),
        pytest.raises(IngestPathError) as error,
    ):
        allowed_ingest_path("a.txt", tmp_path)
    assert error.value.status == HTTPStatus.REQUEST_ENTITY_TOO_LARGE
    unsupported = tmp_path / "a.exe"
    unsupported.write_bytes(b"data")
    with pytest.raises(IngestPathError) as error:
        allowed_ingest_path("a.exe", tmp_path)
    assert error.value.status == HTTPStatus.BAD_REQUEST


def test_web_template_has_no_remote_assets_or_html_sinks():
    template = Path(__file__).resolve().parent.parent / "raglab/interface/templates/index.html"
    text = template.read_text(encoding="utf-8")
    assert "https://" not in text
    assert "innerHTML" not in text
    assert "aria-live" in text
    assert 'label for="question"' in text
    assert "textContent" in text
