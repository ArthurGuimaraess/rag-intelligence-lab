import pytest
from raglab.core.identity import (
    chunk_identity,
    document_version_id,
    logical_document_id,
)


def test_logical_identity_is_deterministic():
    assert logical_document_id("corpus", "rag") == logical_document_id("corpus", "rag")


def test_distinct_sources_remain_distinct():
    assert logical_document_id("corpus", "a") != logical_document_id("corpus", "b")


def test_namespaces_are_isolated():
    assert logical_document_id("a", "source") != logical_document_id("b", "source")


def test_structured_encoding_prevents_delimiter_ambiguity():
    assert logical_document_id("a:b", "c") != logical_document_id("a", "b:c")


def test_unicode_normalization():
    assert logical_document_id("corpus", "\u00e9") == logical_document_id("corpus", "e\u0301")


def test_document_version_is_deterministic():
    logical = logical_document_id("corpus", "source")
    assert document_version_id(logical, b"abc") == document_version_id(logical, b"abc")


def test_content_change_creates_new_version():
    logical = logical_document_id("corpus", "source")
    assert document_version_id(logical, b"abc") != document_version_id(logical, b"abd")


def test_identical_content_in_distinct_sources():
    a = logical_document_id("corpus", "a")
    b = logical_document_id("corpus", "b")
    assert document_version_id(a, b"same") != document_version_id(b, b"same")


def test_full_chunk_text_affects_identity():
    prefix = "x" * 100
    assert chunk_identity("version", 0, prefix + "a") != chunk_identity("version", 0, prefix + "b")


def test_chunk_ordinal_affects_identity():
    assert chunk_identity("version", 0, "text") != chunk_identity("version", 1, "text")


def test_chunk_version_affects_identity():
    assert chunk_identity("v1", 0, "text") != chunk_identity("v2", 0, "text")


def test_chunk_preserves_exact_text_identity():
    assert chunk_identity("v", 0, "a b") != chunk_identity("v", 0, "a  b")


def test_chunk_identity_is_deterministic():
    assert chunk_identity("v", 0, "text") == chunk_identity("v", 0, "text")


def test_hash_format_and_domain_separation():
    expected_domains = 3
    expected_hash_length = 64
    logical = logical_document_id("corpus", "source")
    version = document_version_id(logical, b"content")
    chunk = chunk_identity(version, 0, "content")

    assert len({logical, version, chunk}) == expected_domains

    for value in (logical, version, chunk):
        assert len(value) == expected_hash_length
        assert all(c in "0123456789abcdef" for c in value)


@pytest.mark.parametrize(
    ("namespace", "source"),
    [("", "source"), ("corpus", ""), (" ", "source")],
)
def test_invalid_logical_identity(namespace, source):
    with pytest.raises(ValueError):
        logical_document_id(namespace, source)


@pytest.mark.parametrize("ordinal", [-1, True, 1.5])
def test_invalid_chunk_ordinal(ordinal):
    with pytest.raises(ValueError):
        chunk_identity("version", ordinal, "text")


def test_empty_chunk_rejected():
    with pytest.raises(ValueError):
        chunk_identity("version", 0, " ")


def test_empty_logical_id_rejected():
    with pytest.raises(ValueError):
        document_version_id("", b"content")


def test_empty_version_id_rejected():
    with pytest.raises(ValueError):
        chunk_identity("", 0, "text")
