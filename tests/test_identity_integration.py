import hashlib
from pathlib import Path

from raglab.core.identity import logical_document_id
from raglab.core.types import Chunk, Document


def test_legacy_document_identity_preserved():
    path = Path("legacy/document.txt")
    content = b"original content"
    digest = hashlib.blake2b(content, digest_size=32).hexdigest()
    expected = hashlib.sha256(f"{path}:{digest}".encode()).hexdigest()[:32]

    assert Document.create(path, content).id == expected


def test_legacy_chunk_identity_preserved():
    text = "x" * 150
    expected = hashlib.sha256(f"legacy:0:{text[:100]}".encode()).hexdigest()[:32]

    assert Chunk.create("legacy", 0, text, 1).id == expected


def test_versioned_document_survives_relocation():
    logical = logical_document_id("benchmark", "document-a")
    a = Document.create(Path("root_a/doc.txt"), b"content", logical_id=logical)
    b = Document.create(Path("root_b/doc.txt"), b"content", logical_id=logical)

    assert a.id == b.id
    assert a.source_path != b.source_path
    assert a.content_hash == b.content_hash


def test_versioned_document_changes_with_content():
    logical = logical_document_id("benchmark", "document-a")
    a = Document.create("doc.txt", b"first", logical_id=logical)
    b = Document.create("doc.txt", b"second", logical_id=logical)

    assert a.id != b.id


def test_distinct_logical_documents_remain_distinct():
    a = Document.create("a.txt", b"same", logical_id=logical_document_id("corpus", "a"))
    b = Document.create("b.txt", b"same", logical_id=logical_document_id("corpus", "b"))

    assert a.id != b.id


def test_versioned_chunk_hashes_complete_text():
    prefix = "x" * 100
    a = Chunk.create("version", 0, prefix + "a", 1, versioned_identity=True)
    b = Chunk.create("version", 0, prefix + "b", 1, versioned_identity=True)

    assert a.id != b.id


def test_versioned_chunks_survive_document_relocation():
    logical = logical_document_id("benchmark", "source")
    a = Document.create("a/doc.txt", b"text", logical_id=logical)
    b = Document.create("b/doc.txt", b"text", logical_id=logical)

    chunk_a = Chunk.create(a.id, 0, "text", 1, versioned_identity=True)
    chunk_b = Chunk.create(b.id, 0, "text", 1, versioned_identity=True)

    assert chunk_a.id == chunk_b.id
    assert chunk_a.document_id == a.id


def test_versioned_chunk_preserves_provenance_fields():
    chunk = Chunk.create(
        "version",
        0,
        "evidence",
        1,
        metadata={"origin": "test"},
        page_number=1,
        source_span=(0, 8),
        versioned_identity=True,
    )

    assert chunk.text == "evidence"
    assert chunk.metadata == {"origin": "test"}
    assert chunk.page_number == 1
    assert chunk.source_span == (0, len("evidence"))
