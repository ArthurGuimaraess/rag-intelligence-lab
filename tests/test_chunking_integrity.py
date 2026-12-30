import re
from itertools import pairwise
from unittest.mock import patch

import pytest
from raglab.ingestion.chunking import (
    ChunkerConfig,
    FixedSizeChunker,
    RecursiveChunker,
)


class WordTokenizer:
    def count_tokens(self, text):
        return len(re.findall(r"\S+", text))


class CharacterTokenizer:
    def count_tokens(self, text):
        return len(text)


def make_chunker(strategy, size=10, overlap=2, minimum=4, tokenizer=None):
    config = ChunkerConfig(
        strategy=strategy,
        chunk_size=size,
        chunk_overlap=overlap,
        min_chunk_size=minimum,
    )

    cls = FixedSizeChunker if strategy == "fixed" else RecursiveChunker

    with patch(
        "raglab.ingestion.chunking.get_tokenizer",
        return_value=tokenizer or WordTokenizer(),
    ):
        return cls(config)


def verify_contract(chunker, text):
    chunks = chunker.chunk(text)

    assert chunks
    assert chunks[0][1]["char_start"] == 0
    assert chunks[-1][1]["char_end"] == len(text)

    reconstructed = ""
    previous_end = 0
    previous_start = -1

    for index, (value, meta) in enumerate(chunks):
        start = meta["char_start"]
        end = meta["char_end"]

        assert 0 <= start < end <= len(text)
        assert value == text[start:end]
        assert meta["source_span"] == (start, end)
        assert meta["chunk_index"] == index
        assert start > previous_start
        assert end > previous_end
        assert start <= previous_end

        count = chunker._tokenizer.count_tokens(value)

        assert meta["token_count"] == count
        assert count <= chunker.config.chunk_size

        overlap = text[start:previous_end]

        assert chunker._tokenizer.count_tokens(overlap) <= chunker.config.chunk_overlap

        reconstructed += text[previous_end:end]
        previous_start = start
        previous_end = end

    assert reconstructed == text

    return chunks


STRATEGIES = ["fixed", "recursive"]


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_short_document(strategy):
    chunker = make_chunker(strategy)
    text = "Short scientific evidence."
    chunks = verify_contract(chunker, text)

    assert len(chunks) == 1


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_original_content_preserved(strategy):
    chunker = make_chunker(strategy)

    text = (
        "UNIQUE_START alpha\n\n"
        "one two three four five six seven eight nine ten\n\n"
        "eleven twelve thirteen fourteen fifteen sixteen "
        "seventeen eighteen nineteen twenty\n\n"
        "UNIQUE_END omega"
    )

    verify_contract(chunker, text)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_no_duplicate_tail(strategy):
    chunker = make_chunker(strategy)

    text = " ".join(f"word{i}" for i in range(1, 27))

    verify_contract(chunker, text)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_unicode_and_whitespace(strategy):
    chunker = make_chunker(strategy, size=8, overlap=2)

    text = (
        "  Ciencia: energia e informacao.\r\n"
        "Portugu?s, ???, ??, ???????.\n"
        "  Evid?ncia ?? e matem?tica.  "
    )

    verify_contract(chunker, text)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_zero_overlap(strategy):
    chunker = make_chunker(strategy, overlap=0)

    text = " ".join(f"token{i}" for i in range(50))

    chunks = verify_contract(chunker, text)

    for left, right in pairwise(chunks):
        assert left[1]["char_end"] == right[1]["char_start"]


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_long_unbroken_text(strategy):
    chunker = make_chunker(
        strategy,
        size=16,
        overlap=3,
        tokenizer=CharacterTokenizer(),
    )

    verify_contract(chunker, "abcdef" * 30)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_determinism(strategy):
    chunker = make_chunker(strategy)

    text = " ".join(f"evidence{i}" for i in range(60))

    assert chunker.chunk(text) == chunker.chunk(text)


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("text", ["", " ", "\n\t"])
def test_blank_documents(strategy, text):
    assert make_chunker(strategy).chunk(text) == []


@pytest.mark.parametrize(
    "values",
    [
        {"chunk_size": 0},
        {"chunk_overlap": -1},
        {"min_chunk_size": 0},
        {"chunk_size": 10, "chunk_overlap": 10},
        {"chunk_size": 10, "min_chunk_size": 11},
    ],
)
def test_invalid_configuration(values):
    with pytest.raises(ValueError):
        ChunkerConfig(**values)


def test_word_tokenizer_contract():
    tokenizer = WordTokenizer()

    expected_word_count = 3
    assert tokenizer.count_tokens("alpha beta gamma") == expected_word_count
    assert tokenizer.count_tokens("") == 0
    assert tokenizer.count_tokens(chr(10) + chr(9)) == 0


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_large_document_requires_multiple_chunks(strategy):
    chunker = make_chunker(strategy)
    text = " ".join(f"word{i}" for i in range(100))

    chunks = verify_contract(chunker, text)

    assert len(chunks) > 1


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_literal_escape_sequences_are_content(strategy):
    text = chr(92) + "n" + chr(92) + "t"
    chunks = verify_contract(make_chunker(strategy), text)

    assert chunks[0][0] == text


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize(
    "text",
    [
        " " * 200 + "evidence",
        "evidence" + " " * 200,
        "alpha" + " " * 200 + "beta",
    ],
)
def test_extended_whitespace_preserved(strategy, text):
    chunker = make_chunker(
        strategy,
        size=16,
        overlap=3,
        tokenizer=CharacterTokenizer(),
    )

    chunks = verify_contract(chunker, text)

    assert any(not meta["indexable"] for _, meta in chunks)

    for value, meta in chunks:
        assert meta["indexable"] == bool(value.strip())


class CountingWordTokenizer(WordTokenizer):
    def __init__(self):
        self.characters_processed = 0

    def count_tokens(self, text):
        self.characters_processed += len(text)
        return super().count_tokens(text)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_bounded_window_scaling(strategy):
    costs = []

    for words in (1000, 8000):
        tokenizer = CountingWordTokenizer()

        chunker = make_chunker(
            strategy,
            size=128,
            overlap=16,
            minimum=32,
            tokenizer=tokenizer,
        )

        text = " ".join("evidence" for _ in range(words))

        verify_contract(chunker, text)
        costs.append(tokenizer.characters_processed)

    maximum_growth = 12

    assert costs[1] <= costs[0] * maximum_growth


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_indexable_metadata_cannot_be_overridden(strategy):
    chunker = make_chunker(strategy)

    chunks = chunker.chunk(
        "scientific evidence",
        {"indexable": False},
    )

    assert chunks[0][1]["indexable"] is True
