import random
from unittest.mock import patch

import pytest
from raglab.ingestion.chunking import (
    ChunkerConfig,
    FixedSizeChunker,
    RecursiveChunker,
)


class WordTokenizer:
    def count_tokens(self, text):
        return len(text.split())


class CharacterTokenizer:
    def count_tokens(self, text):
        return len(text)


class NonMonotonicTokenizer:
    def count_tokens(self, text):
        return len(text) - 2 * text.count("ab")


def build_cases():
    cases = [
        (
            "leading-whitespace",
            " " * 200 + "evidence",
            CharacterTokenizer,
        ),
        (
            "trailing-whitespace",
            "evidence" + " " * 200,
            CharacterTokenizer,
        ),
        (
            "internal-whitespace",
            "alpha" + " " * 200 + "beta",
            CharacterTokenizer,
        ),
        ("long-word", "x" * 1000, CharacterTokenizer),
        ("unicode-combining", "e\u0301 " * 100, CharacterTokenizer),
        ("emoji-sequences", "??????????? ?? " * 50, CharacterTokenizer),
        (
            "mixed-languages",
            "Portugu?s ??? ?? ??????? " * 50,
            WordTokenizer,
        ),
        (
            "nonmonotonic",
            "ababcababc" * 100,
            NonMonotonicTokenizer,
        ),
        ("literal-escapes", r"\n\t\r" * 50, CharacterTokenizer),
        ("blank-document", " \t\n" * 100, CharacterTokenizer),
        ("short-tail", "word " * 101, WordTokenizer),
    ]

    rng = random.Random(20261230)

    alphabet = [
        "a",
        "b",
        " ",
        "\n",
        "\t",
        "?",
        "?",
        "??",
        ".",
        "?",
    ]

    for i in range(50):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 300)))

        cases.append((f"random-{i:02d}", text, CharacterTokenizer))

    return [pytest.param(text, tokenizer, id=name) for name, text, tokenizer in cases]


@pytest.mark.parametrize(
    "strategy,cls",
    [
        ("fixed", FixedSizeChunker),
        ("recursive", RecursiveChunker),
    ],
)
@pytest.mark.parametrize("text,tokenizer_cls", build_cases())
def test_adversarial_source_contract(
    strategy,
    cls,
    text,
    tokenizer_cls,
):
    tokenizer = tokenizer_cls()

    config = ChunkerConfig(
        strategy=strategy,
        chunk_size=16,
        chunk_overlap=3,
        min_chunk_size=4,
    )

    with patch(
        "raglab.ingestion.chunking.get_tokenizer",
        return_value=tokenizer,
    ):
        chunker = cls(config)

    chunks = chunker.chunk(text)

    if not text.strip():
        assert chunks == []
        return

    assert chunks

    previous_end = 0
    previous_start = -1
    reconstructed = []

    for index, (value, meta) in enumerate(chunks):
        start = meta["char_start"]
        end = meta["char_end"]

        assert 0 <= start < end <= len(text)
        assert start > previous_start
        assert end > previous_end
        assert start <= previous_end
        assert value == text[start:end]
        assert meta["source_span"] == (start, end)
        assert meta["chunk_index"] == index
        assert meta["indexable"] == bool(value.strip())

        count = tokenizer.count_tokens(value)

        assert count == meta["token_count"]
        assert count <= config.chunk_size

        assert tokenizer.count_tokens(text[start:previous_end]) <= config.chunk_overlap

        reconstructed.append(text[previous_end:end])

        previous_start = start
        previous_end = end

    assert previous_end == len(text)
    assert "".join(reconstructed) == text
