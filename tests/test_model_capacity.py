import json
from unittest.mock import Mock, patch

import pytest
from raglab.core.model_capacity import (
    CapacityDiscoveryError,
    discover_capacity,
)

MODEL = "audit-model"
MINILM_LIMIT = 254


def make_snapshot(path, sequence=256, architecture=512):
    (path / "sentence_bert_config.json").write_text(
        json.dumps({"max_seq_length": sequence}),
        encoding="utf-8",
    )
    (path / "config.json").write_text(
        json.dumps({"max_position_embeddings": architecture}),
        encoding="utf-8",
    )
    return path


def make_tokenizer(limit=512, special=2):
    tokenizer = Mock()
    tokenizer.model_max_length = limit
    tokenizer.num_special_tokens_to_add.return_value = special
    return tokenizer


def test_minilm_capacity(tmp_path):
    capacity = discover_capacity(
        MODEL,
        make_tokenizer(),
        snapshot_path=make_snapshot(tmp_path),
    )

    assert capacity.content_limit == MINILM_LIMIT


@pytest.mark.parametrize(
    "sequence,architecture,tokenizer,expected",
    [
        (256, 512, 512, 254),
        (1024, 512, 1024, 510),
        (1024, 1024, 256, 254),
        (2048, 4096, 4096, 2046),
    ],
)
def test_uses_most_restrictive_limit(tmp_path, sequence, architecture, tokenizer, expected):
    capacity = discover_capacity(
        MODEL,
        make_tokenizer(tokenizer),
        snapshot_path=make_snapshot(tmp_path, sequence, architecture),
    )

    assert capacity.content_limit == expected


@pytest.mark.parametrize(
    "invalid",
    [None, 0, -1, True, "256", 256.5],
)
def test_invalid_sequence_limit(tmp_path, invalid):
    with pytest.raises(CapacityDiscoveryError):
        discover_capacity(
            MODEL,
            make_tokenizer(),
            snapshot_path=make_snapshot(tmp_path, sequence=invalid),
        )


def test_missing_configuration_is_rejected(tmp_path):
    with pytest.raises(CapacityDiscoveryError):
        discover_capacity(
            MODEL,
            make_tokenizer(),
            snapshot_path=tmp_path,
        )


def test_corrupted_configuration_is_rejected(tmp_path):
    make_snapshot(tmp_path)

    (tmp_path / "config.json").write_text(
        "{invalid json",
        encoding="utf-8",
    )

    with pytest.raises(CapacityDiscoveryError):
        discover_capacity(
            MODEL,
            make_tokenizer(),
            snapshot_path=tmp_path,
        )


def test_local_cache_only(tmp_path):
    make_snapshot(tmp_path)

    with patch(
        "raglab.core.model_capacity.snapshot_download",
        return_value=str(tmp_path),
    ) as download:
        capacity = discover_capacity(MODEL, make_tokenizer())

        download.assert_called_once_with(
            MODEL,
            local_files_only=True,
        )

        assert capacity.content_limit == MINILM_LIMIT


def test_local_directory_does_not_request_snapshot(tmp_path):
    make_snapshot(tmp_path)

    with patch("raglab.core.model_capacity.snapshot_download") as download:
        capacity = discover_capacity(
            str(tmp_path),
            make_tokenizer(),
        )

        download.assert_not_called()

        assert capacity.content_limit == MINILM_LIMIT


def test_invalid_special_token_budget(tmp_path):
    with pytest.raises(CapacityDiscoveryError):
        discover_capacity(
            MODEL,
            make_tokenizer(special=256),
            snapshot_path=make_snapshot(tmp_path),
        )
