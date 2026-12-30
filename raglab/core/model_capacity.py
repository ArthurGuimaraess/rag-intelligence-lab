from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

from huggingface_hub import snapshot_download

from raglab.core.embedding_capacity import EmbeddingCapacity


class CapacityDiscoveryError(ValueError):
    def __init__(self, model_name: str) -> None:
        super().__init__(f"Cannot establish reliable capacity for {model_name}")


class CapacityTokenizer(Protocol):
    @property
    def model_max_length(self) -> int: ...

    def num_special_tokens_to_add(self, pair: bool = False) -> int: ...


def _positive_integer(value: object) -> bool:
    return type(value) is int and int(value) > 0


def _validate_limits(
    model_name: str,
    limits: tuple[object, ...],
) -> None:
    if not all(_positive_integer(value) for value in limits):
        raise CapacityDiscoveryError(model_name)


def discover_capacity(
    model_name: str,
    tokenizer: CapacityTokenizer,
    *,
    snapshot_path: Path | None = None,
) -> EmbeddingCapacity:
    try:
        path = snapshot_path

        if path is None:
            candidate = Path(model_name)

            if candidate.is_dir():
                path = candidate
            else:
                path = Path(
                    snapshot_download(
                        model_name,
                        local_files_only=True,
                    )
                )

        sentence_config = json.loads(
            (path / "sentence_bert_config.json").read_text(encoding="utf-8")
        )

        model_config = json.loads((path / "config.json").read_text(encoding="utf-8"))

        sequence_limit = sentence_config.get("max_seq_length")
        architecture_limit = model_config.get("max_position_embeddings")
        tokenizer_limit = tokenizer.model_max_length

        limits = (
            sequence_limit,
            architecture_limit,
            tokenizer_limit,
        )

        _validate_limits(model_name, limits)

        return EmbeddingCapacity(
            model_name=model_name,
            sequence_limit=min(limits),
            special_tokens=tokenizer.num_special_tokens_to_add(pair=False),
        )

    except CapacityDiscoveryError:
        raise
    except Exception as exc:
        raise CapacityDiscoveryError(model_name) from exc
