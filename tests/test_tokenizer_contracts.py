from unittest.mock import Mock, patch

from raglab.ingestion.chunking import Tokenizer, get_tokenizer

MODEL_A = "audit-tokenizer-model-a"
MODEL_B = "audit-tokenizer-model-b"
TOKENIZER_LIMIT = 512
LONG_TOKEN_COUNT = 700


def make_backend():
    backend = Mock()
    backend.model_max_length = TOKENIZER_LIMIT
    backend.encode.side_effect = lambda text, **kwargs: list(range(len(text.split())))
    backend.decode.return_value = "decoded text"
    return backend


def test_same_model_reuses_cache():
    assert get_tokenizer(MODEL_A) is get_tokenizer(MODEL_A)


def test_different_models_use_separate_cache():
    assert get_tokenizer(MODEL_A) is not get_tokenizer(MODEL_B)


def test_constructor_does_not_load_tokenizer():
    with patch("transformers.AutoTokenizer.from_pretrained") as loader:
        Tokenizer(MODEL_A)
        loader.assert_not_called()


def test_load_is_local_and_disables_remote_code():
    with patch(
        "transformers.AutoTokenizer.from_pretrained",
        return_value=make_backend(),
    ) as loader:
        tokenizer = Tokenizer(MODEL_A)

        assert tokenizer.is_exact

        loader.assert_called_once_with(
            MODEL_A,
            local_files_only=True,
            trust_remote_code=False,
        )


def test_successful_load_is_reused():
    with patch(
        "transformers.AutoTokenizer.from_pretrained",
        return_value=make_backend(),
    ) as loader:
        tokenizer = Tokenizer(MODEL_A)

        tokenizer.count_tokens("one two")
        tokenizer.count_tokens("three four")
        assert tokenizer.is_exact

        loader.assert_called_once()


def test_failed_load_is_not_repeated():
    with patch(
        "transformers.AutoTokenizer.from_pretrained",
        side_effect=OSError("Unavailable"),
    ) as loader:
        tokenizer = Tokenizer(MODEL_A)

        tokenizer.count_tokens("one two")
        tokenizer.count_tokens("three four")
        assert not tokenizer.is_exact

        loader.assert_called_once()


def test_fallback_is_explicitly_identifiable():
    with patch(
        "transformers.AutoTokenizer.from_pretrained",
        side_effect=OSError("Unavailable"),
    ):
        tokenizer = Tokenizer(MODEL_A)
        expected = 3

        assert tokenizer.count_tokens("one two three") == expected
        assert not tokenizer.is_exact


def test_token_count_does_not_truncate():
    backend = make_backend()

    with patch(
        "transformers.AutoTokenizer.from_pretrained",
        return_value=backend,
    ):
        tokenizer = Tokenizer(MODEL_A)
        text = "evidence " * LONG_TOKEN_COUNT

        assert tokenizer.count_tokens(text) == LONG_TOKEN_COUNT

        backend.encode.assert_called_once_with(
            text,
            add_special_tokens=False,
            truncation=False,
            verbose=False,
        )


def test_tokenizer_limit_loaded_lazily():
    with patch(
        "transformers.AutoTokenizer.from_pretrained",
        return_value=make_backend(),
    ) as loader:
        tokenizer = Tokenizer(MODEL_A)

        loader.assert_not_called()

        assert tokenizer.max_length == TOKENIZER_LIMIT

        loader.assert_called_once()


def test_whitespace_has_zero_tokens():
    with patch(
        "transformers.AutoTokenizer.from_pretrained",
        return_value=make_backend(),
    ):
        tokenizer = Tokenizer(MODEL_A)

        assert tokenizer.count_tokens(" " * 1000) == 0


def test_decode_delegates_to_backend():
    backend = make_backend()

    with patch(
        "transformers.AutoTokenizer.from_pretrained",
        return_value=backend,
    ):
        tokenizer = Tokenizer(MODEL_A)

        assert tokenizer.decode([1, 2]) == "decoded text"
        backend.decode.assert_called_once_with([1, 2])


def test_model_instances_use_correct_backends():
    first_backend = make_backend()
    second_backend = make_backend()

    with patch(
        "transformers.AutoTokenizer.from_pretrained",
        side_effect=[first_backend, second_backend],
    ):
        first = Tokenizer(MODEL_A)
        second = Tokenizer(MODEL_B)

        assert first.tokenizer is first_backend
        assert second.tokenizer is second_backend
        assert first.tokenizer is not second.tokenizer
