from __future__ import annotations

import json
import logging
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import requests

from raglab.core import GenerationError, ModelLoadError
from raglab.core.config import get_settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class GenerationResult:
    text: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float = 0.0
    finish_reason: str = "stop"
    metadata: dict[str, Any] = field(default_factory=dict)


class LLMProvider(ABC):
    @abstractmethod
    def generate(
        self,
        prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: list[str] | None = None,
    ) -> GenerationResult:
        pass

    @abstractmethod
    def get_model_name(self) -> str:
        pass


class DeterministicProvider(LLMProvider):
    def __init__(self, seed: int = 42) -> None:
        self._seed = seed
        self._counter = 0
        self._lock = threading.Lock()

    def generate(
        self,
        prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: list[str] | None = None,
    ) -> GenerationResult:
        with self._lock:
            self._counter += 1
            counter = self._counter

        content_hash = abs(hash(prompt)) % 10000
        base_text = (
            f"[Deterministic response #{counter} for prompt hash {content_hash}] "
            f"This is a simulated answer based on the provided context. "
            f"The actual LLM would generate a response here using the retrieved documents."
        )

        metadata: dict[str, Any] = {"seed": self._seed, "counter": counter}

        if temperature == 0.0:
            return GenerationResult(
                text=base_text,
                model="deterministic",
                prompt_tokens=len(prompt.split()),
                completion_tokens=len(base_text.split()),
                latency_ms=0.1,
                finish_reason="stop",
                metadata=metadata,
            )
        else:
            import random

            rng = random.Random(self._seed + counter)
            variations = [
                "Based on the context, ",
                "According to the retrieved information, ",
                "The documents indicate that ",
                "From the provided sources, ",
            ]
            variation = rng.choice(variations)
            metadata["temperature"] = temperature
            return GenerationResult(
                text=variation + base_text,
                model="deterministic",
                prompt_tokens=len(prompt.split()),
                completion_tokens=len(base_text.split()) + 5,
                latency_ms=0.1,
                finish_reason="stop",
                metadata=metadata,
            )

    def get_model_name(self) -> str:
        return "deterministic"


class FreeLLMAPIProvider(LLMProvider):
    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        settings = get_settings()
        self.base_url = base_url or settings.generation.freellmapi.base_url
        self.model = model or settings.generation.freellmapi.model
        self.timeout = timeout
        self._session = requests.Session()
        self._session.headers.update({"Content-Type": "application/json"})

    def generate(
        self,
        prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: list[str] | None = None,
    ) -> GenerationResult:
        url = f"{self.base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
        }
        if stop:
            payload["stop"] = stop

        start_time = time.perf_counter()
        try:
            response = self._session.post(url, json=payload, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()
            latency_ms = (time.perf_counter() - start_time) * 1000

            choice = data["choices"][0]
            text = choice["message"]["content"]
            finish_reason = choice.get("finish_reason", "stop")
            usage = data.get("usage", {})
            prompt_tokens = usage.get("prompt_tokens", len(prompt.split()))
            completion_tokens = usage.get("completion_tokens", len(text.split()))

            return GenerationResult(
                text=text,
                model=self.model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                latency_ms=latency_ms,
                finish_reason=finish_reason,
                metadata={"provider": "freellmapi", "base_url": self.base_url},
            )
        except requests.exceptions.ConnectionError as e:
            raise GenerationError(
                f"Cannot connect to FreeLLMAPI at {self.base_url}. "
                f"Ensure the service is running at http://127.0.0.1:31415/v1"
            ) from e
        except requests.exceptions.Timeout as e:
            raise GenerationError(f"Request to FreeLLMAPI timed out after {self.timeout}s") from e
        except requests.exceptions.HTTPError as e:
            err_response = e.response
            if err_response is not None:
                raise GenerationError(
                    f"FreeLLMAPI returned error: {err_response.status_code} - {err_response.text}"
                ) from e
            raise GenerationError("FreeLLMAPI HTTP error") from e
        except (KeyError, IndexError, json.JSONDecodeError) as e:
            raise GenerationError(f"Invalid response format from FreeLLMAPI: {e}") from e

    def get_model_name(self) -> str:
        return self.model


_provider_instance: LLMProvider | None = None
_provider_lock = threading.Lock()


def get_llm_provider(provider_type: str | None = None) -> LLMProvider:
    global _provider_instance
    if _provider_instance is None:
        with _provider_lock:
            if _provider_instance is None:
                _provider_instance = _create_provider(provider_type)
    return _provider_instance


def _create_provider(provider_type: str | None = None) -> LLMProvider:
    settings = get_settings()
    ptype = provider_type or settings.generation.provider

    if ptype == "deterministic":
        logger.info("Using DeterministicProvider")
        return DeterministicProvider(seed=settings.generation.deterministic_seed)
    elif ptype == "freellmapi":
        logger.info("Using FreeLLMAPIProvider")
        return FreeLLMAPIProvider()
    else:
        raise ModelLoadError(f"Unknown provider type: {ptype}. Use 'deterministic' or 'freellmapi'")


def reset_provider() -> None:
    global _provider_instance
    with _provider_lock:
        _provider_instance = None
