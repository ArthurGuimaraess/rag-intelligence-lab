from __future__ import annotations

from typing import Any


class RAGLabError(Exception):
    def __init__(self, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def __str__(self) -> str:
        if self.details:
            return f"{self.message} | Details: {self.details}"
        return self.message


class ConfigurationError(RAGLabError):
    pass


class IngestionError(RAGLabError):
    pass


class DocumentLoadError(IngestionError):
    def __init__(
        self,
        message: str,
        source_path: str | None = None,
        details: dict[str, Any] | None = None,
    ):
        super().__init__(message, details)
        self.source_path = source_path


class ChunkingError(IngestionError):
    pass


class IndexError(RAGLabError):
    pass


class VectorIndexError(IndexError):
    pass


class LexicalIndexError(IndexError):
    pass


class DocumentStoreError(IndexError):
    pass


class RetrievalError(RAGLabError):
    pass


class EmptyIndexError(RetrievalError):
    pass


class GenerationError(RAGLabError):
    pass


class ProviderError(GenerationError):
    pass


class DeterministicProviderError(ProviderError):
    pass


class FreeLLMAPIError(ProviderError):
    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        details: dict[str, Any] | None = None,
    ):
        super().__init__(message, details)
        self.status_code = status_code


class CitationError(GenerationError):
    pass


class CitationValidationError(CitationError):
    pass


class AbstentionError(GenerationError):
    pass


class SecurityError(RAGLabError):
    pass


class PromptInjectionDetected(SecurityError):  # noqa: N818 - public API compatibility
    def __init__(
        self,
        message: str,
        pattern: str | None = None,
        severity: str = "high",
        details: dict[str, Any] | None = None,
    ):
        super().__init__(message, details)
        self.pattern = pattern
        self.severity = severity


class EvaluationError(RAGLabError):
    pass


class MetricsError(EvaluationError):
    pass


class DatasetError(EvaluationError):
    pass


class BenchmarkError(EvaluationError):
    pass


class InterfaceError(RAGLabError):
    pass


class CLIError(InterfaceError):
    pass


class APIError(InterfaceError):
    pass


class ResourceError(RAGLabError):
    pass


class ModelLoadError(ResourceError):
    pass


class EmbeddingError(ModelLoadError):
    pass


class DiskSpaceError(ResourceError):
    pass


class MemoryError(ResourceError):
    pass


class ValidationError(RAGLabError):
    pass
