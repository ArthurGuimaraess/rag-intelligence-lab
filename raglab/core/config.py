from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationInfo, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class IngestionChunkingConfig(BaseModel):
    strategy: Literal["fixed", "recursive", "semantic"] = "recursive"
    chunk_size: int = Field(default=512, ge=64, le=8192)
    chunk_overlap: int = Field(default=64, ge=0)
    min_chunk_size: int = Field(default=64, ge=16)

    @field_validator("chunk_overlap")
    @classmethod
    def validate_overlap(cls, v: int, info: ValidationInfo) -> int:
        chunk_size = info.data.get("chunk_size", 512)
        if v >= chunk_size:
            raise ValueError("chunk_overlap must be less than chunk_size")
        return v

    @field_validator("min_chunk_size")
    @classmethod
    def validate_min_chunk(cls, v: int, info: ValidationInfo) -> int:
        chunk_size = info.data.get("chunk_size", 512)
        if v > chunk_size:
            raise ValueError("min_chunk_size must not exceed chunk_size")
        return v


class IngestionLoadersConfig(BaseModel):
    pdf_extract_images: bool = False
    markdown_extract_frontmatter: bool = True


class IngestionConfig(BaseModel):
    chunking: IngestionChunkingConfig = Field(default_factory=IngestionChunkingConfig)
    loaders: IngestionLoadersConfig = Field(default_factory=IngestionLoadersConfig)


class VectorIndexConfig(BaseModel):
    backend: Literal["faiss"] = "faiss"
    index_type: Literal["flat", "ivf", "hnsw"] = "flat"
    ivf_nlist: int = Field(default=100, ge=1)
    hnsw_m: int = Field(default=16, ge=4)
    hnsw_ef_construction: int = Field(default=200, ge=1)


class LexicalIndexConfig(BaseModel):
    backend: Literal["bm25"] = "bm25"
    tokenizer: Literal["word", "ngram"] = "word"
    ngram_range: tuple[int, int] = (1, 2)
    k1: float = Field(default=1.5, gt=0)
    b: float = Field(default=0.75, ge=0, le=1)


class IndexConfig(BaseModel):
    vector: VectorIndexConfig = Field(default_factory=VectorIndexConfig)
    lexical: LexicalIndexConfig = Field(default_factory=LexicalIndexConfig)


class SemanticRetrievalConfig(BaseModel):
    model: str = "sentence-transformers/all-MiniLM-L6-v2"
    model_path: str | None = None
    batch_size: int = Field(default=32, ge=1)
    normalize: bool = True


class LexicalRetrievalConfig(BaseModel):
    top_k: int = Field(default=50, ge=1)


class HybridRetrievalConfig(BaseModel):
    method: Literal["rrf", "weighted"] = "rrf"
    rrf_k: int = Field(default=60, ge=1)
    weights: tuple[float, float] = (0.5, 0.5)


class RerankConfig(BaseModel):
    enabled: bool = False
    model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    top_k: int = Field(default=50, ge=1)


class RetrievalConfig(BaseModel):
    semantic: SemanticRetrievalConfig = Field(default_factory=SemanticRetrievalConfig)
    lexical: LexicalRetrievalConfig = Field(default_factory=LexicalRetrievalConfig)
    hybrid: HybridRetrievalConfig = Field(default_factory=HybridRetrievalConfig)
    rerank: RerankConfig = Field(default_factory=RerankConfig)


class FreeLLMAPIConfig(BaseModel):
    base_url: str = "http://127.0.0.1:31415/v1"
    api_key_env: str = "FREELLM_API_KEY"
    model: str = "auto:opencode-free"
    timeout: int = Field(default=30, ge=1)


class CitationsConfig(BaseModel):
    style: Literal["inline", "numbered"] = "inline"
    require_verification: bool = True


class AbstentionConfig(BaseModel):
    enabled: bool = True
    evidence_coverage_threshold: float = Field(default=0.3, ge=0, le=1)
    confidence_threshold: float = Field(default=0.4, ge=0, le=1)


class SecurityConfig(BaseModel):
    injection_detection: bool = True
    max_document_chars: int = Field(default=100000, ge=1000)
    strip_instructions: bool = True


class GenerationConfig(BaseModel):
    provider: Literal["deterministic", "freellmapi"] = "deterministic"
    deterministic_seed: int = Field(default=42, ge=0)
    freellmapi: FreeLLMAPIConfig = Field(default_factory=FreeLLMAPIConfig)
    citations: CitationsConfig = Field(default_factory=CitationsConfig)
    abstention: AbstentionConfig = Field(default_factory=AbstentionConfig)
    security: SecurityConfig = Field(default_factory=SecurityConfig)


class EvaluationConfig(BaseModel):
    corpus_path: str = "data/eval"
    k_values: tuple[int, ...] = (1, 3, 5, 10, 20)
    num_runs: int = Field(default=3, ge=1)
    seed: int = Field(default=42, ge=0)


class StorageConfig(BaseModel):
    database_path: str = "data/raglab.db"
    vector_index_path: str = "data/indexes/vector.faiss"
    lexical_index_path: str = "data/indexes/lexical.pkl"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
    )

    ingestion: IngestionConfig = Field(default_factory=IngestionConfig)
    index: IndexConfig = Field(default_factory=IndexConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)

    @property
    def database_path(self) -> Path:
        return Path(self.storage.database_path)

    @property
    def vector_index_path(self) -> Path:
        return Path(self.storage.vector_index_path)

    @property
    def lexical_index_path(self) -> Path:
        return Path(self.storage.lexical_index_path)

    @property
    def eval_corpus_path(self) -> Path:
        return Path(self.evaluation.corpus_path)


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def reset_settings() -> None:
    global _settings
    _settings = None
