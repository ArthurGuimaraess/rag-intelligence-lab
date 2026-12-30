"""Conservative local evidence selection; not a generative QA or entailment model."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from raglab.core.config import AbstentionConfig
from raglab.generation.embeddings import EmbeddingProvider
from raglab.retrieval import RetrievalResult

_STOP = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "do",
        "does",
        "did",
        "how",
        "what",
        "which",
        "who",
        "whom",
        "where",
        "when",
        "why",
        "of",
        "in",
        "on",
        "for",
        "at",
        "from",
        "to",
        "with",
        "by",
        "as",
        "and",
        "or",
        "not",
        "about",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "can",
        "could",
        "would",
        "should",
        "has",
        "have",
        "had",
        "s",
        "i",
        "you",
        "we",
        "they",
        "o",
        "os",
        "um",
        "uma",
        "de",
        "da",
        "das",
        "dos",
        "no",
        "na",
        "nos",
        "nas",
        "em",
        "para",
        "por",
        "com",
        "e",
        "ou",
        "que",
        "qual",
        "quais",
        "como",
        "onde",
        "quando",
        "quem",
        "quanto",
        "quanta",
        "quantos",
        "quantas",
        "é",
        "foi",
        "ser",
    }
)
_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
_INJECTION = re.compile(
    r"(?i)\b(?:ignore|disregard|override)\b.{0,60}\b(?:instructions?|prompt|rules?)\b"
    r"|\b(?:system|developer)\s*:\s*|<\/?(?:system|assistant|developer)>"
)
MAX_PASSAGES = 5
MIN_DISTINCT_TERMS = 2
MIN_STEM_LENGTH = 3


@dataclass(frozen=True, slots=True)
class Evidence:
    result: RetrievalResult
    coverage: float
    similarity: float


def _term(word: str) -> str:
    # Conservative English plural normalization, not general stemming.
    if len(word) > MIN_STEM_LENGTH and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def terms(text: str) -> set[str]:
    return {_term(word) for word in _TOKEN.findall(text.casefold()) if word not in _STOP}


def choose_evidence(
    question: str,
    retrieved: list[RetrievalResult],
    provider: EmbeddingProvider,
    policy: AbstentionConfig,
) -> list[Evidence]:
    query_terms = terms(question)
    if (
        not query_terms
        or _INJECTION.search(question)
        or re.search(r"(?i)\b(?:not|never|without|não|sem)\b", question)
    ):
        return []
    selected = []
    for item in retrieved[:MAX_PASSAGES]:
        if _INJECTION.search(item.text):
            continue
        overlap = len(query_terms & terms(item.text))
        coverage = overlap / len(query_terms)
        if overlap >= min(MIN_DISTINCT_TERMS, len(query_terms)) and coverage >= (
            policy.evidence_coverage_threshold
        ):
            selected.append((item, coverage))
    if not selected:
        return []
    query_vector = provider.embed_query(question)
    matrix = provider.embed([item.text for item, _ in selected])
    query_norm = np.linalg.norm(query_vector)
    norms = np.linalg.norm(matrix, axis=1)
    if (
        not np.isfinite(query_vector).all()
        or not np.isfinite(matrix).all()
        or query_norm == 0
        or (norms == 0).any()
    ):
        return []
    scores = (matrix @ query_vector) / (norms * query_norm)
    evidence = [
        Evidence(item, coverage, float(score))
        for (item, coverage), score in zip(selected, scores, strict=True)
        if score >= policy.confidence_threshold
    ]
    # Similarity and partial overlap are only candidate filters. To quote a
    # passage as a response, each content term must appear in that passage.
    # This intentionally sacrifices paraphrase recall to reduce unsupported
    # claims. Explicit comparison can span more than one candidate.
    complete = [item for item in evidence if query_terms <= terms(item.result.text)]
    if complete:
        return complete
    if re.search(r"(?i)\b(?:compare|comparar|compare-os)\b", question):
        comparison_terms = query_terms - {"compare", "comparar"}
        combined = set().union(*(terms(item.result.text) for item in evidence))
        if comparison_terms <= combined:
            return evidence
    return []
