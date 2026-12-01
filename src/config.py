"""Configuration loader and validator for the RAG evaluation framework."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv


@dataclass(frozen=True)
class ModelsConfig:
    """Model names for RAG generation, LLM judging, and local embeddings."""

    rag_model: str
    judge_model: str
    embedding_model: str


@dataclass(frozen=True)
class ChunkingConfig:
    """Text chunking parameters for document ingestion."""

    chunk_size: int
    chunk_overlap: int


@dataclass(frozen=True)
class RetrievalConfig:
    """Vector store retrieval settings."""

    top_k: int
    collection_name: str


@dataclass(frozen=True)
class RetryConfig:
    """Exponential backoff settings for transient API failures (e.g. HTTP 429)."""

    max_retries: int
    initial_backoff_seconds: float
    max_backoff_seconds: float


@dataclass(frozen=True)
class PathsConfig:
    """Local filesystem directories used across the pipeline."""

    data_dir: str
    chroma_dir: str
    cache_dir: str
    results_dir: str
    judges_dir: str


@dataclass(frozen=True)
class AppConfig:
    """Top-level validated application configuration."""

    models: ModelsConfig
    chunking: ChunkingConfig
    retrieval: RetrievalConfig
    retry: RetryConfig
    paths: PathsConfig


def _require_section(raw: dict[str, Any], name: str) -> dict[str, Any]:
    section = raw.get(name)
    if not isinstance(section, dict):
        raise ValueError(f"Config section '{name}' must be a mapping.")
    return section


def _require_non_empty_str(section: dict[str, Any], key: str, section_name: str) -> str:
    value = section.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Config '{section_name}.{key}' must be a non-empty string.")
    return value.strip()


def _validate_config(cfg: AppConfig) -> None:
    if cfg.chunking.chunk_size <= 0:
        raise ValueError("Config 'chunking.chunk_size' must be > 0.")
    if cfg.chunking.chunk_overlap < 0:
        raise ValueError("Config 'chunking.chunk_overlap' must be >= 0.")
    if cfg.chunking.chunk_overlap >= cfg.chunking.chunk_size:
        raise ValueError("Config 'chunking.chunk_overlap' must be smaller than 'chunking.chunk_size'.")
    if cfg.retrieval.top_k <= 0:
        raise ValueError("Config 'retrieval.top_k' must be > 0.")
    if cfg.retry.max_retries < 0:
        raise ValueError("Config 'retry.max_retries' must be >= 0.")
    if cfg.retry.initial_backoff_seconds <= 0:
        raise ValueError("Config 'retry.initial_backoff_seconds' must be > 0.")
    if cfg.retry.max_backoff_seconds < cfg.retry.initial_backoff_seconds:
        raise ValueError(
            "Config 'retry.max_backoff_seconds' must be >= 'retry.initial_backoff_seconds'."
        )


def load_config(config_path: str | Path = "config.yaml") -> AppConfig:
    """Load and validate configuration from a UTF-8 YAML file."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if not isinstance(raw, dict):
        raise ValueError("Configuration root must be a YAML mapping.")

    models_raw = _require_section(raw, "models")
    chunking_raw = _require_section(raw, "chunking")
    retrieval_raw = _require_section(raw, "retrieval")
    retry_raw = _require_section(raw, "retry")
    paths_raw = _require_section(raw, "paths")

    cfg = AppConfig(
        models=ModelsConfig(
            rag_model=_require_non_empty_str(models_raw, "rag_model", "models"),
            judge_model=_require_non_empty_str(models_raw, "judge_model", "models"),
            embedding_model=_require_non_empty_str(models_raw, "embedding_model", "models"),
        ),
        chunking=ChunkingConfig(
            chunk_size=int(chunking_raw["chunk_size"]),
            chunk_overlap=int(chunking_raw["chunk_overlap"]),
        ),
        retrieval=RetrievalConfig(
            top_k=int(retrieval_raw["top_k"]),
            collection_name=_require_non_empty_str(retrieval_raw, "collection_name", "retrieval"),
        ),
        retry=RetryConfig(
            max_retries=int(retry_raw["max_retries"]),
            initial_backoff_seconds=float(retry_raw["initial_backoff_seconds"]),
            max_backoff_seconds=float(retry_raw["max_backoff_seconds"]),
        ),
        paths=PathsConfig(
            data_dir=_require_non_empty_str(paths_raw, "data_dir", "paths"),
            chroma_dir=_require_non_empty_str(paths_raw, "chroma_dir", "paths"),
            cache_dir=_require_non_empty_str(paths_raw, "cache_dir", "paths"),
            results_dir=_require_non_empty_str(paths_raw, "results_dir", "paths"),
            judges_dir=_require_non_empty_str(paths_raw, "judges_dir", "paths"),
        ),
    )
    _validate_config(cfg)
    return cfg


def get_groq_api_key(env_path: str | Path | None = None) -> str:
    """Load .env if present and return GROQ_API_KEY without logging or storing it."""
    load_dotenv(dotenv_path=env_path, encoding="utf-8")
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        raise ValueError("GROQ_API_KEY is missing. Set it in your .env file or environment.")
    return api_key
