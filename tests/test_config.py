"""Unit tests for configuration loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config import AppConfig, get_groq_api_key, load_config


def test_load_default_config() -> None:
    cfg = load_config("config.yaml")
    assert isinstance(cfg, AppConfig)
    assert cfg.models.rag_model
    assert cfg.models.judge_model
    assert cfg.models.rag_model != cfg.models.judge_model
    assert cfg.chunking.chunk_size > cfg.chunking.chunk_overlap >= 0
    assert cfg.retrieval.top_k > 0


def test_missing_config_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "does_not_exist.yaml")


def test_invalid_chunk_overlap_raises(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad_config.yaml"
    bad_yaml.write_text(
        """
models:
  rag_model: "a"
  judge_model: "b"
  embedding_model: "c"
chunking:
  chunk_size: 200
  chunk_overlap: 200
retrieval:
  top_k: 3
  collection_name: "docs"
retry:
  max_retries: 2
  initial_backoff_seconds: 1.0
  max_backoff_seconds: 10.0
paths:
  data_dir: "data"
  chroma_dir: "chroma_db"
  cache_dir: "cache"
  results_dir: "results"
  judges_dir: "judges"
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="chunk_overlap"):
        load_config(bad_yaml)


def test_invalid_top_k_raises(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad_topk.yaml"
    bad_yaml.write_text(
        """
models:
  rag_model: "a"
  judge_model: "b"
  embedding_model: "c"
chunking:
  chunk_size: 500
  chunk_overlap: 100
retrieval:
  top_k: 0
  collection_name: "docs"
retry:
  max_retries: 2
  initial_backoff_seconds: 1.0
  max_backoff_seconds: 10.0
paths:
  data_dir: "data"
  chroma_dir: "chroma_db"
  cache_dir: "cache"
  results_dir: "results"
  judges_dir: "judges"
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="top_k"):
        load_config(bad_yaml)


def test_get_groq_api_key_reads_env_and_validates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    missing_env = tmp_path / "missing.env"
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        get_groq_api_key(env_path=missing_env)

    fake_env = tmp_path / ".env"
    fake_env.write_text("GROQ_API_KEY=dummy_test_value\n", encoding="utf-8")
    assert get_groq_api_key(env_path=fake_env) == "dummy_test_value"
