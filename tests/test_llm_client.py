"""Mocked unit tests for GroqLLMClient (no live API calls or quota spent)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import email.utils
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import groq
import httpx
import pytest

from src.config import AppConfig, ChunkingConfig, ModelsConfig, PathsConfig, RetrievalConfig, RetryConfig
from src.llm_client import GroqLLMClient, compute_cache_key, extract_retry_after_seconds


def _make_config(tmp_path: Path, max_retries: int = 3) -> AppConfig:
    return AppConfig(
        models=ModelsConfig(
            rag_model="llama-3.1-8b-instant",
            judge_model="openai/gpt-oss-120b",
            embedding_model="all-MiniLM-L6-v2",
        ),
        chunking=ChunkingConfig(chunk_size=500, chunk_overlap=50),
        retrieval=RetrievalConfig(top_k=3, collection_name="test_docs"),
        retry=RetryConfig(
            max_retries=max_retries,
            initial_backoff_seconds=1.0,
            max_backoff_seconds=10.0,
        ),
        paths=PathsConfig(
            data_dir=str(tmp_path / "data"),
            chroma_dir=str(tmp_path / "chroma_db"),
            cache_dir=str(tmp_path / "cache"),
            results_dir=str(tmp_path / "results"),
            judges_dir=str(tmp_path / "judges"),
        ),
    )


def _mock_raw_response(
    text: str = "Mock answer",
    prompt_tokens: int = 12,
    completion_tokens: int = 8,
) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )


def _make_rate_limit_error(headers: dict[str, str] | None = None) -> groq.RateLimitError:
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(429, headers=headers or {}, request=request)
    return groq.RateLimitError("Rate limit exceeded", response=response, body={"error": "429"})


def _make_bad_request_error() -> groq.BadRequestError:
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(400, request=request)
    return groq.BadRequestError("Bad request", response=response, body={"error": "400"})


def test_cache_key_includes_all_four_parameters() -> None:
    msgs = [{"role": "user", "content": "What is RAG?"}]
    base = compute_cache_key("m1", msgs, 0.0, 256)

    assert base == compute_cache_key("m1", msgs, 0.0, 256)
    assert base != compute_cache_key("m2", msgs, 0.0, 256)
    assert base != compute_cache_key("m1", [{"role": "user", "content": "Other"}], 0.0, 256)
    assert base != compute_cache_key("m1", msgs, 0.2, 256)
    assert base != compute_cache_key("m1", msgs, 0.0, 512)


def test_disk_cache_hit_miss_and_bypass(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    mock_sdk = MagicMock()
    mock_sdk.chat.completions.create.return_value = _mock_raw_response("Cached reply", 10, 5)

    client = GroqLLMClient(cfg, client=mock_sdk, sleep_fn=lambda _: None)
    msgs = [{"role": "user", "content": "Hello"}]

    first = client.chat(msgs, model="llama-3.1-8b-instant", temperature=0.0, max_tokens=100)
    assert first.text == "Cached reply"
    assert first.cached is False
    assert first.total_tokens == 15
    assert mock_sdk.chat.completions.create.call_count == 1

    # Identical call hits disk cache without calling SDK.
    second = client.chat(msgs, model="llama-3.1-8b-instant", temperature=0.0, max_tokens=100)
    assert second.text == "Cached reply"
    assert second.cached is True
    assert second.total_tokens == 15
    assert mock_sdk.chat.completions.create.call_count == 1

    # Changing max_tokens misses cache.
    third = client.chat(msgs, model="llama-3.1-8b-instant", temperature=0.0, max_tokens=200)
    assert third.cached is False
    assert mock_sdk.chat.completions.create.call_count == 2

    # Bypassing cache forces a live call.
    fourth = client.chat(
        msgs, model="llama-3.1-8b-instant", temperature=0.0, max_tokens=100, use_cache=False
    )
    assert fourth.cached is False
    assert mock_sdk.chat.completions.create.call_count == 3
    assert client.cache_hits == 1
    assert client.cache_misses == 3


def test_corrupted_cache_file_is_ignored_and_repaired(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    msgs = [{"role": "user", "content": "Broken cache"}]
    key = compute_cache_key("llama-3.1-8b-instant", msgs, 0.0, 128)
    cache_dir = Path(cfg.paths.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / f"{key}.json").write_text("{not valid json", encoding="utf-8")

    mock_sdk = MagicMock()
    mock_sdk.chat.completions.create.return_value = _mock_raw_response("Recovered")
    client = GroqLLMClient(cfg, client=mock_sdk, sleep_fn=lambda _: None)

    resp = client.chat(msgs, temperature=0.0, max_tokens=128)
    assert resp.text == "Recovered"
    assert resp.cached is False
    assert mock_sdk.chat.completions.create.call_count == 1


def test_retry_uses_retry_after_header_when_present(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, max_retries=2)
    mock_sdk = MagicMock()
    mock_sdk.chat.completions.create.side_effect = [
        _make_rate_limit_error(headers={"Retry-After": "2.5"}),
        _mock_raw_response("Success after Retry-After"),
    ]
    sleeps: list[float] = []
    client = GroqLLMClient(cfg, client=mock_sdk, sleep_fn=sleeps.append)

    resp = client.chat([{"role": "user", "content": "Test 429"}])
    assert resp.text == "Success after Retry-After"
    assert sleeps == [2.5]
    assert mock_sdk.chat.completions.create.call_count == 2


def test_extract_retry_after_http_date() -> None:
    future_dt = datetime.now(timezone.utc) + timedelta(seconds=5)
    err = _make_rate_limit_error(headers={"Retry-After": email.utils.format_datetime(future_dt)})
    delay = extract_retry_after_seconds(err)
    assert delay is not None
    assert 3.0 <= delay <= 6.0


def test_retry_exponential_backoff_without_retry_after(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, max_retries=3)
    mock_sdk = MagicMock()
    mock_sdk.chat.completions.create.side_effect = [
        _make_rate_limit_error(),
        _make_rate_limit_error(),
        _mock_raw_response("Success after backoff"),
    ]
    sleeps: list[float] = []
    client = GroqLLMClient(
        cfg,
        client=mock_sdk,
        sleep_fn=sleeps.append,
        jitter_fn=lambda low, high: 0.1,
    )

    resp = client.chat([{"role": "user", "content": "Backoff test"}])
    assert resp.text == "Success after backoff"
    # Attempt 0: 1.0 * 2^0 + 0.1 = 1.1; Attempt 1: 1.0 * 2^1 + 0.1 = 2.1
    assert sleeps == [pytest.approx(1.1), pytest.approx(2.1)]
    assert mock_sdk.chat.completions.create.call_count == 3


def test_raises_after_max_retries_exhausted(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, max_retries=2)
    mock_sdk = MagicMock()
    mock_sdk.chat.completions.create.side_effect = [
        _make_rate_limit_error(headers={"Retry-After": "1"}),
        _make_rate_limit_error(headers={"Retry-After": "1"}),
        _make_rate_limit_error(headers={"Retry-After": "1"}),
    ]
    sleeps: list[float] = []
    client = GroqLLMClient(cfg, client=mock_sdk, sleep_fn=sleeps.append)

    with pytest.raises(groq.RateLimitError):
        client.chat([{"role": "user", "content": "Always 429"}])

    assert sleeps == [1.0, 1.0]
    assert mock_sdk.chat.completions.create.call_count == 3


def test_non_retryable_error_fails_immediately(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, max_retries=3)
    mock_sdk = MagicMock()
    mock_sdk.chat.completions.create.side_effect = _make_bad_request_error()
    sleeps: list[float] = []
    client = GroqLLMClient(cfg, client=mock_sdk, sleep_fn=sleeps.append)

    with pytest.raises(groq.BadRequestError):
        client.chat([{"role": "user", "content": "Bad request"}])

    assert sleeps == []
    assert mock_sdk.chat.completions.create.call_count == 1
