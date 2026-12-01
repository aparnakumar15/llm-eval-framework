"""Resilient Groq LLM client with SHA-256 disk caching and 429 Retry-After backoff."""

from __future__ import annotations

import email.utils
import hashlib
import json
import random
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import groq

from src.config import AppConfig, RetryConfig, get_groq_api_key


@dataclass(frozen=True)
class LLMResponse:
    """Normalized response returned by GroqLLMClient."""

    text: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_seconds: float
    cached: bool


def compute_cache_key(
    model: str,
    messages: Sequence[dict[str, Any]],
    temperature: float,
    max_tokens: int | None,
) -> str:
    """Build a deterministic SHA-256 key from model, messages, temperature, and max_tokens."""
    payload = {
        "model": model,
        "messages": list(messages),
        "temperature": float(temperature),
        "max_tokens": max_tokens,
    }
    serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def extract_retry_after_seconds(exc: Exception) -> float | None:
    """Extract Retry-After delay in seconds from an HTTP error response, if present."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None

    raw_value: str | None = None
    if hasattr(headers, "items"):
        for key, value in headers.items():
            if str(key).lower() == "retry-after":
                raw_value = str(value).strip()
                break

    if not raw_value:
        return None

    try:
        return max(0.0, float(raw_value))
    except ValueError:
        pass

    try:
        retry_dt = email.utils.parsedate_to_datetime(raw_value)
    except (TypeError, ValueError):
        return None

    if retry_dt.tzinfo is None:
        retry_dt = retry_dt.replace(tzinfo=timezone.utc)
    delta = (retry_dt - datetime.now(timezone.utc)).total_seconds()
    return max(0.0, delta)


def _is_retryable_error(exc: Exception) -> bool:
    if isinstance(
        exc,
        (
            groq.RateLimitError,
            groq.APIConnectionError,
            groq.APITimeoutError,
            groq.InternalServerError,
        ),
    ):
        return True
    if isinstance(exc, groq.APIStatusError):
        status_code = getattr(exc, "status_code", None)
        return status_code == 429 or (isinstance(status_code, int) and status_code >= 500)
    return False


def compute_backoff_seconds(
    attempt: int,
    retry_cfg: RetryConfig,
    exc: Exception,
    jitter_fn: Callable[[float, float], float] = random.uniform,
) -> float:
    """Use Retry-After header when present; otherwise exponential backoff with jitter."""
    retry_after = extract_retry_after_seconds(exc)
    if retry_after is not None:
        return retry_after

    base_delay = min(
        retry_cfg.max_backoff_seconds,
        retry_cfg.initial_backoff_seconds * (2**attempt),
    )
    jitter = jitter_fn(0.0, min(1.0, base_delay * 0.25))
    return min(retry_cfg.max_backoff_seconds, base_delay + max(0.0, jitter))


class GroqLLMClient:
    """Groq chat-completions wrapper with local disk caching and 429 retry logic."""

    def __init__(
        self,
        config: AppConfig,
        client: Any | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        jitter_fn: Callable[[float, float], float] = random.uniform,
    ) -> None:
        self._config = config
        self._client = client
        self._sleep_fn = sleep_fn
        self._jitter_fn = jitter_fn
        self._cache_dir = Path(config.paths.cache_dir)
        self.cache_hits = 0
        self.cache_misses = 0

    def _get_client(self) -> Any:
        if self._client is None:
            api_key = get_groq_api_key()
            # Disable SDK-level retries so this wrapper controls Retry-After and backoff.
            self._client = groq.Groq(api_key=api_key, max_retries=0)
        return self._client

    def _read_cache(self, cache_key: str) -> dict[str, Any] | None:
        cache_file = self._cache_dir / f"{cache_key}.json"
        if not cache_file.exists():
            return None
        try:
            with cache_file.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict) or "text" not in data:
                return None
            return data
        except (OSError, json.JSONDecodeError):
            return None

    def _write_cache(self, cache_key: str, payload: dict[str, Any]) -> None:
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = self._cache_dir / f"{cache_key}.json"
        with cache_file.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    def chat(
        self,
        messages: Sequence[dict[str, Any]],
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = 1024,
        use_cache: bool = True,
    ) -> LLMResponse:
        """Send a chat completion request with optional disk cache and 429 retries."""
        target_model = model or self._config.models.rag_model
        cache_key = compute_cache_key(
            model=target_model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        if use_cache:
            start_cache = time.perf_counter()
            cached_data = self._read_cache(cache_key)
            if cached_data is not None:
                self.cache_hits += 1
                return LLMResponse(
                    text=str(cached_data["text"]),
                    model=str(cached_data.get("model", target_model)),
                    prompt_tokens=int(cached_data.get("prompt_tokens", 0)),
                    completion_tokens=int(cached_data.get("completion_tokens", 0)),
                    total_tokens=int(cached_data.get("total_tokens", 0)),
                    latency_seconds=time.perf_counter() - start_cache,
                    cached=True,
                )
        self.cache_misses += 1
        client = self._get_client()
        retry_cfg = self._config.retry
        last_exc: Exception | None = None

        for attempt in range(retry_cfg.max_retries + 1):
            try:
                start = time.perf_counter()
                request_kwargs: dict[str, Any] = {
                    "model": target_model,
                    "messages": list(messages),
                    "temperature": temperature,
                }
                if max_tokens is not None:
                    request_kwargs["max_tokens"] = max_tokens

                raw_resp = client.chat.completions.create(**request_kwargs)
                elapsed = time.perf_counter() - start

                text = raw_resp.choices[0].message.content or ""
                usage = getattr(raw_resp, "usage", None)
                prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
                completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
                total_tokens = int(
                    getattr(usage, "total_tokens", prompt_tokens + completion_tokens) or 0
                )

                if use_cache:
                    self._write_cache(
                        cache_key,
                        {
                            "cache_key": cache_key,
                            "model": target_model,
                            "temperature": float(temperature),
                            "max_tokens": max_tokens,
                            "text": text,
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": total_tokens,
                        },
                    )

                return LLMResponse(
                    text=text,
                    model=target_model,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                    latency_seconds=elapsed,
                    cached=False,
                )
            except Exception as exc:
                last_exc = exc
                if not _is_retryable_error(exc) or attempt >= retry_cfg.max_retries:
                    raise
                delay = compute_backoff_seconds(
                    attempt=attempt,
                    retry_cfg=retry_cfg,
                    exc=exc,
                    jitter_fn=self._jitter_fn,
                )
                self._sleep_fn(delay)

        assert last_exc is not None
        raise last_exc
