"""Local LLM backend.

Both vLLM (`vllm serve ...`) and llama.cpp (`llama-server ...`) expose an
OpenAI-compatible `/v1/chat/completions` endpoint, so one thin client covers
both. Switching backends is just a change of LLM_BASE_URL / LLM_MODEL in .env.

Public API used by the rest of the project:
    generate(messages, temperature=0.3, max_tokens=1024) -> str
    generate_json(messages, ...) -> dict | list   (robust JSON extraction + 1 retry)
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from dotenv import load_dotenv

load_dotenv()


class LLMError(RuntimeError):
    pass


class ChatBackend(Protocol):
    name: str

    def generate(self, messages: list[dict], temperature: float = 0.3,
                 max_tokens: int = 1024) -> str: ...


@dataclass
class OpenAICompatibleBackend:
    """Works with vLLM, llama.cpp server, Ollama, LM Studio (any /v1 server)."""

    base_url: str = field(default_factory=lambda: os.getenv("LLM_BASE_URL", "http://localhost:8000/v1"))
    model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "Qwen/Qwen2.5-7B-Instruct"))
    api_key: str = field(default_factory=lambda: os.getenv("LLM_API_KEY", "not-needed"))
    timeout: float = field(default_factory=lambda: float(os.getenv("LLM_TIMEOUT", "300")))
    name: str = field(default_factory=lambda: os.getenv("LLM_BACKEND", "vllm"))
    # simple running stats for /status and the latency report
    calls: int = 0
    total_seconds: float = 0.0
    total_completion_tokens: int = 0

    def __post_init__(self):
        from openai import OpenAI  # imported lazily so tests don't need a server

        self._client = OpenAI(base_url=self.base_url, api_key=self.api_key,
                              timeout=self.timeout, max_retries=1)

    def generate(self, messages: list[dict], temperature: float = 0.3,
                 max_tokens: int = 1024) -> str:
        t0 = time.perf_counter()
        try:
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except Exception as e:  # connection refused, timeout, 4xx/5xx
            raise LLMError(f"LLM backend '{self.name}' at {self.base_url} failed: {e}") from e
        dt = time.perf_counter() - t0
        self.calls += 1
        self.total_seconds += dt
        if resp.usage:
            self.total_completion_tokens += resp.usage.completion_tokens or 0
        text = resp.choices[0].message.content or ""
        return strip_think(text)

    def health(self) -> bool:
        try:
            self._client.models.list()
            return True
        except Exception:
            return False


def strip_think(text: str) -> str:
    """Remove <think>...</think> blocks emitted by reasoning models (Qwen3, R1)."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


_JSON_BLOCK = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def extract_json(text: str) -> Any:
    """Pull the first JSON object/array out of a model answer."""
    candidates = [m.group(1) for m in _JSON_BLOCK.finditer(text)] + [text]
    for cand in candidates:
        cand = cand.strip()
        for opener, closer in (("{", "}"), ("[", "]")):
            start = cand.find(opener)
            end = cand.rfind(closer)
            if start != -1 and end > start:
                chunk = cand[start:end + 1]
                try:
                    return json.loads(chunk)
                except json.JSONDecodeError:
                    # common small-model slip: trailing commas
                    try:
                        return json.loads(re.sub(r",\s*([}\]])", r"\1", chunk))
                    except json.JSONDecodeError:
                        continue
    raise ValueError("no valid JSON found in model output")


_backend: ChatBackend | None = None


def get_backend() -> ChatBackend:
    global _backend
    if _backend is None:
        _backend = OpenAICompatibleBackend()
    return _backend


def set_backend(backend: ChatBackend) -> None:
    """Swap the backend (used by tests and by the benchmark script)."""
    global _backend
    _backend = backend


def generate(messages: list[dict], temperature: float = 0.3, max_tokens: int = 1024) -> str:
    return get_backend().generate(messages, temperature=temperature, max_tokens=max_tokens)


def generate_json(messages: list[dict], temperature: float = 0.2, max_tokens: int = 1500) -> Any:
    """Ask for JSON; on parse failure, show the model its output and retry once."""
    out = generate(messages, temperature=temperature, max_tokens=max_tokens)
    try:
        return extract_json(out)
    except ValueError:
        repair = messages + [
            {"role": "assistant", "content": out},
            {"role": "user", "content": "That was not valid JSON. Reply again with ONLY the valid JSON, no prose."},
        ]
        out2 = generate(repair, temperature=0.0, max_tokens=max_tokens)
        return extract_json(out2)
