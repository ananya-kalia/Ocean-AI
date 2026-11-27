"""LLM access layer.

Design goals (small, imperfect local models):
  * every structured call is schema-constrained (Ollama `format=<json schema>`) AND
    validated with pydantic, with a bounded repair loop - we never trust raw output;
  * every call is cached on disk (sqlite) keyed by model+messages+params so runs are
    reproducible and re-runs are cheap;
  * every call is metered (tokens, latency, per stage) against a run Budget so the
    pipeline can stop early when an iteration stops paying for itself.

Backends: `ollama` (default, local) and `openai` (any OpenAI-compatible server, e.g. a
hosted open model) - selected via env vars, see `config.py`.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Type, TypeVar

import numpy as np
import requests
from pydantic import BaseModel, ValidationError

from .config import Settings

T = TypeVar("T", bound=BaseModel)


class BudgetExceeded(RuntimeError):
    pass


class LLMError(RuntimeError):
    pass


@dataclass
class Budget:
    """Token / latency budget for one factory run."""

    max_tokens: int = 2_000_000
    max_seconds: float = 4 * 3600
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    calls: int = 0
    cached_calls: int = 0
    replayed_seconds: float = 0.0  # original compute time of calls served from the cache
    by_stage: dict[str, dict[str, float]] = field(default_factory=dict)
    _stage: str = "misc"
    _started: float = field(default_factory=time.time)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def wall_seconds(self) -> float:
        return time.time() - self._started

    @contextmanager
    def stage(self, name: str):
        prev, self._stage = self._stage, name
        try:
            yield
        finally:
            self._stage = prev

    def record(self, prompt_toks: int, completion_toks: int, secs: float, cached: bool) -> None:
        s = self.by_stage.setdefault(
            self._stage, {"calls": 0, "cached": 0, "prompt_tokens": 0, "completion_tokens": 0, "seconds": 0.0}
        )
        s["calls"] += 1
        self.calls += 1
        if cached:
            s["cached"] += 1
            self.cached_calls += 1
            return
        self.prompt_tokens += prompt_toks
        self.completion_tokens += completion_toks
        self.seconds += secs
        s["prompt_tokens"] += prompt_toks
        s["completion_tokens"] += completion_toks
        s["seconds"] = round(s["seconds"] + secs, 2)

    def remaining_fraction(self) -> float:
        tok = 1 - self.total_tokens / max(1, self.max_tokens)
        sec = 1 - self.wall_seconds / max(1.0, self.max_seconds)
        return max(0.0, min(tok, sec))

    def check(self) -> None:
        if self.total_tokens > self.max_tokens:
            raise BudgetExceeded(f"token budget exhausted ({self.total_tokens}/{self.max_tokens})")
        if self.wall_seconds > self.max_seconds:
            raise BudgetExceeded(f"time budget exhausted ({self.wall_seconds:.0f}s/{self.max_seconds:.0f}s)")

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_tokens": self.max_tokens,
            "max_seconds": self.max_seconds,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "llm_seconds": round(self.seconds, 1),
            "wall_seconds": round(self.wall_seconds, 1),
            "calls": self.calls,
            "cached_calls": self.cached_calls,
            "replayed_llm_seconds": round(self.replayed_seconds, 1),
            "by_stage": self.by_stage,
        }


class _Cache:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT)")
        self._db.commit()

    def get(self, key: str) -> Any | None:
        with self._lock:
            row = self._db.execute("SELECT v FROM kv WHERE k=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, value: Any) -> None:
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO kv VALUES (?, ?)", (key, json.dumps(value)))
            self._db.commit()


_CACHES: dict[str, _Cache] = {}


def _cache_for(settings: Settings) -> _Cache | None:
    if not settings.cache:
        return None
    key = str(settings.cache_path)
    if key not in _CACHES:
        _CACHES[key] = _Cache(settings.cache_path)
    return _CACHES[key]


def _extract_json(text: str) -> Any:
    """Best-effort JSON extraction for models that wrap output in prose/fences."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        try:
            return json.loads(fence.group(1))
        except json.JSONDecodeError:
            pass
    for open_c, close_c in (("{", "}"), ("[", "]")):
        start, end = text.find(open_c), text.rfind(close_c)
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise LLMError(f"no JSON found in model output: {text[:200]!r}")


class LLM:
    """A role-bound model handle (e.g. the 'factory' model or the 'judge' model)."""

    def __init__(self, settings: Settings, model: str, budget: Budget | None = None, role: str = "factory"):
        self.s = settings
        self.model = model
        self.budget = budget or Budget()
        self.role = role
        self._cache = _cache_for(settings)
        self.cache_hits = 0  # per-handle counters let the runtime tell fresh answers from cache replays
        self.fresh_calls = 0

    # ------------------------------------------------------------------ raw chat
    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        schema: dict | None = None,
        temperature: float = 0.0,
        max_tokens: int = 700,
        seed: int = 7,
        num_ctx: int | None = None,
    ) -> str:
        num_ctx = num_ctx or self.s.num_ctx
        payload_key = json.dumps(
            {
                "b": self.s.backend,
                "m": self.model,
                "msgs": messages,
                "schema": schema,
                "t": temperature,
                "mt": max_tokens,
                "seed": seed,
                "ctx": num_ctx,
            },
            sort_keys=True,
        )
        key = hashlib.sha256(payload_key.encode()).hexdigest()
        if self._cache is not None:
            hit = self._cache.get(key)
            if hit is not None:
                self.budget.record(0, 0, 0.0, cached=True)
                self.budget.replayed_seconds += float(hit.get("secs", 0.0))
                self.cache_hits += 1
                return hit["text"]

        self.budget.check()
        t0 = time.time()
        if self.s.backend == "ollama":
            text, ptoks, ctoks = self._ollama_chat(messages, schema, temperature, max_tokens, seed, num_ctx)
        else:
            text, ptoks, ctoks = self._openai_chat(messages, schema, temperature, max_tokens, seed)
        secs = time.time() - t0
        self.budget.record(ptoks, ctoks, secs, cached=False)
        self.fresh_calls += 1
        if self._cache is not None:
            self._cache.put(key, {"text": text, "secs": round(secs, 2), "p": ptoks, "c": ctoks})
        return text

    def _ollama_chat(self, messages, schema, temperature, max_tokens, seed, num_ctx):
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "keep_alive": "30m",
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "seed": seed,
                "num_ctx": num_ctx,
            },
        }
        if schema is not None:
            body["format"] = schema
        last_err: Exception | None = None
        for attempt in range(3):
            try:
                r = requests.post(f"{self.s.ollama_url}/api/chat", json=body, timeout=self.s.request_timeout)
                r.raise_for_status()
                data = r.json()
                return (
                    data["message"]["content"],
                    int(data.get("prompt_eval_count", 0)),
                    int(data.get("eval_count", 0)),
                )
            except (requests.RequestException, KeyError, ValueError) as e:  # pragma: no cover - network
                last_err = e
                time.sleep(2 * (attempt + 1))
        raise LLMError(f"ollama call failed after retries: {last_err}")

    def _openai_chat(self, messages, schema, temperature, max_tokens, seed):  # pragma: no cover - optional
        msgs = list(messages)
        body: dict[str, Any] = {
            "model": self.model,
            "messages": msgs,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "seed": seed,
        }
        if schema is not None:
            body["response_format"] = {"type": "json_object"}
            msgs[-1] = {
                "role": msgs[-1]["role"],
                "content": msgs[-1]["content"] + "\n\nReturn ONLY JSON matching this schema:\n" + json.dumps(schema),
            }
        headers = {"Authorization": f"Bearer {self.s.openai_api_key}"}
        last_err: Exception | None = None
        for attempt in range(4):
            try:
                r = requests.post(
                    f"{self.s.openai_base_url}/chat/completions", json=body, headers=headers, timeout=self.s.request_timeout
                )
                if r.status_code == 429:
                    time.sleep(5 * (attempt + 1))
                    continue
                r.raise_for_status()
                data = r.json()
                usage = data.get("usage", {})
                return (
                    data["choices"][0]["message"]["content"],
                    int(usage.get("prompt_tokens", 0)),
                    int(usage.get("completion_tokens", 0)),
                )
            except (requests.RequestException, KeyError, ValueError) as e:
                last_err = e
                time.sleep(2 * (attempt + 1))
        raise LLMError(f"openai-compatible call failed after retries: {last_err}")

    # ---------------------------------------------------------- structured calls
    def structured(
        self,
        messages: list[dict[str, str]],
        model_cls: Type[T],
        *,
        temperature: float = 0.0,
        max_tokens: int = 900,
        retries: int = 2,
        seed: int = 7,
    ) -> T:
        """Schema-constrained call + pydantic validation + repair loop."""
        schema = model_cls.model_json_schema()
        msgs = list(messages)
        err: Exception | None = None
        for attempt in range(retries + 1):
            text = self.chat(msgs, schema=schema, temperature=temperature, max_tokens=max_tokens, seed=seed + attempt)
            try:
                return model_cls.model_validate(_extract_json(text))
            except (LLMError, ValidationError) as e:
                err = e
                msgs = list(messages) + [
                    {"role": "assistant", "content": text[:2000]},
                    {
                        "role": "user",
                        "content": "That output was invalid: "
                        + str(e)[:500]
                        + "\nReturn corrected JSON only, matching the schema exactly.",
                    },
                ]
        raise LLMError(f"structured output failed for {model_cls.__name__}: {err}")

    # ---------------------------------------------------------------- embeddings
    def embed(self, texts: list[str]) -> np.ndarray:
        """Embeddings via Ollama (cached per text)."""
        out: list[list[float] | None] = [None] * len(texts)
        todo: list[int] = []
        keys = [hashlib.sha256(f"emb|{self.s.embed_model}|{t}".encode()).hexdigest() for t in texts]
        for i, k in enumerate(keys):
            hit = self._cache.get(k) if self._cache else None
            if hit is not None:
                out[i] = hit
            else:
                todo.append(i)
        for start in range(0, len(todo), 32):
            idx = todo[start : start + 32]
            batch = [texts[i][:6000] for i in idx]
            r = requests.post(
                f"{self.s.ollama_url}/api/embed",
                json={"model": self.s.embed_model, "input": batch, "keep_alive": "30m"},
                timeout=self.s.request_timeout,
            )
            r.raise_for_status()
            vecs = r.json()["embeddings"]
            for i, v in zip(idx, vecs):
                out[i] = v
                if self._cache:
                    self._cache.put(keys[i], v)
        arr = np.array(out, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.maximum(norms, 1e-8)


def embeddings_available(settings: Settings) -> bool:
    if settings.backend != "ollama" or not settings.embed_model:
        return False
    try:
        r = requests.post(
            f"{settings.ollama_url}/api/embed", json={"model": settings.embed_model, "input": ["ping"]}, timeout=60
        )
        return r.ok
    except requests.RequestException:
        return False
