"""Runtime settings, all overridable by environment variables (FORGE_*)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def portable_path(p: str | Path) -> str:
    """Store paths relative to the repo root when possible so committed artefacts run anywhere."""
    p = Path(p).resolve()
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)


def resolve_path(p: str | Path) -> Path:
    p = Path(p)
    if p.is_absolute() or p.exists():
        return p
    return ROOT / p


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass
class Settings:
    backend: str = field(default_factory=lambda: _env("FORGE_BACKEND", "ollama"))  # ollama | openai
    ollama_url: str = field(default_factory=lambda: _env("OLLAMA_URL", "http://127.0.0.1:11434"))
    openai_base_url: str = field(default_factory=lambda: _env("FORGE_OPENAI_BASE_URL", ""))
    openai_api_key: str = field(default_factory=lambda: _env("FORGE_OPENAI_API_KEY", ""))

    # Factory + agent model, and a judge from a *different model family* (self-preference defence).
    model: str = field(default_factory=lambda: _env("FORGE_MODEL", "qwen2.5:3b"))
    judge_model: str = field(default_factory=lambda: _env("FORGE_JUDGE_MODEL", "llama3.2:3b"))
    embed_model: str = field(default_factory=lambda: _env("FORGE_EMBED_MODEL", "nomic-embed-text"))

    num_ctx: int = field(default_factory=lambda: int(_env("FORGE_NUM_CTX", "6144")))
    request_timeout: int = field(default_factory=lambda: int(_env("FORGE_TIMEOUT", "900")))
    cache: bool = field(default_factory=lambda: _env("FORGE_CACHE", "1") == "1")
    cache_path: Path = field(default_factory=lambda: Path(_env("FORGE_CACHE_PATH", str(ROOT / ".cache" / "llm.sqlite"))))
    seed: int = field(default_factory=lambda: int(_env("FORGE_SEED", "7")))

    # Run budget (stretch goal: budget enforcement).
    max_tokens: int = field(default_factory=lambda: int(_env("FORGE_MAX_TOKENS", "3000000")))
    max_minutes: float = field(default_factory=lambda: float(_env("FORGE_MAX_MINUTES", "300")))
    max_iterations: int = 3
    # an optimisation iteration must improve dev pass-rate by at least this much to be worth another
    min_gain: float = field(default_factory=lambda: float(_env("FORGE_MIN_GAIN", "0.03")))

    # Eval-set shape
    target_cases: int = field(default_factory=lambda: int(_env("FORGE_TARGET_CASES", "28")))
    holdout_fraction: float = 0.3
    tournament: bool = field(default_factory=lambda: _env("FORGE_TOURNAMENT", "1") == "1")
