"""Headless Agent Fleet Auto-Tiering, Local Fallback & Circuit-Breaker Shim (Phase 3).

Provides `body connect headless`: a drop-in tiering preset, executable wrapper
shims (`wbc-codex-exec`, `wbc-claude-p`, `wbc-grok`), and runtime router for
headless `codex exec`, `claude -p`, and `grok` worker queues:

1. **Auto-Tiering**: Routes small / routine / non-sensitive jobs (docs, writeups,
   tests, lint, PR summaries, triage) to fast cloud tiers (`gpt-6-luna`, `haiku`,
   `grok-4-fast`) or local Ollama/MLX (`qwen2.5-14b-64k` / `qwen2.5-coder:14b`)
   while stripping `xhigh` reasoning effort on headless runs.
2. **Hard Circuit-Breaker Backoff**: Tracks consecutive HTTP 429 / out-of-credits /
   quota failures per provider in an atomic `0o600` state file. After `N` failures
   (default `3`), opens the breaker with exponential backoff (`60s -> 120s -> ...
   -> 3600s`) and either falls back to local Ollama/MLX or fails fast (`EX_TEMPFAIL`
   = 75) so background queues never hammer dead quotas.
3. **Zero-Yield Pre-Flight Guard**: Refuses empty/whitespace prompts before
   invoking any cloud CLI.
4. **Reversible Preset & Shims**: Writes `~/.whole_body_compute/headless_tiering.json`
   (with `.bak-YYYYMMDD-HHMMSS` backups) and `~/.whole_body_compute/bin/wbc-*`
   wrapper scripts. Never reads or mutates OAuth/auth/credential files.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from whole_body_compute.integrations.hermes_connect import (
    _probe_openai_models,
    _write_text_atomic_0600,
    find_latest_backup,
)
from whole_body_compute.integrations.pilot_agents_connect import (
    DEFAULT_MLX_BASE_URL,
    DEFAULT_OLLAMA_BASE_URL,
    _has_symlink_in_chain,
    create_timestamped_backup,
)

SUPPORTED_RUNNERS: tuple[str, ...] = ("codex", "claude", "grok")

DEFAULT_FAST_MODELS: dict[str, str] = {
    "codex": "gpt-6-luna",
    "claude": "haiku",
    "grok": "grok-4-fast",
}

DEFAULT_FLAGSHIP_MODELS: dict[str, str] = {
    "codex": "gpt-6.2-sol",
    "claude": "sonnet",
    "grok": "grok-4.7",
}

PREFERRED_LOCAL_MODELS: tuple[str, ...] = (
    "qwen2.5-14b-64k",
    "qwen2.5-coder:14b",
    "qwen2.5:14b",
    "body-coder-mlx",
    "qwen2.5-coder:7b",
)

DEFAULT_LOCAL_FALLBACK_MODEL = "qwen2.5-coder:14b"

DEFAULT_FAILURE_THRESHOLD = 3
DEFAULT_BASE_COOLDOWN_S = 60.0
DEFAULT_MAX_COOLDOWN_S = 3600.0
DEFAULT_SMALL_PROMPT_MAX_CHARS = 4000
DEFAULT_SMALL_DIFF_MAX_LINES = 250

EX_TEMPFAIL = 75

ROUTINE_JOB_CLASSES: frozenset[str] = frozenset(
    {
        "docs",
        "doc",
        "writeup",
        "session-writeup",
        "summary",
        "pr-summary",
        "pr_summary",
        "changelog",
        "tests",
        "test",
        "lint",
        "format",
        "triage",
        "classify",
        "pr-gate",
        "pr_gate",
        "routine",
        "small",
    }
)

COMPLEX_OR_SENSITIVE_JOB_CLASSES: frozenset[str] = frozenset(
    {
        "security",
        "auth",
        "architecture",
        "migration",
        "incident",
        "production",
        "billing",
        "crypto",
        "complex",
        "flagship",
    }
)

_SENSITIVE_PROMPT_RE = re.compile(
    r"\b(secret|credential|api[_\s-]?key|private[_\s-]?key|oauth|token[_\s-]?rotation|"
    r"pii|hipaa|pci|ssn|password|prod(?:uction)?[_\s-]?db|payment|stripe[_\s-]?webhook|"
    r"security[_\s-]?audit|cve-\d{4}-\d+)\b",
    re.IGNORECASE,
)

_COMPLEX_PROMPT_RE = re.compile(
    r"\b(architect(?:ure)?|database\s+migration|distributed\s+consensus|"
    r"zero[- ]downtime\s+migration|incident\s+postmortem|root\s+cause\s+analysis|"
    r"rewrite\s+core)\b",
    re.IGNORECASE,
)

_ROUTINE_PROMPT_RE = re.compile(
    r"\b(writeup|session\s+summary|summarize|changelog|readme|docstring|docs?\b|"
    r"unit\s+test|pytest|ruff|lint|format|typo|commit\s+message|pr\s+description|"
    r"release\s+notes|triage)\b",
    re.IGNORECASE,
)

_QUOTA_ERROR_RE = re.compile(
    r"(\bhttp\s*429\b|\bstatus[:\s=]+429\b|\berror\s*429\b|\b429\s+too\s+many\s+requests\b|"
    r"too\s+many\s+requests|rate[_\s-]?limit(?:ed|_exceeded)?|"
    r"out\s+of\s+credits?|insufficient[_\s-]?quota|quota[_\s-]?exceeded|"
    r"credit\s+balance\s+is\s+too\s+low|billing\s+hard\s+limit|"
    r"spending\s+limit\s+reached|overloaded_error|usage\s+limit\s+reached)",
    re.IGNORECASE,
)

SHIM_NAMES: dict[str, str] = {
    "codex": "wbc-codex-exec",
    "claude": "wbc-claude-p",
    "grok": "wbc-grok",
}

PRESET_SCHEMA_VERSION = 1


def _resolve_home(home_dir: Path | str | None = None) -> Path:
    return Path(home_dir).expanduser() if home_dir is not None else Path.home()


def _wbc_dir(home_dir: Path | str | None = None) -> Path:
    return _resolve_home(home_dir) / ".whole_body_compute"


def preset_path_for(home_dir: Path | str | None = None) -> Path:
    return _wbc_dir(home_dir) / "headless_tiering.json"


def breaker_state_path_for(home_dir: Path | str | None = None) -> Path:
    env_override = os.environ.get("WBC_HEADLESS_BREAKER_STATE", "").strip()
    if env_override and home_dir is None:
        return Path(env_override).expanduser()
    return _wbc_dir(home_dir) / "run" / "headless_circuit_breaker.json"


def shim_bin_dir_for(home_dir: Path | str | None = None) -> Path:
    return _wbc_dir(home_dir) / "bin"


def is_quota_or_rate_limit_error(text: str | None) -> bool:
    """Return True when CLI output indicates HTTP 429, rate-limit, or out-of-credits."""
    if not text:
        return False
    return bool(_QUOTA_ERROR_RE.search(text))


def detect_headless_local_backend(
    *,
    local_base_url: str | None = None,
    local_model: str | None = None,
    probe_network: bool = True,
    probe_timeout: float = 0.6,
) -> dict[str, Any]:
    """Probe Ollama (`:11434/v1`) and MLX (`:9379/v1`) for a local fallback model.

    Prefers `qwen2.5-14b-64k` / `qwen2.5-coder:14b` when present on Ollama, or
    `body-coder-mlx` on `:9379/v1`.
    """
    clean_url = local_base_url.strip() if isinstance(local_base_url, str) and local_base_url.strip() else None
    clean_model = local_model.strip() if isinstance(local_model, str) and local_model.strip() else None

    def _backend_name(url: str) -> str:
        if ":11434" in url:
            return "ollama"
        if ":9379" in url:
            return "mlx"
        return "custom"

    def _pick_model(models: list[str]) -> str:
        if clean_model:
            return clean_model
        lower_map = {m.lower(): m for m in models}
        for pref in PREFERRED_LOCAL_MODELS:
            if pref.lower() in lower_map:
                return lower_map[pref.lower()]
        for pref in ("qwen2.5-14b", "qwen2.5-coder", "qwen2.5", "qwen"):
            for m in models:
                if pref in m.lower():
                    return m
        return models[0] if models else DEFAULT_LOCAL_FALLBACK_MODEL

    if clean_url and clean_model and not probe_network:
        return {
            "available": True,
            "backend": _backend_name(clean_url),
            "base_url": clean_url,
            "model": clean_model,
            "models": [clean_model],
        }

    candidates = [clean_url] if clean_url else [DEFAULT_OLLAMA_BASE_URL, DEFAULT_MLX_BASE_URL]
    if probe_network:
        for url in candidates:
            models = _probe_openai_models(url, timeout=probe_timeout)
            if models is not None:
                return {
                    "available": True,
                    "backend": _backend_name(url),
                    "base_url": url,
                    "model": _pick_model(models),
                    "models": models,
                }

    fallback_url = clean_url or DEFAULT_OLLAMA_BASE_URL
    return {
        "available": False,
        "backend": _backend_name(fallback_url),
        "base_url": fallback_url,
        "model": clean_model or DEFAULT_LOCAL_FALLBACK_MODEL,
        "models": [],
    }


class HeadlessCircuitBreaker:
    """Persistent per-provider circuit breaker with exponential backoff on 429/out-of-credits."""

    def __init__(
        self,
        state_path: Path | str,
        *,
        failure_threshold: int = DEFAULT_FAILURE_THRESHOLD,
        base_cooldown_s: float = DEFAULT_BASE_COOLDOWN_S,
        max_cooldown_s: float = DEFAULT_MAX_COOLDOWN_S,
    ) -> None:
        self.state_path = Path(state_path).expanduser()
        self.failure_threshold = max(1, int(failure_threshold))
        self.base_cooldown_s = max(1.0, float(base_cooldown_s))
        self.max_cooldown_s = max(self.base_cooldown_s, float(max_cooldown_s))

    def _load(self) -> dict[str, Any]:
        if not self.state_path.is_file():
            return {"schema_version": 1, "providers": {}}
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("providers"), dict):
                return data
        except (OSError, json.JSONDecodeError):
            pass
        return {"schema_version": 1, "providers": {}}

    def _save(self, data: dict[str, Any]) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        _write_text_atomic_0600(self.state_path, json.dumps(data, indent=2) + "\n")

    @contextmanager
    def _locked(self) -> Iterator[None]:
        """Serialize read-modify-write breaker mutations across concurrent workers."""
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.state_path.with_suffix(".lock")
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            os.chmod(fd, 0o600)
            fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def _default_entry(self) -> dict[str, Any]:
        return {
            "state": "closed",
            "consecutive_failures": 0,
            "total_quota_failures": 0,
            "opened_at": 0.0,
            "cooldown_until": 0.0,
            "backoff_seconds": self.base_cooldown_s,
            "last_error": "",
            "updated_at": 0.0,
        }

    def check(self, provider: str, *, now: float | None = None) -> dict[str, Any]:
        """Check whether `provider` is allowed (`closed`/`half_open`) or blocked (`open`)."""
        ts = time.time() if now is None else float(now)
        data = self._load()
        entry = dict(self._default_entry())
        raw = data.get("providers", {}).get(provider)
        if isinstance(raw, dict):
            entry.update(raw)

        state = str(entry.get("state") or "closed")
        cooldown_until = float(entry.get("cooldown_until") or 0.0)
        remaining = max(0.0, cooldown_until - ts)

        if state == "open" and remaining > 0.0:
            return {
                "provider": provider,
                "allowed": False,
                "state": "open",
                "cooldown_remaining_s": round(remaining, 1),
                "consecutive_failures": int(entry.get("consecutive_failures") or 0),
                "total_quota_failures": int(entry.get("total_quota_failures") or 0),
                "backoff_seconds": float(entry.get("backoff_seconds") or self.base_cooldown_s),
                "last_error": str(entry.get("last_error") or ""),
            }

        if state == "open" and remaining <= 0.0:
            state = "half_open"

        return {
            "provider": provider,
            "allowed": True,
            "state": state,
            "cooldown_remaining_s": 0.0,
            "consecutive_failures": int(entry.get("consecutive_failures") or 0),
            "total_quota_failures": int(entry.get("total_quota_failures") or 0),
            "backoff_seconds": float(entry.get("backoff_seconds") or self.base_cooldown_s),
            "last_error": str(entry.get("last_error") or ""),
        }

    def record_failure(
        self,
        provider: str,
        error_excerpt: str = "",
        *,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Record a 429/out-of-credits failure and open/extend backoff when threshold is hit."""
        ts = time.time() if now is None else float(now)
        with self._locked():
            data = self._load()
            providers = data.setdefault("providers", {})
            entry = dict(self._default_entry())
            if isinstance(providers.get(provider), dict):
                entry.update(providers[provider])

            prev_state = str(entry.get("state") or "closed")
            consec = int(entry.get("consecutive_failures") or 0) + 1
            total = int(entry.get("total_quota_failures") or 0) + 1
            prev_backoff = float(entry.get("backoff_seconds") or self.base_cooldown_s)

            if consec >= self.failure_threshold or prev_state in ("open", "half_open"):
                if prev_state in ("open", "half_open") or consec > self.failure_threshold:
                    next_backoff = min(self.max_cooldown_s, max(self.base_cooldown_s, prev_backoff * 2.0))
                else:
                    next_backoff = self.base_cooldown_s
                entry["state"] = "open"
                entry["opened_at"] = ts
                entry["backoff_seconds"] = next_backoff
                entry["cooldown_until"] = ts + next_backoff
            else:
                entry["state"] = "closed"

            entry["consecutive_failures"] = consec
            entry["total_quota_failures"] = total
            entry["last_error"] = " ".join(str(error_excerpt or "").split())[:200]
            entry["updated_at"] = ts
            providers[provider] = entry
            self._save(data)
        return self.check(provider, now=ts)

    def record_success(self, provider: str, *, now: float | None = None) -> dict[str, Any]:
        """Reset consecutive failures and close the circuit after a healthy response."""
        ts = time.time() if now is None else float(now)
        with self._locked():
            data = self._load()
            providers = data.setdefault("providers", {})
            entry = dict(self._default_entry())
            if isinstance(providers.get(provider), dict):
                entry.update(providers[provider])

            entry["state"] = "closed"
            entry["consecutive_failures"] = 0
            entry["opened_at"] = 0.0
            entry["cooldown_until"] = 0.0
            entry["backoff_seconds"] = self.base_cooldown_s
            entry["last_error"] = ""
            entry["updated_at"] = ts
            providers[provider] = entry
            self._save(data)
        return self.check(provider, now=ts)

    def reset(self, provider: str | None = None) -> dict[str, Any]:
        """Reset breaker state for a single provider or all providers."""
        with self._locked():
            data = self._load()
            providers = data.setdefault("providers", {})
            if provider is None:
                data["providers"] = {}
            else:
                providers.pop(provider, None)
            self._save(data)
        return self.snapshot()

    def snapshot(self, *, now: float | None = None) -> dict[str, dict[str, Any]]:
        """Return live breaker status for all supported runners."""
        return {r: self.check(r, now=now) for r in SUPPORTED_RUNNERS}


def build_default_preset(
    *,
    local_backend: dict[str, Any],
    home_dir: Path | str | None = None,
    prefer_local: bool = True,
    fast_models: dict[str, str] | None = None,
    flagship_models: dict[str, str] | None = None,
    failure_threshold: int = DEFAULT_FAILURE_THRESHOLD,
    base_cooldown_s: float = DEFAULT_BASE_COOLDOWN_S,
    max_cooldown_s: float = DEFAULT_MAX_COOLDOWN_S,
) -> dict[str, Any]:
    """Build the canonical `headless_tiering.json` preset dictionary."""
    fast = dict(DEFAULT_FAST_MODELS)
    if fast_models:
        for k, v in fast_models.items():
            if k in fast and isinstance(v, str) and v.strip():
                fast[k] = v.strip()

    flagship = dict(DEFAULT_FLAGSHIP_MODELS)
    if flagship_models:
        for k, v in flagship_models.items():
            if k in flagship and isinstance(v, str) and v.strip():
                flagship[k] = v.strip()

    return {
        "schema_version": PRESET_SCHEMA_VERSION,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "routing": {
            "prefer_local_for_routine": bool(prefer_local),
            "small_prompt_max_chars": DEFAULT_SMALL_PROMPT_MAX_CHARS,
            "small_diff_max_lines": DEFAULT_SMALL_DIFF_MAX_LINES,
            "strip_xhigh_on_headless": True,
            "guard_zero_yield_empty_prompt": True,
            "routine_job_classes": sorted(ROUTINE_JOB_CLASSES),
        },
        "local_backend": {
            "backend": str(local_backend.get("backend") or "ollama"),
            "base_url": str(local_backend.get("base_url") or DEFAULT_OLLAMA_BASE_URL),
            "model": str(local_backend.get("model") or DEFAULT_LOCAL_FALLBACK_MODEL),
            "available": bool(local_backend.get("available", False)),
        },
        "circuit_breaker": {
            "failure_threshold": max(1, int(failure_threshold)),
            "base_cooldown_s": max(1.0, float(base_cooldown_s)),
            "max_cooldown_s": max(float(base_cooldown_s), float(max_cooldown_s)),
            "fallback_to_local_on_open": True,
            "state_path": str(breaker_state_path_for(home_dir)),
        },
        "runners": {
            runner: {
                "fast_model": fast[runner],
                "flagship_model": flagship[runner],
                "local_model": str(local_backend.get("model") or DEFAULT_LOCAL_FALLBACK_MODEL),
                "max_reasoning_effort": "medium" if runner == "codex" else None,
                "shim_name": SHIM_NAMES[runner],
            }
            for runner in SUPPORTED_RUNNERS
        },
    }


def load_headless_preset(home_dir: Path | str | None = None) -> dict[str, Any] | None:
    """Load `~/.whole_body_compute/headless_tiering.json` if present."""
    p = preset_path_for(home_dir)
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def classify_headless_job(
    *,
    runner: str,
    prompt: str = "",
    job_class: str | None = None,
    sensitive: bool = False,
    diff_lines: int = 0,
    preset: dict[str, Any] | None = None,
    local_available: bool | None = None,
    breaker_status: dict[str, Any] | None = None,
    force_tier: str | None = None,
) -> dict[str, Any]:
    """Decide target tier (`local`, `fast`, `flagship`, or `blocked`/`skipped`) for a headless job.

    Returns a structured routing decision with `action`, `tier`, `model`,
    `reasoning_effort`, `reason`, and `fallback_used`.
    """
    if runner not in SUPPORTED_RUNNERS:
        raise ValueError(f"Unsupported headless runner: {runner!r}")

    cfg = preset or build_default_preset(
        local_backend={
            "backend": "ollama",
            "base_url": DEFAULT_OLLAMA_BASE_URL,
            "model": DEFAULT_LOCAL_FALLBACK_MODEL,
            "available": bool(local_available),
        }
    )
    routing = cfg.get("routing") or {}
    runners_cfg = cfg.get("runners") or {}
    runner_cfg = runners_cfg.get(runner) or {}
    local_cfg = cfg.get("local_backend") or {}
    cb_cfg = cfg.get("circuit_breaker") or {}

    guard_empty = bool(routing.get("guard_zero_yield_empty_prompt", True))
    clean_prompt = str(prompt or "").strip()
    if guard_empty and not clean_prompt:
        return {
            "action": "skip",
            "runner": runner,
            "tier": "none",
            "model": "",
            "reasoning_effort": None,
            "reason": "zero_yield_empty_prompt",
            "fallback_used": False,
        }

    is_local_up = bool(local_cfg.get("available", False)) if local_available is None else bool(local_available)
    prefer_local = bool(routing.get("prefer_local_for_routine", True))
    max_chars = int(routing.get("small_prompt_max_chars", DEFAULT_SMALL_PROMPT_MAX_CHARS) or DEFAULT_SMALL_PROMPT_MAX_CHARS)
    max_diff = int(routing.get("small_diff_max_lines", DEFAULT_SMALL_DIFF_MAX_LINES) or DEFAULT_SMALL_DIFF_MAX_LINES)
    fallback_on_open = bool(cb_cfg.get("fallback_to_local_on_open", True))

    fast_model = str(runner_cfg.get("fast_model") or DEFAULT_FAST_MODELS[runner])
    flagship_model = str(runner_cfg.get("flagship_model") or DEFAULT_FLAGSHIP_MODELS[runner])
    local_model = str(runner_cfg.get("local_model") or local_cfg.get("model") or DEFAULT_LOCAL_FALLBACK_MODEL)
    local_base_url = str(local_cfg.get("base_url") or DEFAULT_OLLAMA_BASE_URL)

    # Determine sensitivity & complexity
    jc = str(job_class or "").strip().lower()
    detected_sensitive = bool(sensitive) or (jc in {"security", "auth", "billing", "crypto"}) or bool(_SENSITIVE_PROMPT_RE.search(clean_prompt))
    detected_complex = (
        jc in COMPLEX_OR_SENSITIVE_JOB_CLASSES
        or bool(_COMPLEX_PROMPT_RE.search(clean_prompt))
        or int(diff_lines or 0) > max_diff
        or len(clean_prompt) > max_chars
    )
    detected_routine = (
        jc in ROUTINE_JOB_CLASSES
        or (not detected_complex and (bool(_ROUTINE_PROMPT_RE.search(clean_prompt)) or len(clean_prompt) <= max_chars))
    )

    # Initial tier selection
    reason = "routine_small_job"
    if force_tier in ("local", "fast", "flagship"):
        tier = force_tier
        reason = f"forced_{force_tier}"
    elif detected_sensitive or detected_complex:
        tier = "flagship"
        reason = "sensitive_job" if detected_sensitive else "complex_or_large_job"
    elif detected_routine and not detected_sensitive:
        if prefer_local and is_local_up:
            tier = "local"
            reason = "routine_non_sensitive_local"
        else:
            tier = "fast"
            reason = "routine_non_sensitive_fast_cloud"
    else:
        tier = "fast"
        reason = "default_fast_cloud"

    # Circuit-breaker enforcement for cloud tiers
    cb_open = bool(breaker_status and not breaker_status.get("allowed", True))
    if tier in ("fast", "flagship") and cb_open:
        if fallback_on_open and is_local_up:
            return {
                "action": "run_local",
                "runner": runner,
                "tier": "local",
                "model": local_model,
                "local_base_url": local_base_url,
                "reasoning_effort": None,
                "reason": "circuit_breaker_open_local_fallback",
                "fallback_used": True,
                "cooldown_remaining_s": float(breaker_status.get("cooldown_remaining_s") or 0.0),
            }
        return {
            "action": "block",
            "runner": runner,
            "tier": "blocked",
            "model": "",
            "reasoning_effort": None,
            "reason": "circuit_breaker_open",
            "fallback_used": False,
            "cooldown_remaining_s": float(breaker_status.get("cooldown_remaining_s") or 0.0),
        }

    if tier == "local":
        if not is_local_up:
            # Graceful fallback to fast cloud if local isn't running and cloud breaker is closed
            if not cb_open:
                return {
                    "action": "run_cloud",
                    "runner": runner,
                    "tier": "fast",
                    "model": fast_model,
                    "reasoning_effort": "medium" if runner == "codex" else None,
                    "reason": "local_unavailable_fast_cloud_fallback",
                    "fallback_used": True,
                }
            return {
                "action": "block",
                "runner": runner,
                "tier": "blocked",
                "model": "",
                "reasoning_effort": None,
                "reason": "local_unavailable_and_breaker_open",
                "fallback_used": False,
                "cooldown_remaining_s": float(breaker_status.get("cooldown_remaining_s") or 0.0) if breaker_status else 0.0,
            }
        return {
            "action": "run_local",
            "runner": runner,
            "tier": "local",
            "model": local_model,
            "local_base_url": local_base_url,
            "reasoning_effort": None,
            "reason": reason,
            "fallback_used": False,
        }

    chosen_model = fast_model if tier == "fast" else flagship_model
    # Hard guardrail: never emit `xhigh` on headless runs
    effort = ("medium" if tier == "fast" else "high") if runner == "codex" else None
    return {
        "action": "run_cloud",
        "runner": runner,
        "tier": tier,
        "model": chosen_model,
        "reasoning_effort": effort,
        "reason": reason,
        "fallback_used": False,
    }


def rewrite_runner_args(
    runner: str,
    raw_args: list[str],
    *,
    model: str,
    reasoning_effort: str | None = None,
    strip_xhigh: bool = True,
) -> list[str]:
    """Rewrite CLI arguments for `codex exec`, `claude -p`, or `grok` with the tiered model & safe reasoning."""
    cleaned: list[str] = []
    i = 0
    n = len(raw_args)
    while i < n:
        tok = raw_args[i]
        if tok == "--":
            cleaned.extend(raw_args[i:])
            break
        # Strip explicit model flags so tiered model takes precedence
        if tok in ("-m", "--model"):
            i += 2
            continue
        if tok.startswith(("--model=", "-m=")):
            i += 1
            continue
        # Strip xhigh reasoning flags on codex (`-c model_reasoning_effort=xhigh` or `--reasoning-effort xhigh`)
        if strip_xhigh and tok == "-c" and i + 1 < n and "reasoning_effort" in raw_args[i + 1].lower():
            i += 2
            continue
        if strip_xhigh and tok.startswith("-c=") and "reasoning_effort" in tok.lower():
            i += 1
            continue
        if strip_xhigh and tok.startswith("--reasoning-effort"):
            i += 2 if tok == "--reasoning-effort" else 1
            continue
        if strip_xhigh and "model_reasoning_effort=xhigh" in tok.lower():
            i += 1
            continue
        cleaned.append(tok)
        i += 1

    if runner == "codex":
        extra = ["-m", model]
        if reasoning_effort:
            extra.extend(["-c", f"model_reasoning_effort={reasoning_effort}"])
        if "exec" in cleaned:
            exec_idx = cleaned.index("exec")
            return ["codex", *cleaned[: exec_idx + 1], *extra, *cleaned[exec_idx + 1 :]]
        return ["codex", "exec", *extra, *cleaned]

    if runner == "claude":
        has_p = any(t in ("-p", "--print") for t in cleaned)
        prefix = ["claude", "--model", model]
        if not has_p:
            prefix.append("-p")
        return [*prefix, *cleaned]

    if runner == "grok":
        return ["grok", "-m", model, *cleaned]

    raise ValueError(f"Unsupported runner: {runner!r}")


def invoke_local_openai_chat(
    *,
    base_url: str,
    model: str,
    prompt: str,
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Call local Ollama/MLX `/v1/chat/completions` directly at $0.00."""
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    data = json.loads(raw)
    content = ""
    choices = data.get("choices") or []
    if choices and isinstance(choices[0], dict):
        msg = choices[0].get("message") or {}
        content = str(msg.get("content") or "")
    usage = data.get("usage") or {}
    return {
        "ok": True,
        "model": model,
        "base_url": base_url,
        "content": content,
        "usage": usage,
    }


_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "-m",
        "--model",
        "-c",
        "--config",
        "-o",
        "--output-last-message",
        "--output-schema",
        "--output-format",
        "--input-format",
        "--image",
        "-i",
        "-s",
        "--cwd",
        "--cd",
        "-C",
        "--color",
        "--disable",
        "--enable",
        "--reasoning-effort",
        "--max-turns",
        "--sandbox",
        "--profile",
        "--add-dir",
        "--allowedTools",
        "--disallowedTools",
        "--append-system-prompt",
        "--system-prompt",
        "--permission-mode",
        "--fallback-model",
        "--session-id",
        "--resume",
    }
)


def _extract_output_file(raw_args: list[str]) -> str | None:
    """Extract `-o <path>` / `--output-last-message <path>` target when present."""
    i = 0
    n = len(raw_args)
    while i < n:
        tok = raw_args[i]
        if tok == "--":
            break
        if tok in ("-o", "--output-last-message") and i + 1 < n:
            return raw_args[i + 1]
        if tok.startswith("--output-last-message="):
            return tok.split("=", 1)[1]
        if tok.startswith("-o="):
            return tok.split("=", 1)[1]
        i += 1
    return None


def _write_output_file(path_str: str | None, content: str) -> None:
    if not path_str:
        return
    out_path = Path(path_str).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(content, encoding="utf-8")


def _is_grok_worker_passthrough(runner: str, raw_args: list[str]) -> bool:
    """Return True for long-lived `grok worker ...` daemon invocations."""
    if runner != "grok":
        return False
    i = 0
    n = len(raw_args)
    while i < n:
        tok = raw_args[i]
        if tok == "--":
            return False
        if tok in _VALUE_FLAGS:
            i += 2
            continue
        if tok.startswith("-"):
            i += 1
            continue
        return tok == "worker"
    return False


def _want_json_output(raw_args: list[str]) -> bool:
    for idx, tok in enumerate(raw_args):
        if tok == "--json":
            return True
        if tok == "--output-format" and idx + 1 < len(raw_args) and raw_args[idx + 1] == "json":
            return True
        if tok == "--output-format=json":
            return True
    return False


def _stdout_json_has_quota_error(stdout: str) -> bool:
    stripped = stdout.strip()
    if not stripped.startswith("{"):
        return False
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        return False
    if not isinstance(payload, dict):
        return False
    if payload.get("is_error") or payload.get("error"):
        return is_quota_or_rate_limit_error(json.dumps(payload))
    return False


def _extract_prompt_from_args(raw_args: list[str]) -> str:
    """Best-effort extraction of the prompt text from CLI args (handles `-p` boolean `--print`)."""
    for idx, tok in enumerate(raw_args):
        if tok == "--":
            break
        if tok == "--prompt" and idx + 1 < len(raw_args):
            return raw_args[idx + 1]
        if tok.startswith("--prompt="):
            return tok.split("=", 1)[1]

    positionals: list[str] = []
    i = 0
    n = len(raw_args)
    after_sep = False
    while i < n:
        tok = raw_args[i]
        if not after_sep and tok == "--":
            after_sep = True
            i += 1
            continue
        if not after_sep and tok in _VALUE_FLAGS:
            i += 2
            continue
        if not after_sep and tok.startswith("-"):
            i += 1
            continue
        if tok not in ("exec", "-"):
            positionals.append(tok)
        i += 1
    return positionals[-1] if positionals else ""


def run_headless_shim(
    *,
    runner: str,
    raw_args: list[str],
    prompt: str | None = None,
    stdin_text: str | None = None,
    job_class: str | None = None,
    sensitive: bool = False,
    diff_lines: int = 0,
    force_tier: str | None = None,
    home_dir: Path | str | None = None,
    dry_run: bool = False,
    probe_local: bool = True,
    subprocess_runner: Any | None = None,
    local_invoker: Any | None = None,
) -> dict[str, Any]:
    """Execute (or dry-run) a headless job through auto-tiering, circuit breaker, and local fallback."""
    if _is_grok_worker_passthrough(runner, raw_args):
        cmd = ["grok", *raw_args]
        passthrough_decision = {
            "action": "passthrough",
            "tier": "passthrough",
            "runner": runner,
            "reason": "grok_worker_daemon",
        }
        if dry_run:
            return {
                "ok": True,
                "exit_code": 0,
                "dry_run": True,
                "command": cmd,
                "decision": passthrough_decision,
                "stdout": "",
                "stderr": "",
            }
        if subprocess_runner is not None:
            proc = subprocess_runner(cmd, capture_output=True, text=True, check=False)
            return {
                "ok": int(getattr(proc, "returncode", 1)) == 0,
                "exit_code": int(getattr(proc, "returncode", 1)),
                "command": cmd,
                "decision": passthrough_decision,
                "stdout": str(getattr(proc, "stdout", "") or ""),
                "stderr": str(getattr(proc, "stderr", "") or ""),
            }
        return {
            "ok": True,
            "exit_code": 0,
            "command": cmd,
            "decision": passthrough_decision,
            "exec_passthrough": True,
            "stdout": "",
            "stderr": "",
        }

    preset = load_headless_preset(home_dir)
    if preset is None:
        local_info = detect_headless_local_backend(probe_network=probe_local)
        preset = build_default_preset(local_backend=local_info, home_dir=home_dir)
    elif probe_local:
        local_cfg = preset.get("local_backend") or {}
        live = detect_headless_local_backend(
            local_base_url=local_cfg.get("base_url"),
            local_model=local_cfg.get("model"),
            probe_network=True,
        )
        preset = dict(preset)
        preset["local_backend"] = live

    cb_cfg = preset.get("circuit_breaker") or {}
    breaker = HeadlessCircuitBreaker(
        cb_cfg.get("state_path") or breaker_state_path_for(home_dir),
        failure_threshold=int(cb_cfg.get("failure_threshold") or DEFAULT_FAILURE_THRESHOLD),
        base_cooldown_s=float(cb_cfg.get("base_cooldown_s") or DEFAULT_BASE_COOLDOWN_S),
        max_cooldown_s=float(cb_cfg.get("max_cooldown_s") or DEFAULT_MAX_COOLDOWN_S),
    )
    cb_status = breaker.check(runner)

    if prompt is not None:
        resolved_prompt = prompt
    else:
        arg_prompt = _extract_prompt_from_args(raw_args)
        resolved_prompt = arg_prompt if arg_prompt.strip() else str(stdin_text or "")
    decision = classify_headless_job(
        runner=runner,
        prompt=resolved_prompt,
        job_class=job_class,
        sensitive=sensitive,
        diff_lines=diff_lines,
        preset=preset,
        local_available=bool((preset.get("local_backend") or {}).get("available", False)),
        breaker_status=cb_status,
        force_tier=force_tier,
    )

    if decision["action"] == "skip":
        return {
            "ok": True,
            "exit_code": 0,
            "decision": decision,
            "stdout": "",
            "stderr": "WBC headless guard: skipped empty/zero-yield prompt.",
            "breaker": cb_status,
        }

    if decision["action"] == "block":
        rem = decision.get("cooldown_remaining_s", 0.0)
        return {
            "ok": False,
            "exit_code": EX_TEMPFAIL,
            "decision": decision,
            "stdout": "",
            "stderr": (
                f"WBC circuit breaker OPEN for {runner}: retry after {rem:.0f}s "
                f"(consecutive 429/out-of-credits failures: {cb_status.get('consecutive_failures', 0)})."
            ),
            "breaker": cb_status,
        }

    if decision["action"] == "run_local":
        if dry_run:
            return {
                "ok": True,
                "exit_code": 0,
                "dry_run": True,
                "decision": decision,
                "stdout": "",
                "stderr": "",
                "breaker": cb_status,
            }
        invoker = local_invoker or invoke_local_openai_chat
        try:
            res = invoker(
                base_url=decision["local_base_url"],
                model=decision["model"],
                prompt=resolved_prompt,
            )
            want_json = _want_json_output(raw_args)
            content_text = str(res.get("content") or "")
            _write_output_file(_extract_output_file(raw_args), content_text)
            out_text = json.dumps(res, indent=2) if want_json else content_text
            return {
                "ok": True,
                "exit_code": 0,
                "decision": decision,
                "stdout": out_text,
                "stderr": "",
                "breaker": cb_status,
            }
        except (OSError, urllib.error.URLError, ValueError, RuntimeError) as exc:
            return {
                "ok": False,
                "exit_code": 1,
                "decision": decision,
                "stdout": "",
                "stderr": f"WBC local fallback error ({decision['model']}): {exc}",
                "breaker": cb_status,
            }

    # action == "run_cloud"
    cmd = rewrite_runner_args(
        runner,
        raw_args,
        model=decision["model"],
        reasoning_effort=decision.get("reasoning_effort"),
        strip_xhigh=bool((preset.get("routing") or {}).get("strip_xhigh_on_headless", True)),
    )
    if dry_run:
        return {
            "ok": True,
            "exit_code": 0,
            "dry_run": True,
            "command": cmd,
            "decision": decision,
            "stdout": "",
            "stderr": "",
            "breaker": cb_status,
        }

    exec_fn = subprocess_runner or subprocess.run
    run_kwargs: dict[str, Any] = {"capture_output": True, "text": True, "check": False}
    if stdin_text is not None and (stdin_text != "" or "-" in raw_args):
        run_kwargs["input"] = stdin_text
    proc = exec_fn(cmd, **run_kwargs)
    stdout = str(getattr(proc, "stdout", "") or "")
    stderr = str(getattr(proc, "stderr", "") or "")
    rc = int(getattr(proc, "returncode", 1))
    combined = f"{stderr}\n{stdout}"
    json_quota_err = rc == 0 and _stdout_json_has_quota_error(stdout)

    if rc == 0 and not is_quota_or_rate_limit_error(stderr) and not json_quota_err:
        new_cb = breaker.record_success(runner)
        return {
            "ok": True,
            "exit_code": 0,
            "command": cmd,
            "decision": decision,
            "stdout": stdout,
            "stderr": stderr,
            "breaker": new_cb,
        }

    if is_quota_or_rate_limit_error(combined) or json_quota_err:
        new_cb = breaker.record_failure(runner, error_excerpt=stderr or stdout)
        # If breaker just opened and local fallback is available, fail over immediately
        local_cfg = preset.get("local_backend") or {}
        if (
            not new_cb.get("allowed", True)
            and bool(cb_cfg.get("fallback_to_local_on_open", True))
            and bool(local_cfg.get("available", False))
        ):
            invoker = local_invoker or invoke_local_openai_chat
            try:
                local_res = invoker(
                    base_url=str(local_cfg.get("base_url") or DEFAULT_OLLAMA_BASE_URL),
                    model=str(local_cfg.get("model") or DEFAULT_LOCAL_FALLBACK_MODEL),
                    prompt=resolved_prompt,
                )
                fallback_decision = dict(decision)
                fallback_decision["action"] = "run_local"
                fallback_decision["tier"] = "local"
                fallback_decision["model"] = str(local_cfg.get("model") or DEFAULT_LOCAL_FALLBACK_MODEL)
                fallback_decision["reason"] = "quota_failure_local_failover"
                fallback_decision["fallback_used"] = True
                content_text = str(local_res.get("content") or "")
                _write_output_file(_extract_output_file(raw_args), content_text)
                out_text = (
                    json.dumps(local_res, indent=2)
                    if _want_json_output(raw_args)
                    else content_text
                )
                return {
                    "ok": True,
                    "exit_code": 0,
                    "command": cmd,
                    "decision": fallback_decision,
                    "stdout": out_text,
                    "stderr": "",
                    "breaker": new_cb,
                }
            except (OSError, urllib.error.URLError, ValueError, RuntimeError):
                stderr = f"{stderr}\nWBC local failover failed; breaker remains OPEN.".strip()
        return {
            "ok": False,
            "exit_code": EX_TEMPFAIL if not new_cb.get("allowed", True) else rc,
            "command": cmd,
            "decision": decision,
            "stdout": stdout,
            "stderr": stderr,
            "breaker": new_cb,
        }

    return {
        "ok": False,
        "exit_code": rc,
        "command": cmd,
        "decision": decision,
        "stdout": stdout,
        "stderr": stderr,
        "breaker": cb_status,
    }


def _render_shim_script(runner: str, python_executable: str) -> str:
    """Render an executable POSIX wrapper shim for `~/.whole_body_compute/bin/`."""
    quoted_py = shlex.quote(python_executable)
    quoted_runner = shlex.quote(runner)
    return (
        "#!/usr/bin/env sh\n"
        "# Whole Body Compute — Headless Fleet Auto-Tiering & Circuit-Breaker Shim\n"
        "# Managed by `body connect headless` (safe to remove via `body connect headless --rollback`).\n"
        f"exec {quoted_py} -m whole_body_compute.integrations.headless_connect "
        f'--runner {quoted_runner} -- "$@"\n'
    )


def _write_executable_0700(path: Path, content: str) -> None:
    if _has_symlink_in_chain(path):
        raise OSError(f"Refusing to write executable shim through symlink: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        os.chmod(fd, 0o700)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
        if path.is_symlink():
            raise OSError(f"Refusing symlinked shim target: {path}")
        os.replace(tmp_path, path)
        os.chmod(path, stat.S_IRWXU)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def connect_headless_fleet(
    *,
    home_dir: Path | str | None = None,
    local_model: str | None = None,
    local_base_url: str | None = None,
    prefer_local: bool = True,
    fast_codex_model: str | None = None,
    fast_claude_model: str | None = None,
    fast_grok_model: str | None = None,
    failure_threshold: int = DEFAULT_FAILURE_THRESHOLD,
    base_cooldown_s: float = DEFAULT_BASE_COOLDOWN_S,
    max_cooldown_s: float = DEFAULT_MAX_COOLDOWN_S,
    dry_run: bool = False,
    probe_local: bool = True,
    python_executable: str | None = None,
) -> dict[str, Any]:
    """Install/update the headless fleet auto-tiering preset and drop-in wrapper shims."""
    local_info = detect_headless_local_backend(
        local_base_url=local_base_url,
        local_model=local_model,
        probe_network=probe_local,
    )
    fast_overrides = {
        k: v
        for k, v in {
            "codex": fast_codex_model,
            "claude": fast_claude_model,
            "grok": fast_grok_model,
        }.items()
        if v
    }
    preset = build_default_preset(
        local_backend=local_info,
        home_dir=home_dir,
        prefer_local=prefer_local,
        fast_models=fast_overrides or None,
        failure_threshold=failure_threshold,
        base_cooldown_s=base_cooldown_s,
        max_cooldown_s=max_cooldown_s,
    )

    p_path = preset_path_for(home_dir)
    bin_dir = shim_bin_dir_for(home_dir)
    py_exec = python_executable or sys.executable or shutil.which("python3") or "python3"
    shim_paths = {r: bin_dir / SHIM_NAMES[r] for r in SUPPORTED_RUNNERS}

    backup_path: str | None = None
    changes: list[str] = []

    if dry_run:
        changes.append(f"would write preset: {p_path}")
        for r, sp in shim_paths.items():
            changes.append(f"would install shim ({r}): {sp}")
    else:
        p_path.parent.mkdir(parents=True, exist_ok=True)
        if p_path.is_file():
            backup_path = str(create_timestamped_backup(p_path))
        _write_text_atomic_0600(p_path, json.dumps(preset, indent=2) + "\n")
        changes.append(f"wrote preset: {p_path}")
        for r, sp in shim_paths.items():
            _write_executable_0700(sp, _render_shim_script(r, py_exec))
            changes.append(f"installed shim ({r}): {sp}")

    return {
        "ok": True,
        "detected": True,
        "status": "dry_run" if dry_run else "connected",
        "dry_run": dry_run,
        "preset_path": str(p_path),
        "backup_path": backup_path,
        "shim_dir": str(bin_dir),
        "shims": {r: str(sp) for r, sp in shim_paths.items()},
        "local_backend": local_info,
        "preset": preset,
        "changes": changes,
    }


def get_headless_connect_status(
    *,
    home_dir: Path | str | None = None,
    probe_local: bool = True,
) -> dict[str, Any]:
    """Return read-only status of the headless tiering preset, shims, local backend, and breaker."""
    p_path = preset_path_for(home_dir)
    bin_dir = shim_bin_dir_for(home_dir)
    preset = load_headless_preset(home_dir)
    shims_present = {r: (bin_dir / SHIM_NAMES[r]).is_file() for r in SUPPORTED_RUNNERS}

    local_cfg = (preset or {}).get("local_backend") or {}
    local_info = detect_headless_local_backend(
        local_base_url=local_cfg.get("base_url"),
        local_model=local_cfg.get("model"),
        probe_network=probe_local,
    )

    cb_cfg = (preset or {}).get("circuit_breaker") or {}
    breaker = HeadlessCircuitBreaker(
        cb_cfg.get("state_path") or breaker_state_path_for(home_dir),
        failure_threshold=int(cb_cfg.get("failure_threshold") or DEFAULT_FAILURE_THRESHOLD),
        base_cooldown_s=float(cb_cfg.get("base_cooldown_s") or DEFAULT_BASE_COOLDOWN_S),
        max_cooldown_s=float(cb_cfg.get("max_cooldown_s") or DEFAULT_MAX_COOLDOWN_S),
    )

    detected = p_path.is_file() or any(shims_present.values())
    return {
        "ok": True,
        "detected": detected,
        "preset_exists": p_path.is_file(),
        "preset_path": str(p_path),
        "shim_dir": str(bin_dir),
        "shims_present": shims_present,
        "local_backend": local_info,
        "circuit_breaker": breaker.snapshot(),
        "preset": preset,
    }


def rollback_headless_connect(
    *,
    home_dir: Path | str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Restore latest preset `.bak-*` backup or remove headless tiering preset and shims."""
    p_path = preset_path_for(home_dir)
    bin_dir = shim_bin_dir_for(home_dir)
    backup = find_latest_backup(p_path) if p_path.parent.is_dir() else None
    shims_existing = [bin_dir / SHIM_NAMES[r] for r in SUPPORTED_RUNNERS if (bin_dir / SHIM_NAMES[r]).is_file()]

    detected = p_path.is_file() or backup is not None or bool(shims_existing)
    actions: list[str] = []

    if not detected:
        return {
            "ok": True,
            "detected": False,
            "status": "not_installed",
            "dry_run": dry_run,
            "actions": actions,
        }

    if backup is not None:
        if _has_symlink_in_chain(p_path) or _has_symlink_in_chain(backup):
            raise OSError(f"Refusing to restore preset through symlink: {p_path}")
        actions.append(f"restore {p_path} from {backup}")
        if not dry_run:
            _write_text_atomic_0600(p_path, backup.read_text(encoding="utf-8"))
    elif p_path.is_file():
        if _has_symlink_in_chain(p_path):
            raise OSError(f"Refusing to remove symlinked preset: {p_path}")
        actions.append(f"remove {p_path}")
        if not dry_run:
            p_path.unlink(missing_ok=True)

    for sp in shims_existing:
        if _has_symlink_in_chain(sp):
            raise OSError(f"Refusing to remove symlinked shim: {sp}")
        actions.append(f"remove shim {sp}")
        if not dry_run:
            sp.unlink(missing_ok=True)

    return {
        "ok": True,
        "detected": True,
        "status": "dry_run" if dry_run else "rolled_back",
        "dry_run": dry_run,
        "restored_from": str(backup) if backup else None,
        "actions": actions,
    }


def format_headless_connect_report(res: dict[str, Any]) -> str:
    """Format a concise terminal receipt for `body connect headless`."""
    mode = "DRY-RUN" if res.get("dry_run") else "CONNECTED"
    preset = res.get("preset") or {}
    runners = preset.get("runners") or {}
    local = res.get("local_backend") or {}
    cb = preset.get("circuit_breaker") or {}
    local_state = "ONLINE" if local.get("available") else "OFFLINE (will auto-engage when up)"

    lines = [
        f"\n[Whole Body Compute: Headless Fleet Auto-Tiering — {mode}]",
        f"  • Preset:          {res.get('preset_path')}",
        f"  • Shim directory:  {res.get('shim_dir')}",
        f"  • Local fallback:  {local.get('model')} @ {local.get('base_url')} [{local_state}]",
        (
            f"  • Circuit breaker: opens after {cb.get('failure_threshold', 3)} consecutive 429/out-of-credits "
            f"(backoff {int(cb.get('base_cooldown_s', 60))}s -> {int(cb.get('max_cooldown_s', 3600))}s)"
        ),
        "  • Drop-in shims:",
    ]
    for r in SUPPORTED_RUNNERS:
        rc = runners.get(r) or {}
        sp = (res.get("shims") or {}).get(r, "")
        lines.append(
            f"      - {SHIM_NAMES[r]:<15} fast={rc.get('fast_model')} | flagship={rc.get('flagship_model')} -> {sp}"
        )
    lines.append("  • Tip: replace `codex exec` / `claude -p` / `grok` in launchd/cron queues with the shims above.")
    return "\n".join(lines) + "\n"


def format_headless_status_report(st: dict[str, Any]) -> str:
    """Format a concise terminal status report for `body connect headless --status`."""
    local = st.get("local_backend") or {}
    cb = st.get("circuit_breaker") or {}
    shims = st.get("shims_present") or {}
    lines = [
        "\n[Whole Body Compute: Headless Fleet Status]",
        f"  • Installed:       {'YES' if st.get('detected') else 'NO'} ({st.get('preset_path')})",
        "  • Shims present:   " + ", ".join(f"{SHIM_NAMES[r]}={'ok' if shims.get(r) else 'missing'}" for r in SUPPORTED_RUNNERS),
        (
            f"  • Local fallback:  {local.get('model')} @ {local.get('base_url')} "
            f"[{'ONLINE' if local.get('available') else 'OFFLINE'}]"
        ),
        "  • Circuit breakers:",
    ]
    for r in SUPPORTED_RUNNERS:
        row = cb.get(r) or {}
        state = str(row.get("state") or "closed").upper()
        rem = float(row.get("cooldown_remaining_s") or 0.0)
        suffix = f" (cooldown {rem:.0f}s)" if rem > 0 else ""
        lines.append(
            f"      - {r:<8} state={state}{suffix} | consecutive_429={row.get('consecutive_failures', 0)} "
            f"| total_429={row.get('total_quota_failures', 0)}"
        )
    return "\n".join(lines) + "\n"


def format_headless_rollback_report(rb: dict[str, Any]) -> str:
    """Format a concise terminal report for `body connect headless --rollback`."""
    mode = "DRY-RUN" if rb.get("dry_run") else str(rb.get("status") or "rolled_back").upper()
    lines = [f"\n[Whole Body Compute: Headless Fleet Rollback — {mode}]"]
    if not rb.get("detected"):
        lines.append("  • Nothing to roll back (headless tiering preset/shims not installed).")
    else:
        for act in rb.get("actions") or []:
            lines.append(f"  • {act}")
    return "\n".join(lines) + "\n"


def _safe_int_env(name: str, default: int = 0) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _read_non_tty_stdin() -> str | None:
    if sys.stdin is None:
        return None
    try:
        if sys.stdin.isatty():
            return None
        buf = getattr(sys.stdin, "buffer", None)
        if buf is not None:
            return buf.read().decode("utf-8", errors="replace")
        return str(sys.stdin.read())
    except (OSError, ValueError):
        return None


def _cli_main(argv: list[str] | None = None) -> int:
    """Entry point invoked by `wbc-codex-exec`, `wbc-claude-p`, and `wbc-grok` wrapper shims."""
    parser = argparse.ArgumentParser(
        prog="wbc-headless-shim",
        description="Whole Body Compute headless auto-tiering & circuit-breaker shim",
    )
    parser.add_argument("--runner", required=True, choices=SUPPORTED_RUNNERS)
    parser.add_argument("--job-class", default=os.environ.get("WBC_HEADLESS_JOB_CLASS"))
    parser.add_argument("--sensitive", action="store_true", default=os.environ.get("WBC_HEADLESS_SENSITIVE") == "1")
    parser.add_argument("--diff-lines", type=int, default=_safe_int_env("WBC_HEADLESS_DIFF_LINES", 0))
    parser.add_argument("--force-tier", choices=("local", "fast", "flagship"), default=os.environ.get("WBC_HEADLESS_FORCE_TIER"))
    parser.add_argument("--home-dir", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json", action="store_true", dest="as_json")
    parser.add_argument("passthrough", nargs=argparse.REMAINDER)

    ns = parser.parse_args(argv)
    raw_args = list(ns.passthrough or [])
    if raw_args and raw_args[0] == "--":
        raw_args = raw_args[1:]

    if _is_grok_worker_passthrough(ns.runner, raw_args) and not ns.dry_run and not ns.as_json:
        os.execvp("grok", ["grok", *raw_args])

    stdin_text = None if _is_grok_worker_passthrough(ns.runner, raw_args) else _read_non_tty_stdin()

    res = run_headless_shim(
        runner=ns.runner,
        raw_args=raw_args,
        stdin_text=stdin_text,
        job_class=ns.job_class,
        sensitive=ns.sensitive,
        diff_lines=ns.diff_lines,
        force_tier=ns.force_tier,
        home_dir=ns.home_dir,
        dry_run=ns.dry_run,
    )
    if ns.as_json:
        print(json.dumps(res, indent=2))
    else:
        if res.get("stdout"):
            sys.stdout.write(res["stdout"])
            if not res["stdout"].endswith("\n"):
                sys.stdout.write("\n")
        if res.get("stderr"):
            sys.stderr.write(res["stderr"])
            if not res["stderr"].endswith("\n"):
                sys.stderr.write("\n")
    return int(res.get("exit_code", 1))


if __name__ == "__main__":
    raise SystemExit(_cli_main())


__all__ = [
    "COMPLEX_OR_SENSITIVE_JOB_CLASSES",
    "DEFAULT_BASE_COOLDOWN_S",
    "DEFAULT_FAILURE_THRESHOLD",
    "DEFAULT_FAST_MODELS",
    "DEFAULT_FLAGSHIP_MODELS",
    "DEFAULT_LOCAL_FALLBACK_MODEL",
    "DEFAULT_MAX_COOLDOWN_S",
    "EX_TEMPFAIL",
    "PREFERRED_LOCAL_MODELS",
    "ROUTINE_JOB_CLASSES",
    "SHIM_NAMES",
    "SUPPORTED_RUNNERS",
    "HeadlessCircuitBreaker",
    "breaker_state_path_for",
    "build_default_preset",
    "classify_headless_job",
    "connect_headless_fleet",
    "detect_headless_local_backend",
    "format_headless_connect_report",
    "format_headless_rollback_report",
    "format_headless_status_report",
    "get_headless_connect_status",
    "invoke_local_openai_chat",
    "is_quota_or_rate_limit_error",
    "load_headless_preset",
    "preset_path_for",
    "rewrite_runner_args",
    "rollback_headless_connect",
    "run_headless_shim",
    "shim_bin_dir_for",
]
