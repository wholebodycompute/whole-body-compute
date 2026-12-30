"""
FinOps API Proxy exact per-model USD pricing & savings calculator.

Computes baseline uncached cost vs. actual cache-adjusted cost
(`1.25x` ephemeral cache write, `0.10x` ephemeral cache read) across
Anthropic, OpenAI, and `$0.00` local Apple Silicon Metal models.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

# (input_usd_per_m, cache_write_usd_per_m, cache_read_usd_per_m, output_usd_per_m)
MODEL_FULL_PRICING_PER_M: dict[str, tuple[float, float, float, float]] = {
    # Anthropic Claude 4 / 4.5 / 4.6 / 4.7 / 4.8 / 5 / 5.5 / Fable
    "claude-fable-5-2": (8.00, 10.00, 0.20, 40.00),
    "claude-fable-5.2": (8.00, 10.00, 0.20, 40.00),
    "claude-fable-5-1": (10.00, 12.50, 1.00, 50.00),
    "claude-fable-5.1": (10.00, 12.50, 1.00, 50.00),
    "claude-fable-5": (10.00, 12.50, 1.00, 50.00),
    "claude-opus-5-5": (5.00, 6.25, 0.50, 25.00),
    "claude-opus-5": (5.00, 6.25, 0.50, 25.00),
    "claude-opus-4-8": (5.00, 6.25, 0.50, 25.00),
    "claude-opus-4.8": (5.00, 6.25, 0.50, 25.00),
    "claude-opus-4-7": (5.00, 6.25, 0.50, 25.00),
    "claude-opus-4.7": (5.00, 6.25, 0.50, 25.00),
    "claude-opus-4-6": (5.00, 6.25, 0.50, 25.00),
    "claude-opus-4-5": (5.00, 6.25, 0.50, 25.00),
    "claude-opus-4-1": (15.00, 18.75, 1.50, 75.00),
    "claude-opus-4": (15.00, 18.75, 1.50, 75.00),
    "claude-3-opus": (15.00, 18.75, 1.50, 75.00),
    "claude-sonnet-4-5": (3.00, 3.75, 0.30, 15.00),
    "claude-sonnet-4": (3.00, 3.75, 0.30, 15.00),
    "claude-3-7-sonnet": (3.00, 3.75, 0.30, 15.00),
    "claude-3-5-sonnet": (3.00, 3.75, 0.30, 15.00),
    "claude-haiku-5-5": (0.10, 0.125, 0.01, 0.50),
    "claude-haiku-5.5": (0.10, 0.125, 0.01, 0.50),
    "claude-haiku-4-5": (1.00, 1.25, 0.10, 5.00),
    "claude-3-5-haiku": (0.80, 1.00, 0.08, 4.00),
    "claude-3-haiku": (0.25, 0.3125, 0.025, 1.25),
    # OpenAI GPT / o-series
    "gpt-6.2-astra": (2.50, 2.50, 0.25, 15.00),
    "gpt-6.2-sol": (2.50, 2.50, 0.25, 15.00),
    "gpt-6-sol": (2.50, 2.50, 0.25, 15.00),
    "nous": (2.50, 2.50, 0.25, 15.00),
    "claude-sonnet-5-5": (3.00, 3.75, 0.30, 15.00),
    "claude-sonnet-5": (3.00, 3.75, 0.30, 15.00),
    "gpt-6-luna": (1.25, 1.25, 0.125, 10.00),
    "codex-auto-review": (2.50, 2.50, 0.25, 15.00),
    "gpt-6": (2.50, 2.50, 0.25, 15.00),
    "gpt-5.4-nano": (0.20, 0.20, 0.02, 1.25),
    "gpt-5.4-mini": (0.75, 0.75, 0.075, 4.50),
    "gpt-5": (1.25, 1.25, 0.125, 10.00),
    "gpt-4.1-mini": (0.40, 0.40, 0.10, 1.60),
    "gpt-4.1-nano": (0.10, 0.10, 0.025, 0.40),
    "gpt-4.1": (2.00, 2.00, 0.50, 8.00),
    "gpt-4o-mini": (0.15, 0.15, 0.075, 0.60),
    "gpt-4o": (2.50, 2.50, 1.25, 10.00),
    "o3-mini": (1.10, 1.10, 0.55, 4.40),
    "o3": (2.00, 2.00, 0.50, 8.00),
    "o4-mini": (1.10, 1.10, 0.275, 4.40),
    # xAI Grok 3 / Grok 4 (order specific variants before generic prefixes)
    "grok-4.7-fast": (4.00, 4.00, 1.00, 12.00),
    "grok-4-7-fast": (4.00, 4.00, 1.00, 12.00),
    "grok-4.6-fast": (4.00, 4.00, 1.00, 12.00),
    "grok-4-6-fast": (4.00, 4.00, 1.00, 12.00),
    "grok-4.5-fast": (4.00, 4.00, 1.00, 12.00),
    "grok-4-5-fast": (4.00, 4.00, 1.00, 12.00),
    "grok-4-1-fast": (0.20, 0.20, 0.05, 0.50),
    "grok-4.1-fast": (0.20, 0.20, 0.05, 0.50),
    "grok-4-fast": (0.20, 0.20, 0.05, 0.50),
    "grok-code-fast-1": (0.20, 0.20, 0.02, 1.50),
    "grok-code-fast": (0.20, 0.20, 0.02, 1.50),
    "grok-4": (2.00, 2.00, 0.50, 10.00),
    "grok-3-mini": (0.30, 0.30, 0.075, 0.50),
    "grok-3": (3.00, 3.00, 0.75, 15.00),
    # Cursor Composer 2.5 (Fast is the Grok Build / Cursor default)
    "composer-2.5-standard": (0.50, 0.50, 0.20, 2.50),
    "composer-2.5-fast": (3.00, 3.00, 0.30, 15.00),
    "composer-2.5": (3.00, 3.00, 0.30, 15.00),
    # Google Gemini 4 / 3.5 Flash-Lite
    "gemini-4-carbon": (4.00, 4.00, 0.40, 20.00),
    "gemini-4-neon": (3.00, 3.00, 0.30, 15.00),
    "gemini-4-hydrogen": (1.50, 1.50, 0.15, 7.50),
    "gemini-helium": (1.50, 1.50, 0.075, 7.50),
    "gemini-4-helium": (1.50, 1.50, 0.075, 7.50),
    "gemini-3.8-flash": (0.75, 0.75, 0.075, 3.75),
    "gemini-3-8-flash": (0.75, 0.75, 0.075, 3.75),
    "gemini-3.5-flash-lite": (0.20, 0.20, 0.02, 0.80),
    "gemini-3-5-flash-lite": (0.20, 0.20, 0.02, 0.80),
    "gemini-2.5-flash": (0.30, 0.30, 0.03, 2.50),
    "gemini-2-5-flash": (0.30, 0.30, 0.03, 2.50),
    # Local Apple Silicon ($0.00)
    "local-metal": (0.0, 0.0, 0.0, 0.0),
    "body-coder-mlx": (0.0, 0.0, 0.0, 0.0),
    "voicefi-coder-mlx": (0.0, 0.0, 0.0, 0.0),
    # Local Claude Code CLI ($0.00 API key spend)
    "claude-cli": (0.0, 0.0, 0.0, 0.0),
    "claude_cli": (0.0, 0.0, 0.0, 0.0),
    "claude-code": (0.0, 0.0, 0.0, 0.0),
    "claude_code": (0.0, 0.0, 0.0, 0.0),
}

DEFAULT_FRONTIER_SONNET = "claude-sonnet-4-5"
CLAUDE_CLI_MODEL_SLUGS: frozenset[str] = frozenset(
    {"claude-cli", "claude_cli", "claude-code", "claude_code"}
)
_CLAUDE_CLI_PREFIXES: tuple[str, ...] = (
    "claude-cli/",
    "claude_cli/",
    "claude-code/",
    "claude_code/",
)
_CLAUDE_CLI_ROUTE_MODES: frozenset[str] = frozenset(
    {"claude_cli", "claude-cli", "claude-code", "claude_code"}
)

_LOCAL_PREFIXES: tuple[str, ...] = (
    "gemma",
    "qwen",
    "llama",
    "voicefi-",
    "body-coder",
    "mlx/",
    "ollama/",
    "local",
    "custom/",
)

_XAI_PREFIXES: tuple[str, ...] = ("xai/", "grok")

LONG_CONTEXT_CLIFF_TOKENS = 200_000
LONG_CONTEXT_INPUT_MULTIPLIER = 2.0
LONG_CONTEXT_OUTPUT_MULTIPLIER = 1.5


def _resolve_provider_cliff_spec(model: str) -> tuple[str, int, float, float] | None:
    """Return `(provider, threshold_tokens, input_multiplier, output_multiplier)` for `model`."""
    raw = strip_xai_model_prefix(model).lower()
    if not raw or is_local_model_slug(raw) or is_claude_cli_model_slug(raw):
        return None
    key = _strip_provider_namespaces(raw)
    if not key or is_local_model_slug(key) or is_claude_cli_model_slug(key):
        return None

    if key.startswith(("gpt-5", "gpt-6", "codex-auto-review")):
        return ("OpenAI", 272_000, 2.0, 1.5)
    if key.startswith("grok") or "grok" in key:
        return ("xAI", 200_000, 2.0, 2.0)
    if (
        key.startswith("gemini")
        and "flash" not in key
        and not key.startswith(("gemini-4", "gemini-helium"))
    ):
        return ("Google", 200_000, 2.0, 1.5)
    if any(tok in key for tok in ("claude", "opus", "sonnet", "haiku")):
        return (
            "Anthropic",
            LONG_CONTEXT_CLIFF_TOKENS,
            LONG_CONTEXT_INPUT_MULTIPLIER,
            LONG_CONTEXT_OUTPUT_MULTIPLIER,
        )
    return None


def resolve_long_context_tier(
    model: str,
    *,
    context_window: int = 0,
) -> dict[str, Any] | None:
    """Return provider-specific long-context pricing cliff metadata, or None if not applicable.

    Only returns a tier when `context_window` exceeds the model's threshold (so a 200K-capped
    model has no in-window cliff to cross). Local/unknown models return None.
    """
    spec = _resolve_provider_cliff_spec(model)
    if spec is None:
        return None
    provider, threshold, in_mult, out_mult = spec
    win = int(context_window or 0)
    if win <= threshold:
        return None

    return {
        "provider": provider,
        "threshold_tokens": threshold,
        "threshold_pct": round(100 * threshold / win),
        "input_multiplier": in_mult,
        "output_multiplier": out_mult,
    }

# Longest-prefix matched context windows (in tokens)
MODEL_CONTEXT_WINDOWS: dict[str, int] = {
    # Google Gemini 2.5 / 3.x / 4
    "gemini-4-carbon": 1_000_000,
    "gemini-4-neon": 1_000_000,
    "gemini-4-helium": 1_000_000,
    "gemini-4-hydrogen": 1_000_000,
    "gemini-3.8-flash": 1_000_000,
    "gemini-3.5-flash-lite": 1_000_000,
    "gemini-2.5-flash": 1_000_000,
    "gemini-": 1_000_000,
    # Anthropic Claude 4.x / 5.x / Fable (default without 1m tag)
    "claude-fable": 200_000,
    "claude-opus": 200_000,
    "claude-sonnet": 200_000,
    "claude-haiku": 200_000,
    "claude-": 200_000,
    # OpenAI GPT-5 / GPT-6 / Codex / 4o / 4.1 / o-series
    "gpt-6": 400_000,
    "gpt-5": 400_000,
    "codex-auto-review": 400_000,
    "gpt-4.1": 1_047_576,
    "gpt-4o": 128_000,
    "o3": 200_000,
    "o4": 200_000,
    # xAI Grok
    "grok-4.5": 2_000_000,
    "grok-4-5": 2_000_000,
    "grok-4.6": 2_000_000,
    "grok-4-6": 2_000_000,
    "grok-4.7": 500_000,
    "grok-4-7": 500_000,
    "grok-4.1-fast": 2_000_000,
    "grok-4-1-fast": 2_000_000,
    "grok-4-fast": 2_000_000,
    "grok-4": 256_000,
    "grok-3": 131_072,
    # Local Metal
    "gemma4": 65_536,
    "qwen": 16_384,
}


def resolve_model_context_window(
    model: str,
    *,
    harness_id: str = "",
    explicit_window: int | None = None,
) -> int:
    """
    Resolve effective context window size (tokens) for a model/harness pair.

    Priority:
      1. Positive `explicit_window` from runtime event payload.
      2. Explicit suffix tags (e.g. `1m` / `[1m]` -> `1_000_000`).
      3. Longest-prefix match in `MODEL_CONTEXT_WINDOWS`.
      4. Harness fallback (`1_000_000` antigravity, `200_000` claude_code/hermes/grok_*,
         `128_000` codex, `200_000` overall default).
    """
    if explicit_window is not None:
        try:
            win = int(explicit_window)
            if win > 0:
                return win
        except (TypeError, ValueError):
            pass

    key = strip_xai_model_prefix(model).lower()
    key = _strip_provider_namespaces(key)

    if key and (
        key.endswith(("[1m]", "-1m", "_1m", ":1m"))
        or "1m" in key.split("-")
        or "[1m]" in key
    ):
        return 1_000_000

    if key:
        best_prefix = ""
        best_window = 0
        for prefix, window in MODEL_CONTEXT_WINDOWS.items():
            if (key == prefix or key.startswith(prefix)) and len(prefix) > len(best_prefix):
                best_prefix = prefix
                best_window = window
        if best_window > 0:
            return best_window

    hid = (harness_id or "").strip().lower()
    if hid == "antigravity":
        return 1_000_000
    if hid == "codex":
        return 128_000
    if hid in ("claude_code", "hermes") or hid.startswith("grok_"):
        return 200_000
    return 200_000


@dataclass(frozen=True)
class ProxyCostReceipt:
    """Exact USD and equivalent-token savings breakdown for a single proxied call."""

    model: str
    uncached_input_tokens: int
    cache_write_tokens: int
    cache_read_tokens: int
    output_tokens: int
    baseline_uncached_usd: float
    actual_billed_usd: float
    net_usd_saved: float
    equivalent_input_tokens_saved: int
    long_context_cliff_applied: bool = False
    long_context_multiplier: float = 1.0
    cache_write_1h_tokens: int = 0
    service_tier_multiplier: float = 1.0
    tool_surcharge_usd: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def is_local_model_slug(model: str) -> bool:
    """Return True if `model` targets a local Apple Silicon / Ollama endpoint."""
    key = (model or "").strip().lower()
    if not key:
        return False
    if key == "custom":
        return True
    return any(key.startswith(p) for p in _LOCAL_PREFIXES)


def strip_xai_model_prefix(model: str) -> str:
    """Strip leading `xai/` provider namespace prefix while preserving model case/slug."""
    raw = (model or "").strip()
    if raw.lower().startswith("xai/"):
        return raw[4:].strip()
    return raw


def is_xai_model_slug(model: str) -> bool:
    """Return True if `model` targets xAI Grok (`grok*` or `xai/*`)."""
    key = (model or "").strip().lower()
    if not key:
        return False
    if key.startswith("xai/"):
        rest = key[4:].strip()
        return bool(rest) and not is_local_model_slug(rest)
    return any(key.startswith(p) for p in _XAI_PREFIXES)


def is_claude_cli_model_slug(model: str) -> bool:
    """Return True if `model` is a synthetic local Claude CLI route slug or prefix."""
    key = (model or "").strip().lower()
    if not key:
        return False
    return key in CLAUDE_CLI_MODEL_SLUGS or any(
        key.startswith(p) for p in _CLAUDE_CLI_PREFIXES
    )


def resolve_claude_cli_baseline_model(
    model: str | None,
    *,
    default_baseline: str = DEFAULT_FRONTIER_SONNET,
) -> str:
    """
    Resolve the equivalent Frontier API model to price baseline savings against
    when routing through `claude -p` (`claude-cli` / `claude-cli/<model>` / slug).
    """
    raw = (model or "").strip()
    low = raw.lower()
    for prefix in _CLAUDE_CLI_PREFIXES:
        if low.startswith(prefix):
            raw = raw[len(prefix) :].strip()
            low = raw.lower()
            break
    if not low or low in CLAUDE_CLI_MODEL_SLUGS or is_local_model_slug(low):
        return (
            default_baseline or DEFAULT_FRONTIER_SONNET
        ).strip() or DEFAULT_FRONTIER_SONNET
    return raw


_PROVIDER_NAMESPACES: tuple[str, ...] = (
    "openrouter/",
    "google/",
    "models/",
    "openai/",
    "nous/",
    "anthropic/",
)


def _strip_provider_namespaces(raw: str) -> str:
    """Strip one or more leading provider namespace prefixes in any order."""
    out = raw
    changed = True
    while changed and out:
        changed = False
        for ns in _PROVIDER_NAMESPACES:
            if out.startswith(ns):
                out = out[len(ns) :].strip()
                changed = True
    return out


def is_anthropic_model_slug(model: str) -> bool:
    """Return True if `model` targets a cloud Anthropic Claude model (eligible for >200K cliff)."""
    raw = strip_xai_model_prefix(model).lower()
    if not raw or is_local_model_slug(raw) or is_claude_cli_model_slug(raw):
        return False
    raw = _strip_provider_namespaces(raw)
    if not raw or is_local_model_slug(raw) or is_claude_cli_model_slug(raw):
        return False
    if any(raw.startswith(p) for p in ("gpt-", "gemini-", "grok-", "o1", "o3", "o4")):
        return False
    return any(tok in raw for tok in ("claude", "opus", "sonnet", "haiku"))


def _cliff_triggered(provider: str, threshold: int, prompt_tokens: int) -> bool:
    """Return True when `prompt_tokens` crosses the provider's long-context cliff."""
    tok = int(prompt_tokens or 0)
    if provider == "xAI":
        return tok >= threshold
    return tok > threshold


def apply_long_context_pricing_cliff(
    model: str,
    rates: tuple[float, float, float, float],
    *,
    prompt_tokens: int = 0,
) -> tuple[float, float, float, float]:
    """Apply provider-specific long-context pricing cliff multipliers via `_resolve_provider_cliff_spec`.

    Verified tiers:
    - Anthropic (`claude`, `opus`, `sonnet`, `haiku`): `>200K` -> `2x` in/cw/cr, `1.5x` out.
    - OpenAI (`gpt-5`, `gpt-6`, `codex-auto-review`): `>272K` -> `2x` in/cw/cr, `1.5x` out.
    - Google (`gemini-*`, excluding `flash`): `>200K` -> `2x` in/cw/cr, `1.5x` out.
    - xAI (`grok*`): `>=200K` -> `2x` in/cw/cr/out.
    """
    spec = _resolve_provider_cliff_spec(model)
    if spec is None:
        return rates
    provider, threshold, in_mult, out_mult = spec
    if _cliff_triggered(provider, threshold, prompt_tokens):
        in_p, cw_p, cr_p, out_p = rates
        return (
            in_p * in_mult,
            cw_p * in_mult,
            cr_p * in_mult,
            out_p * out_mult,
        )
    return rates


def _lookup_base_proxy_model_pricing(model: str) -> tuple[float, float, float, float]:
    """
    Resolve base `(input_per_m, cache_write_per_m, cache_read_per_m, output_per_m)` rates.
    Falls back to Sonnet-class `$3/$3.75/$0.30/$15` for unknown cloud models.
    """
    key = strip_xai_model_prefix(model).lower()
    if not key:
        return (3.00, 3.75, 0.30, 15.00)
    if is_local_model_slug(key) or is_claude_cli_model_slug(key):
        return (0.0, 0.0, 0.0, 0.0)
    key = _strip_provider_namespaces(key)
    if not key:
        return (3.00, 3.75, 0.30, 15.00)
    if is_local_model_slug(key) or is_claude_cli_model_slug(key):
        return (0.0, 0.0, 0.0, 0.0)
    if "grok" in key and "fast" in key and any(v in key for v in ("4.5", "4-5", "4.6", "4-6", "4.7", "4-7")):
        # Grok 4.5/4.6/4.7 Fast is 2x standard ($2/$0.50/$6 -> $4/$1/$12), not legacy grok-4-fast or base grok-4.
        return (4.00, 4.00, 1.00, 12.00)
    for prefix, rates in MODEL_FULL_PRICING_PER_M.items():
        if key == prefix or key.startswith(prefix):
            return rates
    if "gemini" in key:
        if "carbon" in key:
            return (4.00, 4.00, 0.40, 20.00)
        if "neon" in key:
            return (3.00, 3.00, 0.30, 15.00)
        if "hydrogen" in key or "helium" in key:
            return (1.50, 1.50, 0.15, 7.50)
        if ("3.5" in key or "3-5" in key) and (
            "flash-lite" in key or "flash_lite" in key or "flash" in key
        ):
            return (0.20, 0.20, 0.02, 0.80)
    if "grok" in key:
        if "code" in key and "fast" in key:
            return (0.20, 0.20, 0.02, 1.50)
        if any(v in key for v in ("4.5", "4-5", "4.6", "4-6", "4.7", "4-7")):
            if "fast" in key:
                # Grok 4.5/4.6/4.7 Fast is 2x standard ($2/$0.50/$6 -> $4/$1/$12), not legacy grok-4-fast.
                return (4.00, 4.00, 1.00, 12.00)
            return (2.00, 2.00, 0.50, 10.00)
        if "4" in key and "fast" in key:
            return (0.20, 0.20, 0.05, 0.50)
        if "3" in key and "mini" in key:
            return (0.30, 0.30, 0.075, 0.50)
        if "3" in key:
            return (3.00, 3.00, 0.75, 15.00)
        return (2.00, 2.00, 0.50, 10.00)
    if "opus" in key:
        if "5" in key or "4-5" in key or "4.5" in key or "4-6" in key or "4.6" in key:
            return (5.00, 6.25, 0.50, 25.00)
        return (15.00, 18.75, 1.50, 75.00)
    if "haiku" in key:
        if "4-5" in key or "4.5" in key:
            return (1.00, 1.25, 0.10, 5.00)
        return (0.80, 1.00, 0.08, 4.00)
    if "sonnet" in key:
        return (3.00, 3.75, 0.30, 15.00)
    return (3.00, 3.75, 0.30, 15.00)


def lookup_proxy_model_pricing(
    model: str,
    *,
    prompt_tokens: int = 0,
    apply_long_context_cliff: bool = True,
) -> tuple[float, float, float, float]:
    """
    Resolve `(input_per_m, cache_write_per_m, cache_read_per_m, output_per_m)` rates.
    When `apply_long_context_cliff` is True, applies verified provider long-context cliff
    multipliers (Anthropic/Gemini non-Flash `>200K`, OpenAI `>272K`, xAI `>=200K`).
    """
    rates = _lookup_base_proxy_model_pricing(model)
    if apply_long_context_cliff and int(prompt_tokens or 0) >= LONG_CONTEXT_CLIFF_TOKENS:
        return apply_long_context_pricing_cliff(model, rates, prompt_tokens=prompt_tokens)
    return rates


def _model_encodes_fast_tier(model: str) -> bool:
    """Return True if `model` already encodes a `-fast` tier multiplier in its base rates."""
    key = _strip_provider_namespaces(strip_xai_model_prefix(model).lower())
    return "-fast" in key or "_fast" in key


def _resolve_service_tier_multiplier(
    model: str,
    *,
    speed: str | None = None,
    service_tier: str | None = None,
    is_cli_route: bool = False,
) -> float:
    """Resolve speed / service-tier billing multiplier without double-applying `-fast` slugs."""
    if is_cli_route or is_local_model_slug(model) or _model_encodes_fast_tier(model):
        return 1.0
    speed_norm = (speed or "").strip().lower()
    tier_norm = (service_tier or "").strip().lower()
    if speed_norm == "fast":
        return 6.0 if is_anthropic_model_slug(model) else 2.0
    if tier_norm == "priority":
        return 2.0
    if tier_norm in ("flex", "batch"):
        return 0.5
    return 1.0


def compute_proxy_call_cost(
    model: str,
    *,
    uncached_input_tokens: int = 0,
    cache_write_tokens: int = 0,
    cache_write_1h_tokens: int = 0,
    cache_read_tokens: int = 0,
    output_tokens: int = 0,
    baseline_model: str | None = None,
    route_mode: str | None = None,
    apply_long_context_cliff: bool = True,
    context_tokens: int | None = None,
    speed: str | None = None,
    service_tier: str | None = None,
    web_search_requests: int = 0,
) -> ProxyCostReceipt:
    """
    Compute baseline uncached USD vs. actual cache-adjusted (or downshifted / CLI) USD.
    When `baseline_model` is set (e.g. chore router downshifted Sonnet -> Haiku/Metal),
    `baseline_uncached_usd` uses `baseline_model` and `actual_billed_usd` uses `model`.
    When `route_mode="claude_cli"` (or `model` is a `claude-cli` slug), actual billed
    is `$0.00` (subscription CLI) and baseline uses the equivalent API model rate.
    When `apply_long_context_cliff` is True (default) and prompt context exceeds 200,000 tokens
    for an Anthropic/Claude model, applies `2x` input/cache rates and `1.5x` output rate.
    """
    u_in = max(0, int(uncached_input_tokens or 0))
    cw_5m = max(0, int(cache_write_tokens or 0))
    cw_1h = max(0, int(cache_write_1h_tokens or 0))
    cr = max(0, int(cache_read_tokens or 0))
    out = max(0, int(output_tokens or 0))
    total_in = u_in + cw_5m + cw_1h + cr
    eff_ctx_tokens = max(0, int(context_tokens)) if context_tokens is not None else total_in

    norm_route = (route_mode or "").strip().lower()
    is_cli_route = (norm_route in _CLAUDE_CLI_ROUTE_MODES) or is_claude_cli_model_slug(
        model
    )

    eff_baseline = (baseline_model or model or "").strip()
    if is_cli_route:
        eff_baseline = resolve_claude_cli_baseline_model(eff_baseline)

    b_in_p, _, _, b_out_p = lookup_proxy_model_pricing(
        eff_baseline,
        prompt_tokens=eff_ctx_tokens,
        apply_long_context_cliff=apply_long_context_cliff,
    )
    if is_cli_route:
        a_in_p, a_cw_p, a_cr_p, a_out_p = (0.0, 0.0, 0.0, 0.0)
    else:
        a_in_p, a_cw_p, a_cr_p, a_out_p = lookup_proxy_model_pricing(
            model,
            prompt_tokens=eff_ctx_tokens,
            apply_long_context_cliff=apply_long_context_cliff,
        )
    a_cw_1h_p = 2.0 * a_in_p
    tier_mult = _resolve_service_tier_multiplier(
        model,
        speed=speed,
        service_tier=service_tier,
        is_cli_route=is_cli_route,
    )
    tool_usd = (
        0.0
        if (is_cli_route or is_local_model_slug(model))
        else (max(0, int(web_search_requests or 0)) * 0.01)
    )

    baseline_usd = (
        ((total_in / 1_000_000.0) * b_in_p)
        + ((out / 1_000_000.0) * b_out_p)
        + tool_usd
    )
    actual_token_usd = (
        ((u_in / 1_000_000.0) * a_in_p)
        + ((cw_5m / 1_000_000.0) * a_cw_p)
        + ((cw_1h / 1_000_000.0) * a_cw_1h_p)
        + ((cr / 1_000_000.0) * a_cr_p)
        + ((out / 1_000_000.0) * a_out_p)
    )
    actual_usd = (actual_token_usd * tier_mult) + tool_usd
    net_saved = baseline_usd - actual_usd

    if b_in_p > 0.0 and (is_cli_route or (baseline_model and baseline_model != model)):
        eq_tok = round(max(0.0, net_saved) / (b_in_p / 1_000_000.0))
    elif a_in_p > 0.0 and cr > 0:
        # 0.10x cache read saves 90% of read tokens minus 5m/1h write premiums
        eq_tok = max(
            0,
            round(
                cr * (1.0 - (a_cr_p / a_in_p))
                - cw_5m * ((a_cw_p / a_in_p) - 1.0)
                - cw_1h * 1.0
            ),
        )
    else:
        eq_tok = 0

    b_spec = _resolve_provider_cliff_spec(eff_baseline)
    a_spec = None if is_cli_route else _resolve_provider_cliff_spec(model)
    cliff_mult = 1.0
    if apply_long_context_cliff:
        if b_spec is not None and _cliff_triggered(b_spec[0], b_spec[1], eff_ctx_tokens):
            cliff_mult = max(cliff_mult, float(b_spec[2]))
        if a_spec is not None and _cliff_triggered(a_spec[0], a_spec[1], eff_ctx_tokens):
            cliff_mult = max(cliff_mult, float(a_spec[2]))
    cliff_applied = cliff_mult > 1.0

    return ProxyCostReceipt(
        model=model,
        uncached_input_tokens=u_in,
        cache_write_tokens=cw_5m,
        cache_read_tokens=cr,
        output_tokens=out,
        baseline_uncached_usd=round(baseline_usd, 6),
        actual_billed_usd=round(actual_usd, 6),
        net_usd_saved=round(net_saved, 6),
        equivalent_input_tokens_saved=eq_tok,
        long_context_cliff_applied=cliff_applied,
        long_context_multiplier=cliff_mult,
        cache_write_1h_tokens=cw_1h,
        service_tier_multiplier=tier_mult,
        tool_surcharge_usd=round(tool_usd, 6),
    )


__all__ = [
    "CLAUDE_CLI_MODEL_SLUGS",
    "DEFAULT_FRONTIER_SONNET",
    "LONG_CONTEXT_CLIFF_TOKENS",
    "LONG_CONTEXT_INPUT_MULTIPLIER",
    "LONG_CONTEXT_OUTPUT_MULTIPLIER",
    "MODEL_CONTEXT_WINDOWS",
    "MODEL_FULL_PRICING_PER_M",
    "ProxyCostReceipt",
    "apply_long_context_pricing_cliff",
    "compute_proxy_call_cost",
    "is_anthropic_model_slug",
    "is_claude_cli_model_slug",
    "is_local_model_slug",
    "is_xai_model_slug",
    "lookup_proxy_model_pricing",
    "resolve_claude_cli_baseline_model",
    "resolve_long_context_tier",
    "resolve_model_context_window",
    "strip_xai_model_prefix",
]
