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
    # Anthropic Claude 4 / 4.5 / 4.6 / 5 / 5.5
    "claude-opus-5-5": (5.00, 6.25, 0.50, 25.00),
    "claude-opus-5": (5.00, 6.25, 0.50, 25.00),
    "claude-opus-4-6": (5.00, 6.25, 0.50, 25.00),
    "claude-opus-4-5": (5.00, 6.25, 0.50, 25.00),
    "claude-opus-4-1": (15.00, 18.75, 1.50, 75.00),
    "claude-opus-4": (15.00, 18.75, 1.50, 75.00),
    "claude-3-opus": (15.00, 18.75, 1.50, 75.00),
    "claude-sonnet-4-5": (3.00, 3.75, 0.30, 15.00),
    "claude-sonnet-4": (3.00, 3.75, 0.30, 15.00),
    "claude-3-7-sonnet": (3.00, 3.75, 0.30, 15.00),
    "claude-3-5-sonnet": (3.00, 3.75, 0.30, 15.00),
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
    "gpt-5": (1.25, 1.25, 0.125, 10.00),
    "gpt-4.1": (2.00, 2.00, 0.50, 8.00),
    "gpt-4.1-mini": (0.40, 0.40, 0.10, 1.60),
    "gpt-4.1-nano": (0.10, 0.10, 0.025, 0.40),
    "gpt-4o": (2.50, 2.50, 1.25, 10.00),
    "gpt-4o-mini": (0.15, 0.15, 0.075, 0.60),
    "o3": (2.00, 2.00, 0.50, 8.00),
    "o3-mini": (1.10, 1.10, 0.55, 4.40),
    "o4-mini": (1.10, 1.10, 0.275, 4.40),
    # xAI Grok 3 / Grok 4 (order specific variants before generic prefixes)
    "grok-4-1-fast": (0.20, 0.20, 0.05, 0.50),
    "grok-4.1-fast": (0.20, 0.20, 0.05, 0.50),
    "grok-4-fast": (0.20, 0.20, 0.05, 0.50),
    "grok-code-fast-1": (0.20, 0.20, 0.02, 1.50),
    "grok-code-fast": (0.20, 0.20, 0.02, 1.50),
    "grok-4": (2.00, 2.00, 0.50, 10.00),
    "grok-3-mini": (0.30, 0.30, 0.075, 0.50),
    "grok-3": (3.00, 3.00, 0.75, 15.00),
    # Google Gemini 4 / 3.5 Flash-Lite
    "gemini-4-carbon": (4.00, 4.00, 0.40, 20.00),
    "gemini-4-neon": (3.00, 3.00, 0.30, 15.00),
    "gemini-4-hydrogen": (1.50, 1.50, 0.15, 7.50),
    "gemini-3.5-flash-lite": (0.20, 0.20, 0.02, 0.80),
    "gemini-3-5-flash-lite": (0.20, 0.20, 0.02, 0.80),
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


def lookup_proxy_model_pricing(model: str) -> tuple[float, float, float, float]:
    """
    Resolve `(input_per_m, cache_write_per_m, cache_read_per_m, output_per_m)` rates.
    Falls back to Sonnet-class `$3/$3.75/$0.30/$15` for unknown cloud models.
    """
    key = strip_xai_model_prefix(model).lower()
    if not key:
        return (3.00, 3.75, 0.30, 15.00)
    if is_local_model_slug(key) or is_claude_cli_model_slug(key):
        return (0.0, 0.0, 0.0, 0.0)
    for ns in ("google/", "models/", "openai/", "nous/", "anthropic/", "openrouter/"):
        if key.startswith(ns):
            key = key[len(ns) :].strip()
    if not key:
        return (3.00, 3.75, 0.30, 15.00)
    for prefix, rates in MODEL_FULL_PRICING_PER_M.items():
        if key == prefix or key.startswith(prefix):
            return rates
    if "gemini" in key:
        if "carbon" in key:
            return (4.00, 4.00, 0.40, 20.00)
        if "neon" in key:
            return (3.00, 3.00, 0.30, 15.00)
        if "hydrogen" in key:
            return (1.50, 1.50, 0.15, 7.50)
        if ("3.5" in key or "3-5" in key) and (
            "flash-lite" in key or "flash_lite" in key or "flash" in key
        ):
            return (0.20, 0.20, 0.02, 0.80)
    if "grok" in key:
        if "code" in key and "fast" in key:
            return (0.20, 0.20, 0.02, 1.50)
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


def compute_proxy_call_cost(
    model: str,
    *,
    uncached_input_tokens: int = 0,
    cache_write_tokens: int = 0,
    cache_read_tokens: int = 0,
    output_tokens: int = 0,
    baseline_model: str | None = None,
    route_mode: str | None = None,
) -> ProxyCostReceipt:
    """
    Compute baseline uncached USD vs. actual cache-adjusted (or downshifted / CLI) USD.
    When `baseline_model` is set (e.g. chore router downshifted Sonnet -> Haiku/Metal),
    `baseline_uncached_usd` uses `baseline_model` and `actual_billed_usd` uses `model`.
    When `route_mode="claude_cli"` (or `model` is a `claude-cli` slug), actual billed
    is `$0.00` (subscription CLI) and baseline uses the equivalent API model rate.
    """
    u_in = max(0, int(uncached_input_tokens or 0))
    cw = max(0, int(cache_write_tokens or 0))
    cr = max(0, int(cache_read_tokens or 0))
    out = max(0, int(output_tokens or 0))

    norm_route = (route_mode or "").strip().lower()
    is_cli_route = (norm_route in _CLAUDE_CLI_ROUTE_MODES) or is_claude_cli_model_slug(
        model
    )

    eff_baseline = (baseline_model or model or "").strip()
    if is_cli_route:
        eff_baseline = resolve_claude_cli_baseline_model(eff_baseline)

    b_in_p, _, _, b_out_p = lookup_proxy_model_pricing(eff_baseline)
    if is_cli_route:
        a_in_p, a_cw_p, a_cr_p, a_out_p = (0.0, 0.0, 0.0, 0.0)
    else:
        a_in_p, a_cw_p, a_cr_p, a_out_p = lookup_proxy_model_pricing(model)

    total_in = u_in + cw + cr
    baseline_usd = ((total_in / 1_000_000.0) * b_in_p) + ((out / 1_000_000.0) * b_out_p)
    actual_usd = (
        ((u_in / 1_000_000.0) * a_in_p)
        + ((cw / 1_000_000.0) * a_cw_p)
        + ((cr / 1_000_000.0) * a_cr_p)
        + ((out / 1_000_000.0) * a_out_p)
    )
    net_saved = baseline_usd - actual_usd

    if b_in_p > 0.0 and (is_cli_route or (baseline_model and baseline_model != model)):
        eq_tok = round(max(0.0, net_saved) / (b_in_p / 1_000_000.0))
    elif a_in_p > 0.0 and cr > 0:
        # 0.10x cache read saves 90% of read tokens minus 25% write premium
        eq_tok = max(
            0, round(cr * (1.0 - (a_cr_p / a_in_p)) - cw * ((a_cw_p / a_in_p) - 1.0))
        )
    else:
        eq_tok = 0

    return ProxyCostReceipt(
        model=model,
        uncached_input_tokens=u_in,
        cache_write_tokens=cw,
        cache_read_tokens=cr,
        output_tokens=out,
        baseline_uncached_usd=round(baseline_usd, 6),
        actual_billed_usd=round(actual_usd, 6),
        net_usd_saved=round(net_saved, 6),
        equivalent_input_tokens_saved=eq_tok,
    )


__all__ = [
    "CLAUDE_CLI_MODEL_SLUGS",
    "DEFAULT_FRONTIER_SONNET",
    "MODEL_FULL_PRICING_PER_M",
    "ProxyCostReceipt",
    "compute_proxy_call_cost",
    "is_claude_cli_model_slug",
    "is_local_model_slug",
    "is_xai_model_slug",
    "lookup_proxy_model_pricing",
    "resolve_claude_cli_baseline_model",
    "strip_xai_model_prefix",
]
