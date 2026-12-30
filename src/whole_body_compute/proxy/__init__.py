"""
Whole Body Compute FinOps API Proxy (`body proxy`).

Drop-in local HTTP/SSE gateway on `127.0.0.1:9381` providing deterministic
Anthropic `cache_control` injection, pre-egress secret scrubbing, opt-in
prose hygiene, per-client attribution, and Community 250/day fail-open metering.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from whole_body_compute.proxy.pricing import (
    CLAUDE_CLI_MODEL_SLUGS,
    DEFAULT_FRONTIER_SONNET,
    LONG_CONTEXT_CLIFF_TOKENS,
    LONG_CONTEXT_INPUT_MULTIPLIER,
    LONG_CONTEXT_OUTPUT_MULTIPLIER,
    MODEL_FULL_PRICING_PER_M,
    ProxyCostReceipt,
    apply_long_context_pricing_cliff,
    compute_proxy_call_cost,
    is_anthropic_model_slug,
    is_claude_cli_model_slug,
    is_local_model_slug,
    is_xai_model_slug,
    lookup_proxy_model_pricing,
    resolve_claude_cli_baseline_model,
    strip_xai_model_prefix,
)


@dataclass
class ProxyConfig:
    """Configuration for the local `body proxy` HTTP/SSE gateway."""

    host: str = "127.0.0.1"
    port: int = 9381
    anthropic_upstream: str = "https://api.anthropic.com"
    openai_upstream: str = "https://api.openai.com"
    xai_upstream: str = "https://api.x.ai"
    anti_slop: bool = False
    chore_router: bool = False
    community_monthly_value_cap_usd: float = 60.0
    community_daily_cache_cap: int | None = None
    default_route: str = ""
    prefix_stabilization: bool = True
    tool_aging_max_turns: int = 6
    claude_cli_bin: str = "claude"
    claude_cli_max_concurrent: int = 2
    claude_cli_max_concurrency: int | None = None
    claude_cli_timeout_s: float = 180.0
    claude_cli_baseline_model: str = DEFAULT_FRONTIER_SONNET

    def __post_init__(self) -> None:
        if self.claude_cli_max_concurrency is not None:
            val = max(1, int(self.claude_cli_max_concurrency))
            self.claude_cli_max_concurrent = val
            self.claude_cli_max_concurrency = val
        else:
            val = max(1, int(self.claude_cli_max_concurrent))
            self.claude_cli_max_concurrent = val
            self.claude_cli_max_concurrency = val


def run_proxy_server(*args: Any, **kwargs: Any) -> Any:
    """Lazy entrypoint to `whole_body_compute.proxy.server.run_proxy_server`."""
    from whole_body_compute.proxy.server import run_proxy_server as _run_proxy_server

    return _run_proxy_server(*args, **kwargs)


__all__ = [
    "CLAUDE_CLI_MODEL_SLUGS",
    "DEFAULT_FRONTIER_SONNET",
    "LONG_CONTEXT_CLIFF_TOKENS",
    "LONG_CONTEXT_INPUT_MULTIPLIER",
    "LONG_CONTEXT_OUTPUT_MULTIPLIER",
    "MODEL_FULL_PRICING_PER_M",
    "ProxyConfig",
    "ProxyCostReceipt",
    "apply_long_context_pricing_cliff",
    "compute_proxy_call_cost",
    "is_anthropic_model_slug",
    "is_claude_cli_model_slug",
    "is_local_model_slug",
    "is_xai_model_slug",
    "lookup_proxy_model_pricing",
    "resolve_claude_cli_baseline_model",
    "run_proxy_server",
    "strip_xai_model_prefix",
]
