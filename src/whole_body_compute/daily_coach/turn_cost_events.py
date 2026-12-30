"""Per-turn cost dynamics primitives, usage normalization, and incremental log cursors."""

from __future__ import annotations

import os
import re
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

MAX_SPARKLINE_POINTS = 20
MAX_COST_INFLECTIONS = 6
DEFAULT_CURSOR_MAX_ENTRIES = 256
DEFAULT_COLD_SCAN_CAP_BYTES = 16 * 1024 * 1024
COLD_CACHE_INPUT_THRESHOLD = 50_000
_DATE_SUFFIX_RE = re.compile(r"-\d{8}$")


def _safe_nonneg_int(value: Any) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def _short_model_label(model: str) -> str:
    raw = str(model or "").strip()
    if not raw:
        return "unknown"
    short = _DATE_SUFFIX_RE.sub("", raw.rsplit("/", 1)[-1])
    for prefix in ("claude-", "google-", "openai-", "xai-"):
        if short.lower().startswith(prefix):
            short = short[len(prefix) :]
            break
    return short[:24]


def _format_k(tokens: int) -> str:
    k = max(0, int(tokens or 0)) / 1000.0
    return f"{round(k)}" if k >= 10.0 else f"{k:.1f}".rstrip("0").rstrip(".")


def _format_mult(mult: float) -> str:
    m = float(mult or 1.0)
    return f"{round(m)}" if abs(m - round(m)) < 1e-6 else f"{m:.1f}"


@dataclass(frozen=True)
class NormalizedStepUsage:
    """Normalized token and billing-tier attributes extracted from one API usage payload."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_5m_tokens: int = 0
    cache_write_1h_tokens: int = 0
    thinking_tokens: int = 0
    speed: str = ""
    service_tier: str = ""
    web_search_requests: int = 0
    step_cache_ttl_sec: int = 0

    @property
    def cache_write_total_tokens(self) -> int:
        return self.cache_write_5m_tokens + self.cache_write_1h_tokens

    @property
    def total_input_tokens(self) -> int:
        return self.input_tokens + self.cache_write_5m_tokens + self.cache_write_1h_tokens + self.cache_read_tokens


def extract_anthropic_usage(usage: dict[str, Any]) -> NormalizedStepUsage:
    """Extract normalized billing fields without double-counting 1h cache writes or thinking tokens."""
    if not isinstance(usage, dict):
        return NormalizedStepUsage()
    cw_total = _safe_nonneg_int(usage.get("cache_creation_input_tokens"))
    cc = usage.get("cache_creation") if isinstance(usage.get("cache_creation"), dict) else {}
    cw_1h = _safe_nonneg_int(cc.get("ephemeral_1h_input_tokens"))
    cw_5m_raw = _safe_nonneg_int(cc.get("ephemeral_5m_input_tokens"))
    cw_5m = cw_5m_raw if (cw_1h + cw_5m_raw) > 0 else max(0, cw_total - cw_1h)
    out_details = usage.get("output_tokens_details") if isinstance(usage.get("output_tokens_details"), dict) else {}
    server_tool = usage.get("server_tool_use") if isinstance(usage.get("server_tool_use"), dict) else {}
    return NormalizedStepUsage(
        input_tokens=_safe_nonneg_int(usage.get("input_tokens")),
        output_tokens=_safe_nonneg_int(usage.get("output_tokens")),
        cache_read_tokens=_safe_nonneg_int(usage.get("cache_read_input_tokens")),
        cache_write_5m_tokens=cw_5m,
        cache_write_1h_tokens=cw_1h,
        thinking_tokens=_safe_nonneg_int(out_details.get("thinking_tokens")),
        speed=str(usage.get("speed") or "").strip().lower(),
        service_tier=str(usage.get("service_tier") or "").strip().lower(),
        web_search_requests=_safe_nonneg_int(server_tool.get("web_search_requests")),
        step_cache_ttl_sec=3600 if cw_1h > 0 else 0,
    )


@dataclass
class TurnCostTracker:
    """Tracks per-thread model switches, cache writes, fast tiers, sparkline, and inflections."""

    models_used: list[str] = field(default_factory=list)
    thinking_tokens_total: int = 0
    cache_write_5m_tokens: int = 0
    cache_write_1h_tokens: int = 0
    web_search_requests: int = 0
    service_tier_max_mult: float = 1.0
    compaction_count: int = 0
    observed_cache_ttl_sec: int = 0
    turn_cost_sparkline: list[float] = field(default_factory=list)
    cost_inflections: list[dict[str, Any]] = field(default_factory=list)
    _last_model: str = ""
    _cliff_emitted: bool = False
    _fast_tier_emitted: bool = False
    _last_ctx_tokens: int = 0

    def _push_inflection(self, kind: str, turn: int, label: str) -> None:
        self.cost_inflections.append({"kind": str(kind), "turn": max(0, int(turn or 0)), "label": str(label)})
        if len(self.cost_inflections) > MAX_COST_INFLECTIONS:
            del self.cost_inflections[:-MAX_COST_INFLECTIONS]

    def record_step(
        self,
        *,
        turn: int,
        model: str = "",
        usage: NormalizedStepUsage | None = None,
        actual_billed_usd: float = 0.0,
        context_tokens: int = 0,
        cliff_threshold_tokens: int = 0,
        cliff_multiplier: float = 1.0,
        service_tier_multiplier: float = 1.0,
        speed: str = "",
        service_tier: str = "",
        cold_cache_cause: str = "",
    ) -> None:
        """Fold one metered LLM step into tracker totals, sparkline, and inflection badges."""
        clean_model = str(model or "").strip()
        if clean_model and clean_model.lower() != "<synthetic>":
            if clean_model not in self.models_used:
                self.models_used.append(clean_model)
            if self._last_model and self._last_model != clean_model:
                self._push_inflection(
                    "model_switch",
                    turn,
                    f"{_short_model_label(self._last_model)} -> {_short_model_label(clean_model)}",
                )
            self._last_model = clean_model

        u_in = cr = 0
        if usage is not None:
            u_in, cr = usage.input_tokens, usage.cache_read_tokens
            self.thinking_tokens_total += usage.thinking_tokens
            self.cache_write_5m_tokens += usage.cache_write_5m_tokens
            self.cache_write_1h_tokens += usage.cache_write_1h_tokens
            self.web_search_requests += usage.web_search_requests
            self.observed_cache_ttl_sec = max(self.observed_cache_ttl_sec, usage.step_cache_ttl_sec)
            speed = speed or usage.speed
            service_tier = service_tier or usage.service_tier

        tier_mult = float(service_tier_multiplier or 1.0)
        self.service_tier_max_mult = max(self.service_tier_max_mult, tier_mult)
        if tier_mult > 1.0 and not self._fast_tier_emitted:
            tier_label = (
                "Fast mode"
                if str(speed or "").strip().lower() == "fast"
                else (str(service_tier or "").strip().title() or "Priority tier")
            )
            self._push_inflection("fast_tier", turn, f"{tier_label} ({_format_mult(tier_mult)}x)")
            self._fast_tier_emitted = True

        cliff_mult = float(cliff_multiplier or 1.0)
        if cliff_mult > 1.0 and not self._cliff_emitted:
            cliff_k = _format_k(cliff_threshold_tokens or 200_000)
            self._push_inflection("cliff_crossed", turn, f"Crossed {cliff_k}K {_format_mult(cliff_mult)}x cliff")
            self._cliff_emitted = True

        if u_in >= COLD_CACHE_INPUT_THRESHOLD and cr == 0:
            cause_short = str(cold_cache_cause or "cold start").strip()
            self._push_inflection("cold_cache", turn, f"Cold cache ({cause_short}, {_format_k(u_in)}K tok)")

        ctx_eff = max(0, int(context_tokens or 0) or (usage.total_input_tokens if usage is not None else 0))
        if ctx_eff > 0:
            self._last_ctx_tokens = ctx_eff

        self.turn_cost_sparkline.append(round(max(0.0, float(actual_billed_usd or 0.0)), 4))
        if len(self.turn_cost_sparkline) > MAX_SPARKLINE_POINTS:
            del self.turn_cost_sparkline[:-MAX_SPARKLINE_POINTS]

    def record_compaction(self, *, turn: int, prev_context_tokens: int = 0) -> None:
        """Record a context compaction boundary event."""
        self.compaction_count += 1
        prev_tok = max(0, int(prev_context_tokens or 0) or self._last_ctx_tokens)
        self._push_inflection("compaction", turn, f"Compacted ({_format_k(prev_tok)}K -> reset)")

    def clone(self) -> TurnCostTracker:
        """Return an independent copy suitable for IncrementalLogCursor snapshots."""
        return TurnCostTracker(
            models_used=list(self.models_used),
            thinking_tokens_total=self.thinking_tokens_total,
            cache_write_5m_tokens=self.cache_write_5m_tokens,
            cache_write_1h_tokens=self.cache_write_1h_tokens,
            web_search_requests=self.web_search_requests,
            service_tier_max_mult=self.service_tier_max_mult,
            compaction_count=self.compaction_count,
            observed_cache_ttl_sec=self.observed_cache_ttl_sec,
            turn_cost_sparkline=list(self.turn_cost_sparkline),
            cost_inflections=[dict(ev) for ev in self.cost_inflections],
            _last_model=self._last_model,
            _cliff_emitted=self._cliff_emitted,
            _fast_tier_emitted=self._fast_tier_emitted,
            _last_ctx_tokens=self._last_ctx_tokens,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "models_used": list(self.models_used),
            "thinking_tokens_total": self.thinking_tokens_total,
            "cache_write_5m_tokens": self.cache_write_5m_tokens,
            "cache_write_1h_tokens": self.cache_write_1h_tokens,
            "web_search_requests": self.web_search_requests,
            "service_tier_max_mult": round(self.service_tier_max_mult, 4),
            "compaction_count": self.compaction_count,
            "observed_cache_ttl_sec": self.observed_cache_ttl_sec,
            "turn_cost_sparkline": list(self.turn_cost_sparkline),
            "cost_inflections": [dict(ev) for ev in self.cost_inflections],
        }

    def snapshot(self) -> dict[str, Any]:
        return self.to_dict()


class IncrementalLogCursor:
    """LRU byte-offset cursor keyed by `(path, st_ino)` for O(delta) JSONL log tailing."""

    def __init__(
        self,
        *,
        max_entries: int = DEFAULT_CURSOR_MAX_ENTRIES,
        max_cold_bytes: int = DEFAULT_COLD_SCAN_CAP_BYTES,
    ) -> None:
        self.max_entries = max(1, int(max_entries))
        self.max_cold_bytes = max(1024, int(max_cold_bytes))
        self._entries: OrderedDict[tuple[str, int], tuple[int, Any]] = OrderedDict()

    def __len__(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        self._entries.clear()

    def read_delta(
        self,
        path: Path | str,
        *,
        copy_state: Callable[[Any], Any] | None = None,
        init_state: Callable[[], Any] | None = None,
    ) -> tuple[list[bytes], int, int, Any, bool]:
        """Read complete newline-terminated lines appended since the cached offset.

        Returns `(lines, inode, new_offset, state, was_reset)`.
        """
        path_obj = Path(path)
        try:
            st = os.stat(path_obj)
        except OSError:
            return ([], 0, 0, init_state() if init_state else None, True)

        inode, size = int(st.st_ino), int(st.st_size)
        key = (str(path_obj), inode)
        cached = self._entries.get(key)
        if cached is not None and size >= cached[0]:
            self._entries.move_to_end(key)
            start_offset, cached_state = cached
            state = copy_state(cached_state) if copy_state is not None else cached_state
            was_reset = False
            if size == start_offset:
                return ([], inode, start_offset, state, False)
        else:
            start_offset = max(0, size - self.max_cold_bytes) if size > self.max_cold_bytes else 0
            state = init_state() if init_state is not None else None
            was_reset = True

        try:
            with path_obj.open("rb") as fh:
                if start_offset > 0:
                    fh.seek(start_offset)
                raw = fh.read()
        except OSError:
            return ([], inode, start_offset, state, was_reset)

        if was_reset and size > self.max_cold_bytes:
            first_nl = raw.find(b"\n")
            if first_nl == -1:
                return ([], inode, start_offset, state, True)
            start_offset += first_nl + 1
            raw = raw[first_nl + 1 :]

        last_nl = raw.rfind(b"\n")
        if last_nl == -1:
            return ([], inode, start_offset, state, was_reset)
        complete = raw[: last_nl + 1]
        return (complete.splitlines(), inode, start_offset + len(complete), state, was_reset)

    def commit(self, path: Path | str, *, inode: int, byte_offset: int, state: Any) -> None:
        """Persist `(byte_offset, state)` at a clean newline boundary."""
        key = (str(Path(path)), int(inode))
        self._entries[key] = (max(0, int(byte_offset)), state)
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)


__all__ = [
    "COLD_CACHE_INPUT_THRESHOLD",
    "DEFAULT_COLD_SCAN_CAP_BYTES",
    "DEFAULT_CURSOR_MAX_ENTRIES",
    "MAX_COST_INFLECTIONS",
    "MAX_SPARKLINE_POINTS",
    "IncrementalLogCursor",
    "NormalizedStepUsage",
    "TurnCostTracker",
    "extract_anthropic_usage",
]
