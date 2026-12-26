"""Hardware RAM & swap tiering for Whole Body Compute local inference."""

from __future__ import annotations

import logging
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from whole_body_compute.core.env import wbc_bool_env, wbc_env, wbc_is_headless

logger = logging.getLogger("whole_body_compute.local.hardware_tier")

TIER_8GB_ZERO_SWAP = "tier_8gb_zero_swap"
TIER_16_24GB_BALANCED = "tier_16_24gb_balanced"
TIER_32GB_PLUS = "tier_32gb_plus"
TIER_8GB_MAX_RAM_GB = 10.0
TIER_32GB_MIN_RAM_GB = 28.0
ZERO_SWAP_MAX_SWAP_GB = 0.5
TIER_8GB_MAX_PARAMS_B = 4.0
TIER_16_24GB_MAX_PARAMS_B = 9.0
TIER_16_24GB_MAX_CTX = 16384
TIER_32GB_PLUS_CTX = 65536

_PARAM_B_RE = re.compile(r"(?<![A-Za-z0-9.])(\d+(?:\.\d+)?)\s*b(?![A-Za-z0-9])", re.IGNORECASE)
_PARAM_M_RE = re.compile(r"(?<![A-Za-z0-9.])(\d+(?:\.\d+)?)\s*m(?![A-Za-z0-9])", re.IGNORECASE)
_SWAP_VAL_RE = re.compile(r"used\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*([KMGTP]?)", re.IGNORECASE)
_PROBE_ERRORS = (ImportError, OSError, subprocess.SubprocessError, ValueError, RuntimeError)

_NAMED_MODEL_PARAMS_B: dict[str, float] = {
    "flint": 40.0, "nimble": 9.0, "dolphin-llama3": 8.0, "tev1": 3.0,
    "localbench-specialist-router": 3.0, "specialist-router": 3.0,
    "body-coder-mlx": 1.5, "voicefi-coder-mlx": 1.5, "embedding-gemma-2": 0.74,
}
_TIER_PROFILES: dict[str, dict[str, Any]] = {
    TIER_8GB_ZERO_SWAP: {
        "label": "8 GB Zero-Swap (Tier-0 AST/FTS5)", "default_strategy": "tier0_ast_fts5",
        "recommended_model": None, "model_param_band": "Tier-0 AST/FTS5 (<=4B guard)",
        "max_resident_params_b": TIER_8GB_MAX_PARAMS_B, "max_context_tokens": 0,
        "max_swap_gb": ZERO_SWAP_MAX_SWAP_GB,
    },
    TIER_16_24GB_BALANCED: {
        "label": "16-24 GB Balanced (4B-9B)", "default_strategy": "local_balanced",
        "recommended_model": "qwen2.5-coder:7b", "model_param_band": "4B-9B",
        "max_resident_params_b": TIER_16_24GB_MAX_PARAMS_B,
        "max_context_tokens": TIER_16_24GB_MAX_CTX, "max_swap_gb": None,
    },
    TIER_32GB_PLUS: {
        "label": "32 GB+ Full Local (gemma4-26b)", "default_strategy": "local_full",
        "recommended_model": "gemma4-26b", "model_param_band": "gemma4-26b",
        "max_resident_params_b": None, "max_context_tokens": TIER_32GB_PLUS_CTX,
        "max_swap_gb": None,
    },
}


@dataclass(frozen=True)
class HardwareTierSpec:
    """Resolved hardware tier policy for local inference & onboarding diagnostics."""

    tier: str
    label: str
    total_ram_gb: float
    swap_used_gb: float
    ram_known: bool
    ram_source: str
    default_strategy: str
    recommended_model: str | None
    model_param_band: str
    max_resident_params_b: float | None
    max_context_tokens: int
    max_swap_gb: float | None
    force_local_model: bool
    headless: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize tier specification to a JSON-safe dictionary."""
        data = asdict(self)
        data["summary"] = self.summary_line()
        return data

    def summary_line(self) -> str:
        """Render a concise one-line human summary for CLI banners & doctor tables."""
        ram_txt = f"{self.total_ram_gb:.1f}GB RAM" if self.ram_known else "unknown RAM"
        ctx_txt = f"ctx<={self.max_context_tokens}" if self.max_context_tokens > 0 else "Tier-0 AST/FTS5"
        if self.tier == TIER_8GB_ZERO_SWAP:
            override = " [FORCED]" if self.force_local_model else ""
            return (
                f"{self.tier} ({ram_txt}, swap {self.swap_used_gb:.2f}GB/{ZERO_SWAP_MAX_SWAP_GB:.1f}GB cap"
                f" • {ctx_txt}{override})"
            )
        return f"{self.tier} ({ram_txt} • {self.model_param_band}, {ctx_txt})"


def _parse_optional_nonneg_float(raw: str | None) -> float | None:
    if not raw or not (txt := raw.strip().lower()):
        return None
    if txt in ("unknown", "none", "na", "n/a"):
        return 0.0
    try:
        return max(float(txt), 0.0)
    except ValueError:
        return None


def _probe_total_ram_gb() -> tuple[float, str]:
    """Probe physical host RAM in GB without failing in headless/sandboxed environments."""
    override = _parse_optional_nonneg_float(wbc_env("WBC_TOTAL_RAM_GB", strip=True))
    if override is not None:
        return (round(override, 2), "env_override" if override > 0 else "env_override_unknown")
    try:
        import psutil

        if (total_bytes := int(psutil.virtual_memory().total)) > 0:
            return (round(total_bytes / (1024**3), 2), "psutil")
    except _PROBE_ERRORS as exc:
        logger.debug("psutil RAM probe skipped: %s", exc)
    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=1.5).strip()
            if (total_bytes := int(out)) > 0:
                return (round(total_bytes / (1024**3), 2), "sysctl")
        except _PROBE_ERRORS as exc:
            logger.debug("sysctl RAM probe failed: %s", exc)
    elif sys.platform.startswith("linux"):
        try:
            meminfo = Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore")
            if (m := re.search(r"^MemTotal:\s+(\d+)\s+kB", meminfo, re.MULTILINE)) and int(m.group(1)) > 0:
                return (round(int(m.group(1)) / (1024**2), 2), "proc_meminfo")
        except _PROBE_ERRORS as exc:
            logger.debug("/proc/meminfo probe failed: %s", exc)
    return (0.0, "unknown_fallback")


def _probe_swap_used_gb() -> float:
    """Probe current host swap usage in GB, defaulting to 0.0 when unavailable."""
    override = _parse_optional_nonneg_float(wbc_env("WBC_SWAP_USED_GB", strip=True))
    if override is not None:
        return round(override, 2)
    try:
        import psutil

        if (used_bytes := int(psutil.swap_memory().used)) >= 0:
            return round(used_bytes / (1024**3), 2)
    except _PROBE_ERRORS as exc:
        logger.debug("psutil swap probe skipped: %s", exc)
    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True, timeout=1.5).strip()
            if m := _SWAP_VAL_RE.search(out):
                scale = {"K": 1 / (1024**2), "M": 1 / 1024, "G": 1.0, "T": 1024.0}.get(m.group(2).upper(), 1 / 1024)
                return round(max(0.0, float(m.group(1)) * scale), 2)
        except _PROBE_ERRORS as exc:
            logger.debug("sysctl swap probe failed: %s", exc)
    return 0.0


def estimate_model_params_b(model_name: str) -> float | None:
    """Infer model parameter scale in billions from canonical model IDs."""
    key = (model_name or "").lower().strip()
    if not key:
        return None
    base = key.split(":", 1)[0].rsplit("/", 1)[-1]
    for alias, params_b in _NAMED_MODEL_PARAMS_B.items():
        if alias in key or base == alias:
            return params_b
    if b_matches := [float(m) for m in _PARAM_B_RE.findall(key)]:
        return max(b_matches)
    if m_matches := [float(m) for m in _PARAM_M_RE.findall(key)]:
        return round(max(m_matches) / 1000.0, 3)
    return None


def resolve_hardware_tier(
    *, total_ram_gb: float | None = None, swap_used_gb: float | None = None,
    force_local_model: bool | None = None, headless: bool | None = None,
) -> HardwareTierSpec:
    """Resolve the active hardware tier and model/context bounds."""
    force = wbc_bool_env("WBC_FORCE_LOCAL_MODEL") if force_local_model is None else bool(force_local_model)
    is_headless = wbc_is_headless() if headless is None else bool(headless)
    if total_ram_gb is not None:
        ram_gb = round(max(0.0, float(total_ram_gb)), 2)
        ram_known = ram_gb > 0.0
        ram_source = "injected" if ram_known else ("headless_fallback" if is_headless else "unknown_fallback")
    else:
        ram_gb, ram_source = _probe_total_ram_gb()
        ram_known = ram_gb > 0.0
        if not ram_known and is_headless:
            ram_source = "headless_fallback"

    swap_gb = round(max(0.0, float(swap_used_gb)), 2) if swap_used_gb is not None else _probe_swap_used_gb()
    if not ram_known or ram_gb <= TIER_8GB_MAX_RAM_GB:
        tier = TIER_8GB_ZERO_SWAP
    elif ram_gb < TIER_32GB_MIN_RAM_GB:
        tier = TIER_16_24GB_BALANCED
    else:
        tier = TIER_32GB_PLUS

    return HardwareTierSpec(
        tier=tier, total_ram_gb=ram_gb, swap_used_gb=swap_gb, ram_known=ram_known,
        ram_source=ram_source, force_local_model=force, headless=is_headless, **_TIER_PROFILES[tier],
    )


def evaluate_tier_model_guard(
    model_name: str, *, tier_spec: HardwareTierSpec | None = None,
    total_ram_gb: float | None = None, swap_used_gb: float | None = None,
    min_free_ram_gb: float | None = None, force_local_model: bool | None = None,
) -> tuple[bool, str, str | None]:
    """Check whether loading ``model_name`` respects the resolved hardware tier guardrails."""
    spec = tier_spec or resolve_hardware_tier(
        total_ram_gb=total_ram_gb, swap_used_gb=swap_used_gb, force_local_model=force_local_model
    )
    if spec.force_local_model:
        return (True, f"WBC_FORCE_LOCAL_MODEL=1 override active on {spec.tier}", None)
    if spec.tier == TIER_8GB_ZERO_SWAP:
        if spec.swap_used_gb > ZERO_SWAP_MAX_SWAP_GB:
            reason = (
                f"Blocked {model_name} on {spec.tier}: swap {spec.swap_used_gb:.2f} GB exceeds "
                f"{ZERO_SWAP_MAX_SWAP_GB:.1f} GB zero-swap cap (Tier-0 AST/FTS5 default; "
                "set WBC_FORCE_LOCAL_MODEL=1 to override)."
            )
            return (False, reason, "tier_8gb_swap_cap")
        params_b = estimate_model_params_b(model_name)
        over_param = params_b is not None and params_b > TIER_8GB_MAX_PARAMS_B
        over_proxy = params_b is None and min_free_ram_gb is not None and min_free_ram_gb > 4.5
        if over_param or over_proxy:
            size_desc = f"{params_b:g}B" if params_b is not None else f">{TIER_8GB_MAX_PARAMS_B:g}B est"
            reason = (
                f"Blocked {model_name} ({size_desc}) on {spec.tier}: resident >4B models refused on "
                "<=10 GB zero-swap tier (Tier-0 AST/FTS5 default; set WBC_FORCE_LOCAL_MODEL=1 to override)."
            )
            return (False, reason, "tier_8gb_param_cap")
    elif spec.tier == TIER_16_24GB_BALANCED:
        params_b = estimate_model_params_b(model_name)
        if params_b is not None and params_b > TIER_16_24GB_MAX_PARAMS_B:
            reason = (
                f"Blocked {model_name} ({params_b:g}B) on {spec.tier}: resident >{TIER_16_24GB_MAX_PARAMS_B:g}B "
                "models exceed the 16-24 GB balanced tier (set WBC_FORCE_LOCAL_MODEL=1 to override)."
            )
            return (False, reason, "tier_16_24gb_param_cap")
    return (True, f"Tier {spec.tier} permits {model_name}", None)


__all__ = [
    "TIER_8GB_MAX_PARAMS_B", "TIER_8GB_MAX_RAM_GB", "TIER_8GB_ZERO_SWAP", "TIER_16_24GB_BALANCED",
    "TIER_16_24GB_MAX_CTX", "TIER_16_24GB_MAX_PARAMS_B", "TIER_32GB_MIN_RAM_GB", "TIER_32GB_PLUS",
    "TIER_32GB_PLUS_CTX", "ZERO_SWAP_MAX_SWAP_GB", "HardwareTierSpec",
    "estimate_model_params_b", "evaluate_tier_model_guard", "resolve_hardware_tier",
]
