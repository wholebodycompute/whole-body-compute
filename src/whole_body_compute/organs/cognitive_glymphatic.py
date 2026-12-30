"""Whole Body Compute - Open-Core Community Context Flush Entry Point.

Provides a lightweight, zero-proprietary-code Community flush helper enforcing the
5/day free context flush quota (`glymphatic_flush`), paired with dynamic Pro bridging
to `whole-body-compute-pro` when an active Polar license is verified.

Requires Whole Body Compute Pro ($29/mo) for unlimited Glymphatic flushes, full
State Capsules, and cross-session memory:
    body license --activate <POLAR_KEY>
or visit https://wholebodycompute.com/pricing
"""

from __future__ import annotations

from typing import Any, Dict, List

__wbc_pro_stub__: bool = True
__wbc_pro_module_key__: str = "cognitive_glymphatic"
COMMUNITY_MONTHLY_VALUE_CAP_USD: float = 60.0

UPGRADE_MESSAGE: str = (
    "Requires Whole Body Compute Pro ($29/mo). "
    "Run: body license --activate <POLAR_KEY> or visit https://wholebodycompute.com/pricing"
)

try:
    from whole_body_compute.pro_loader import ProUpgradeRequiredError, load_pro_module
except Exception:  # pragma: no cover - standalone spec_from_file_location fallback

    class ProUpgradeRequiredError(NotImplementedError):  # type: ignore[no-redef]
        """Raised when a Pro/Team capability is invoked without an active Pro+ license."""

    def load_pro_module(module_key: str, **kwargs: Any) -> Any:  # type: ignore[misc]
        return None


def build_community_capsule_preview(
    *,
    conv_id: str | None = None,
    goal: str | None = None,
    next_step: str | None = None,
    daily_flushes_used: int = 0,
    today_saved_usd: float = 0.0,
    monthly_usd_saved: float | None = None,
) -> Dict[str, Any]:
    """Return a basic Free Cognitive Capsule teaser payload without proprietary Pro serialization."""
    used = max(0, int(daily_flushes_used))
    month_used = round(max(0.0, float(monthly_usd_saved if monthly_usd_saved is not None else today_saved_usd or 0.0)), 2)
    remaining_usd = round(max(0.0, COMMUNITY_MONTHLY_VALUE_CAP_USD - month_used), 2)
    short_id = (str(conv_id or "active").strip() or "active")[:8]
    summary_goal = (str(goal or "").strip() or "Continue active task in a fresh thread")[:160]
    summary_next = (str(next_step or "").strip() or "Resume from latest verified step")[:160]
    return {
        "tier": "community",
        "mode": "community_basic_capsule",
        "short_id": short_id,
        "goal_preview": summary_goal,
        "next_step_preview": summary_next,
        "daily_flushes_used": used,
        "daily_flush_limit": None,
        "monthly_usd_saved": month_used,
        "monthly_value_cap_usd": COMMUNITY_MONTHLY_VALUE_CAP_USD,
        "remaining_free_usd": remaining_usd,
        "today_saved_usd": round(max(0.0, float(today_saved_usd or 0.0)), 2),
        "upgrade_hint": UPGRADE_MESSAGE,
    }


def run_community_context_flush(
    *,
    conv_id: str | None = None,
    goal: str | None = None,
    next_step: str | None = None,
    daily_flushes: int = 0,
    today_saved_usd: float = 0.0,
    monthly_usd_saved: float | None = None,
) -> Dict[str, Any]:
    """Execute the lightweight Community context flush gated by the unified $60/mo value cap."""
    used = max(0, int(daily_flushes))
    month_used = max(0.0, float(monthly_usd_saved)) if monthly_usd_saved is not None else None
    try:
        from whole_body_compute.onboarding.license import LicenseManager

        gate_kwargs: Dict[str, Any] = {"daily_flushes": used, "emit_telemetry": False}
        if month_used is not None:
            gate_kwargs["monthly_usd_saved"] = month_used
        gate = LicenseManager().check_feature_gate("glymphatic_flush", **gate_kwargs)
        if not gate.get("allowed"):
            raise ProUpgradeRequiredError(str(gate.get("upgrade_nudge") or UPGRADE_MESSAGE))
        if month_used is None:
            month_used = float(gate.get("monthly_usd_saved") or 0.0)
    except ProUpgradeRequiredError:
        raise
    except Exception:
        if month_used is not None and month_used >= COMMUNITY_MONTHLY_VALUE_CAP_USD:
            raise ProUpgradeRequiredError(UPGRADE_MESSAGE) from None
        if month_used is None:
            month_used = 0.0

    preview = build_community_capsule_preview(
        conv_id=conv_id,
        goal=goal,
        next_step=next_step,
        daily_flushes_used=used + 1,
        today_saved_usd=today_saved_usd,
        monthly_usd_saved=month_used,
    )
    prompt = (
        f"[Community Free Flush (${preview['monthly_usd_saved']:.2f}/${COMMUNITY_MONTHLY_VALUE_CAP_USD:.0f}/mo free value) — "
        f"thread {preview['short_id']}]\n"
        f"Goal: {preview['goal_preview']}\n"
        f"Next step: {preview['next_step_preview']}\n"
    )
    return {
        "status": "ok",
        **preview,
        "resumption_prompt": prompt,
    }


class _ProStubMeta(type):
    """Metaclass intercepting class-level calls, attribute lookups, and late Pro activation."""

    def __getattr__(cls, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        sym = cls.__dict__.get("_wbc_symbol_name")
        if sym:
            pro_mod = load_pro_module(__wbc_pro_module_key__, stub_file=globals().get("__file__"))
            if pro_mod is not None and hasattr(pro_mod, sym):
                return getattr(getattr(pro_mod, sym), name)
        return cls

    def __call__(cls, *args: Any, **kwargs: Any) -> Any:
        sym = cls.__dict__.get("_wbc_symbol_name")
        if sym:
            pro_mod = load_pro_module(__wbc_pro_module_key__, stub_file=globals().get("__file__"))
            if pro_mod is not None and hasattr(pro_mod, sym):
                target = getattr(pro_mod, sym)
                if callable(target):
                    return target(*args, **kwargs)
        raise ProUpgradeRequiredError(UPGRADE_MESSAGE)

    def __bool__(cls) -> bool:
        return False


class ProFeatureStub(metaclass=_ProStubMeta):
    """Fallback stub class for Pro/Team capabilities in open-core."""

    _wbc_symbol_name: str = ""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise ProUpgradeRequiredError(UPGRADE_MESSAGE)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        raise ProUpgradeRequiredError(UPGRADE_MESSAGE)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return self

    @classmethod
    def __class_getitem__(cls, item: Any) -> Any:
        return cls


_SYMBOL_PROXIES: Dict[str, type] = {}


def _get_symbol_proxy(name: str) -> Any:
    cached = _SYMBOL_PROXIES.get(name)
    if cached is not None:
        return cached
    proxy = _ProStubMeta(f"ProFeatureStub_{name}", (ProFeatureStub,), {"_wbc_symbol_name": name})
    _SYMBOL_PROXIES[name] = proxy
    return proxy


def __getattr__(name: str) -> Any:
    """Delegate dynamically to `whole-body-compute-pro` when licensed, else return bound ProFeatureStub."""
    if name.startswith("__") and name.endswith("__"):
        if name == "__all__":
            pro_mod = load_pro_module(__wbc_pro_module_key__, stub_file=globals().get("__file__"))
            return list(getattr(pro_mod, "__all__", [])) if pro_mod is not None else []
        raise AttributeError(name)

    pro_mod = load_pro_module(__wbc_pro_module_key__, stub_file=globals().get("__file__"))
    if pro_mod is not None:
        return getattr(pro_mod, name)
    return _get_symbol_proxy(name)


def __dir__() -> List[str]:
    pro_mod = load_pro_module(__wbc_pro_module_key__, stub_file=globals().get("__file__"))
    base = set(globals().keys())
    if pro_mod is not None:
        base.update(dir(pro_mod))
    return sorted(base)
