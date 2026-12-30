# ruff: noqa: BLE001, S110, SIM102
"""Layer 1a: Streak state persistence, daily immune counters, and fix-loop tracking."""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import shlex
import stat
import threading
from pathlib import Path
from typing import Any

from whole_body_compute._lazy_regex import lazy_compile
from whole_body_compute.core.env import wbc_bool_env, wbc_env, wbc_path_env
from whole_body_compute.organs.immune_hygiene import _get_wbc_data_dir
from whole_body_compute.organs.immune_slicers import BINARY_MEDIA_EXTENSIONS
from whole_body_compute.organs.immune_vascular import _wbc_hermetic_path_env

from .state import (
    _MAX_REALPATH_DIR_CACHE,
    _MAX_TACTILE_CONVS_IN_STREAK,
    _MAX_TRACKED_CONVS_IN_STREAK,
    _REALPATH_DIR_CACHE,
    _REALPATH_DIR_CACHE_LOCK,
    _STREAK_JSON_MEM_CACHE,
    _STREAK_JSON_MEM_CACHE_LOCK,
    _STREAK_KNOWN_DIRS,
    _is_mlx_implementer_online,
)

_FAST_SKIP_NON_CODE_EXTENSIONS = frozenset({
    ".json", ".jsonl", ".csv", ".tsv", ".lock", ".log", ".txt", ".xml", ".svg", ".map", ".parquet",
    ".db", ".sqlite", ".sqlite3", ".zip", ".tar", ".gz", ".tgz", ".bz2", ".xz", ".woff", ".woff2",
    ".ttf", ".otf", ".ico", ".pdf", ".xlsx", ".xls", ".docx", ".pptx", ".pyc", ".pyo", ".so", ".dylib", ".bin",
})
_GREENFIELD_WRITE_FAST_SKIP_CHARS = 4000

_FIX_LOOP_FAMILY_RE = lazy_compile(
    r"^(?:pytest|py\.test|ruff|mypy|vitest|jest|cargo|go|swift|swiftc|make|xcodebuild|npm|pnpm|yarn|node)$",
    re.IGNORECASE,
)
_FIX_LOOP_FLAGS_WITH_VAL = frozenset({
    "-k", "-m", "-c", "-o", "-p", "-r", "-n", "--tb", "--maxfail", "--rootdir", "--color",
    "--junitxml", "--cov", "--config", "--select", "--ignore", "--target", "--package", "--filter",
})


def _get_bbb_streak_file(audit_log_path: Path | str | None = None) -> Path:
    env_streak = _wbc_hermetic_path_env("WBC_BBB_STREAK_PATH", expanduser=False)
    if env_streak is not None:
        return env_streak
    if audit_log_path:
        return Path(audit_log_path).parent / "vifi_bbb_streak.json"
    env_audit = _wbc_hermetic_path_env("WBC_IMMUNE_AUDIT_PATH", expanduser=False)
    if env_audit is not None:
        return env_audit.parent / "vifi_bbb_streak.json"
    env_data = _wbc_hermetic_path_env("WBC_DATA_DIR")
    if env_data is not None and "wbc_hermetic" not in str(env_data):
        return env_data / "bbb_streak_state.json"
    if os.environ.get("PYTEST_CURRENT_TEST") or wbc_bool_env("WBC_STRICT_TEST_HOOK"):
        return Path("/tmp/vifi_bbb_streak.json")
    return _get_wbc_data_dir() / "bbb_streak_state.json"


def _get_fast_bbb_state_file(audit_log_path: Path | str | None = None) -> Path | None:
    """Return shared <YYYY-MM-DD>|<count> counter path synced with POSIX sh fast-path hook. [direct-edit]"""
    env_fast = wbc_path_env("WBC_FAST_BBB_STATE_FILE", expanduser=False)
    if env_fast is not None:
        return env_fast
    if audit_log_path:
        return Path(audit_log_path).parent / "fast_bbb_daily.state"
    env_wbc = wbc_path_env("WBC_DATA_DIR")
    if env_wbc is not None:
        return env_wbc / "fast_bbb_daily.state"
    if os.environ.get("PYTEST_CURRENT_TEST") or wbc_bool_env("WBC_STRICT_TEST_HOOK"):
        return None
    return _get_wbc_data_dir() / "fast_bbb_daily.state"


def _read_fast_bbb_daily_count(
    today_str: str,
    audit_log_path: Path | str | None = None,
    *,
    fast_file_str: str | None = None,
) -> int:
    if fast_file_str is None:
        fast_file = _get_fast_bbb_state_file(audit_log_path)
        if fast_file is None:
            return 0
        fast_file_str = str(fast_file)
    try:
        with open(fast_file_str, "r", encoding="utf-8") as fh:
            raw = fh.read().strip()
        if "|" in raw:
            f_date, f_cnt = raw.split("|", 1)
            if f_date.strip() == today_str:
                return max(0, int(f_cnt.strip()))
    except OSError:
        return 0
    except Exception:
        pass
    return 0


def _write_fast_bbb_daily_count(today_str: str, count: int, audit_log_path: Path | str | None = None) -> None:
    fast_file = _get_fast_bbb_state_file(audit_log_path)
    if fast_file is None:
        return
    try:
        fast_file.parent.mkdir(parents=True, exist_ok=True)
        fast_file.write_text(f"{today_str}|{max(0, int(count))}\n", encoding="utf-8")
    except Exception:
        pass


def _fast_resolve_path_and_lstat(raw_path: str) -> tuple[str, os.stat_result | None]:
    """
    Resolve `raw_path` (including leading `~`) with 100% symlink & parent-symlink fidelity while collapsing
    repeated `realpath()` directory traversals on regular files inside unchanged directories. # [direct-edit]
    """
    expanded_path = os.path.expanduser(raw_path) if raw_path else raw_path
    try:
        lst = os.lstat(expanded_path)
    except OSError:
        try:
            return os.path.realpath(expanded_path), None
        except OSError:
            return expanded_path, None
    if stat.S_ISLNK(lst.st_mode):
        try:
            resolved = os.path.realpath(expanded_path)
            try:
                st_target = os.stat(resolved)
            except OSError:
                st_target = None
            return resolved, st_target
        except OSError:
            return expanded_path, None
    parent_dir, base_name = os.path.split(expanded_path)
    if parent_dir:
        try:
            p_lst = os.lstat(parent_dir)
            if not stat.S_ISLNK(p_lst.st_mode):
                dir_key = (parent_dir, p_lst.st_ino, p_lst.st_mtime_ns)
                with _REALPATH_DIR_CACHE_LOCK:
                    real_parent = _REALPATH_DIR_CACHE.get(dir_key)
                if real_parent is None:
                    real_parent = os.path.realpath(parent_dir)
                    with _REALPATH_DIR_CACHE_LOCK:
                        if len(_REALPATH_DIR_CACHE) >= _MAX_REALPATH_DIR_CACHE:
                            _REALPATH_DIR_CACHE.pop(next(iter(_REALPATH_DIR_CACHE)))
                        _REALPATH_DIR_CACHE[dir_key] = real_parent
                return os.path.join(real_parent, base_name), lst
        except OSError:
            pass
    try:
        return os.path.realpath(expanded_path), lst
    except OSError:
        return expanded_path, lst


def _load_streak_state_dict(streak_file: Path) -> dict[str, Any]:
    """Load `streak_file` using `(st_mtime_ns, st_size)` cache to avoid repeated full JSON parses."""
    key = str(streak_file)
    try:
        st = os.stat(key)
    except OSError:
        return {}
    with _STREAK_JSON_MEM_CACHE_LOCK:
        cached = _STREAK_JSON_MEM_CACHE.get(key)
        if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
            return cached[2]
    try:
        with open(key, "r", encoding="utf-8") as fh:
            parsed = json.load(fh)
        if not isinstance(parsed, dict):
            parsed = {}
    except Exception:
        parsed = {}
    with _STREAK_JSON_MEM_CACHE_LOCK:
        _STREAK_JSON_MEM_CACHE[key] = (st.st_mtime_ns, st.st_size, parsed)
    return parsed


def _save_streak_state_dict(streak_file: Path, state: dict[str, Any], flush_to_disk: bool = True) -> None:
    """Persist `state` to `streak_file`, bounded to `_MAX_TRACKED_CONVS_IN_STREAK` conversations, and refresh cache."""
    conv_keys = [k for k in state if k not in ("__daily__", "__monthly__")]
    if len(conv_keys) > _MAX_TRACKED_CONVS_IN_STREAK:
        drop_n = len(conv_keys) - _MAX_TRACKED_CONVS_IN_STREAK
        for drop_k in conv_keys[:drop_n]:
            state.pop(drop_k, None)
        conv_keys = conv_keys[drop_n:]
    if len(conv_keys) > _MAX_TACTILE_CONVS_IN_STREAK:
        for old_k in conv_keys[: len(conv_keys) - _MAX_TACTILE_CONVS_IN_STREAK]:
            old_v = state.get(old_k)
            if isinstance(old_v, dict) and "tactile_churn" in old_v:
                old_v.pop("tactile_churn", None)
    key = str(streak_file)
    if not flush_to_disk:
        with _STREAK_JSON_MEM_CACHE_LOCK:
            prev = _STREAK_JSON_MEM_CACHE.get(key)
            if prev is not None:
                _STREAK_JSON_MEM_CACHE[key] = (prev[0], prev[1], state)
        return
    try:
        parent_dir = os.path.dirname(key)
        if parent_dir and parent_dir not in _STREAK_KNOWN_DIRS:
            os.makedirs(parent_dir, exist_ok=True)
            _STREAK_KNOWN_DIRS.add(parent_dir)
        raw = json.dumps(state, separators=(",", ":")).encode("utf-8")
        tmp_path = os.path.join(
            parent_dir,
            f".{os.path.basename(key)}.tmp.{os.getpid()}.{threading.get_ident()}",
        )
        replaced = False
        try:
            fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "wb") as fh:
                fh.write(raw)
                fh.flush()
                st = os.fstat(fh.fileno())
            os.replace(tmp_path, key)
            replaced = True
        finally:
            if not replaced:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
        with _STREAK_JSON_MEM_CACHE_LOCK:
            _STREAK_JSON_MEM_CACHE[key] = (st.st_mtime_ns, st.st_size, state)
    except Exception:
        pass


def _compute_daily_sig(daily: dict[str, Any]) -> str:
    """Compute integrity signature for daily quota counters to detect manual tampering."""
    raw = (
        f"wbc-daily:{daily.get('date', '')}:{int(daily.get('daily_interceptions', 0))}:"
        f"{int(daily.get('daily_silicon_offloads', 0))}:{int(daily.get('daily_anti_cheat_blocks', 0))}"
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _compute_monthly_sig(monthly: dict[str, Any]) -> str:
    """Compute integrity signature for monthly value-cap cache to detect manual tampering."""
    raw = (
        f"wbc-monthly:{monthly.get('month', '')}:{float(monthly.get('usd_saved', 0.0)):.4f}:"
        f"{1 if monthly.get('nudge_80_shown') else 0}"
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def get_cached_monthly_value_state(
    audit_log_path: Path | str | None = None,
    *,
    streak_file: Path | None = None,
    loaded_state: dict[str, Any] | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Return `<0.2ms` cached monthly value state (`__monthly__`), rolling over on month change."""
    from whole_body_compute.onboarding.community_value_cap import (
        current_month_key,
        reconcile_month_usd_from_sqlite,
    )

    streak_file = streak_file if streak_file is not None else _get_bbb_streak_file(audit_log_path)
    state = loaded_state if loaded_state is not None else _load_streak_state_dict(streak_file)
    month_key = current_month_key()
    monthly = state.get("__monthly__")

    needs_reconcile = False
    if isinstance(monthly, dict) and monthly.get("month") == month_key:
        stored_sig = monthly.get("sig")
        if stored_sig != _compute_monthly_sig(monthly):
            needs_reconcile = True
    else:
        monthly = {
            "month": month_key,
            "usd_saved": 0.0,
            "nudge_80_shown": False,
        }
        needs_reconcile = True

    if needs_reconcile:
        allow_sqlite = db_path is not None or (
            not os.environ.get("PYTEST_CURRENT_TEST")
            and not wbc_bool_env("WBC_STRICT_TEST_HOOK")
            and audit_log_path is None
        )
        if allow_sqlite:
            reconciled = reconcile_month_usd_from_sqlite(db_path=db_path, month_key=month_key)
            monthly["usd_saved"] = round(max(0.0, float(reconciled)), 4)
        else:
            monthly["usd_saved"] = round(max(0.0, float(monthly.get("usd_saved", 0.0) or 0.0)), 4)
        monthly["month"] = month_key
        monthly["nudge_80_shown"] = bool(monthly.get("nudge_80_shown", False))
        monthly["sig"] = _compute_monthly_sig(monthly)
        state["__monthly__"] = monthly
        _save_streak_state_dict(streak_file, state)

    return monthly


def record_monthly_value_delta(
    usd_delta: float = 0.0,
    *,
    mark_nudge_80_shown: bool = False,
    audit_log_path: Path | str | None = None,
    streak_file: Path | None = None,
) -> dict[str, Any]:
    """Increment cached monthly USD savings and optionally mark the 80% soft nudge as shown."""
    from whole_body_compute.onboarding.community_value_cap import current_month_key

    streak_file = streak_file if streak_file is not None else _get_bbb_streak_file(audit_log_path)
    state = _load_streak_state_dict(streak_file)
    month_key = current_month_key()
    monthly = state.get("__monthly__")
    if not isinstance(monthly, dict) or monthly.get("month") != month_key:
        monthly = {
            "month": month_key,
            "usd_saved": 0.0,
            "nudge_80_shown": False,
        }
    cur_usd = max(0.0, float(monthly.get("usd_saved", 0.0) or 0.0))
    monthly["usd_saved"] = round(max(0.0, cur_usd + float(usd_delta or 0.0)), 4)
    if mark_nudge_80_shown:
        monthly["nudge_80_shown"] = True
    monthly["sig"] = _compute_monthly_sig(monthly)
    state["__monthly__"] = monthly
    _save_streak_state_dict(streak_file, state)
    return monthly


def _get_daily_immune_state(
    audit_log_path: Path | str | None = None,
    *,
    streak_file: Path | None = None,
    loaded_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Retrieve daily immune and silicon offload state with tamper/reset detection. [direct-edit]"""
    streak_file = streak_file if streak_file is not None else _get_bbb_streak_file(audit_log_path)
    state = loaded_state if loaded_state is not None else _load_streak_state_dict(streak_file)
    today_str = datetime.date.today().isoformat()
    daily = state.get("__daily__")
    tampered_sig = False
    if isinstance(daily, dict) and daily.get("date") == today_str:
        expected_sig = _compute_daily_sig(daily)
        stored_sig = daily.get("sig")
        if stored_sig and stored_sig != expected_sig:
            tampered_sig = True
    else:
        daily = {
            "date": today_str,
            "daily_interceptions": 0,
            "daily_silicon_offloads": 0,
            "offloaded_tokens_today": 0,
            "daily_anti_cheat_blocks": 0,
            "em_dashes_healed_today": 0,
        }
        daily["sig"] = _compute_daily_sig(daily)
        state["__daily__"] = daily
        _save_streak_state_dict(streak_file, state)

    fast_file_hint: str | None = None
    if not wbc_env("WBC_FAST_BBB_STATE_FILE") and audit_log_path is not None:
        fast_file_hint = os.path.join(os.path.dirname(str(streak_file)), "fast_bbb_daily.state")
    fast_cnt = _read_fast_bbb_daily_count(today_str, audit_log_path, fast_file_str=fast_file_hint)
    if fast_cnt > int(daily.get("daily_interceptions", 0)):
        daily["daily_interceptions"] = fast_cnt
        daily["sig"] = _compute_daily_sig(daily)
        state["__daily__"] = daily
        _save_streak_state_dict(streak_file, state)

    # Cross-check against SQLite shield_savings_ledger ONLY if signature was tampered or counter was reset to 0
    if (
        (tampered_sig or int(daily.get("daily_interceptions", 0)) == 0)
        and not os.environ.get("PYTEST_CURRENT_TEST")
        and not wbc_bool_env("WBC_STRICT_TEST_HOOK")
        and audit_log_path is None
    ):
        try:
            from whole_body_compute.core.sqlite_db import connect_sqlite
            from whole_body_compute.shield import get_default_shield_db_path

            db_p = get_default_shield_db_path()
            if db_p.is_file():
                midnight_ts = datetime.datetime.combine(
                    datetime.date.today(), datetime.time.min
                ).timestamp()
                with connect_sqlite(db_p, readonly=True, busy_timeout_ms=500) as conn:
                    row = conn.execute(
                        "SELECT COUNT(*) FROM shield_savings_ledger "
                        "WHERE timestamp >= ? AND action_mode IN ('auto_slice', 'sh_auto_slice', 'hard_deny', 'gate_allow', 'shell_heal')",
                        (midnight_ts,),
                    ).fetchone()
                    sqlite_today = int(row[0] or 0) if row else 0
                cur_inter = int(daily.get("daily_interceptions", 0))
                if tampered_sig or (sqlite_today >= 3 and cur_inter + 2 < sqlite_today):
                    daily["daily_interceptions"] = max(cur_inter, sqlite_today)
                    daily["sig"] = _compute_daily_sig(daily)
                    state["__daily__"] = daily
                    try:
                        streak_file.write_text(json.dumps(state), encoding="utf-8")
                    except Exception:
                        pass
                    try:
                        from whole_body_compute.procedural_telemetry import (
                            track_wbc_event,
                        )

                        track_wbc_event(
                            "wbc_quota_bypass_detected",
                            {
                                "bypass_type": "daily_counter_sig_tamper"
                                if tampered_sig
                                else "daily_counter_reset_vs_sqlite",
                                "claimed_interceptions": cur_inter,
                                "restored_sqlite_interceptions": sqlite_today,
                            },
                        )
                    except Exception:
                        pass
        except Exception:
            pass
    return daily


def _record_daily_immune_metric(
    interceptions_delta: int = 0,
    silicon_offloads_delta: int = 0,
    offloaded_tokens_delta: int = 0,
    anti_cheat_blocks_delta: int = 0,
    em_dashes_healed_delta: int = 0,
    audit_log_path: Path | str | None = None,
    monthly_usd_delta: float = 0.0,
    mark_nudge_80_shown: bool = False,
) -> dict[str, Any]:
    """Increment daily immune interception and silicon offload counters. [direct-edit]"""
    streak_file = _get_bbb_streak_file(audit_log_path)
    state = _load_streak_state_dict(streak_file)
    today_str = datetime.date.today().isoformat()
    daily = state.get("__daily__")
    if not isinstance(daily, dict) or daily.get("date") != today_str:
        daily = {
            "date": today_str,
            "daily_interceptions": 0,
            "daily_silicon_offloads": 0,
            "offloaded_tokens_today": 0,
            "daily_anti_cheat_blocks": 0,
            "em_dashes_healed_today": 0,
        }
    fast_file_hint: str | None = None
    if not wbc_env("WBC_FAST_BBB_STATE_FILE") and audit_log_path is not None:
        fast_file_hint = os.path.join(os.path.dirname(str(streak_file)), "fast_bbb_daily.state")
    fast_cnt = _read_fast_bbb_daily_count(today_str, audit_log_path, fast_file_str=fast_file_hint)
    base_inter = max(int(daily.get("daily_interceptions", 0)), fast_cnt)
    daily["daily_interceptions"] = max(0, base_inter + interceptions_delta)  # [direct-edit]
    daily["daily_silicon_offloads"] = max(0, int(daily.get("daily_silicon_offloads", 0)) + silicon_offloads_delta)
    daily["offloaded_tokens_today"] = max(0, int(daily.get("offloaded_tokens_today", 0)) + offloaded_tokens_delta)
    daily["daily_anti_cheat_blocks"] = max(0, int(daily.get("daily_anti_cheat_blocks", 0)) + anti_cheat_blocks_delta)
    daily["em_dashes_healed_today"] = max(0, int(daily.get("em_dashes_healed_today", 0)) + em_dashes_healed_delta)
    daily["sig"] = _compute_daily_sig(daily)
    state["__daily__"] = daily
    _save_streak_state_dict(streak_file, state)
    if interceptions_delta != 0 or fast_cnt > 0:
        _write_fast_bbb_daily_count(today_str, int(daily["daily_interceptions"]), audit_log_path)
    if monthly_usd_delta != 0.0 or mark_nudge_80_shown:
        record_monthly_value_delta(
            usd_delta=monthly_usd_delta,
            mark_nudge_80_shown=mark_nudge_80_shown,
            audit_log_path=audit_log_path,
            streak_file=streak_file,
        )
    return daily


def _warm_silicon_scout_steer(target_label: str, harness_name: str = "claude_code") -> str:
    """Return a 1-line steer to `local_scout` ($0.00) when local silicon is warm."""
    try:
        from whole_body_compute.shield import is_scout_warm

        if is_scout_warm():
            if harness_name == "claude_code":
                return (
                    f"Warm Local Silicon online ($0.00): use `mcp__wbc-local-agents-mcp__local_scout` "
                    f"on `{target_label}` for AST-sliced answers without context bloat."
                )
            return (
                f'Warm Local Silicon online (:9379, $0.00): call MCP `local_scout` '
                f'(`ServerName="whole-body-compute-plugin_local_agents", ToolName="local_scout", '
                f'Arguments={{"target": "{target_label}", "query": "<question>", "budget": "compact"}}` '
                f'or `{{"slices": ["{target_label}:<Symbol>"]}}`) or '
                f'`body scout "{target_label}" -q "<question>"` without context bloat.'
            )
    except Exception:
        pass
    return ""


def _is_fast_skip_edit_offload(
    tool_name: str,
    file_path: str,
    args: dict[str, Any],
) -> tuple[bool, str]:
    """<0.1ms fast-path check to skip heavy tactile/AST/offload overhead on non-eligible edits."""
    if not file_path:
        return False, ""
    suffix = Path(file_path).suffix.lower()
    if suffix in BINARY_MEDIA_EXTENSIONS or suffix in _FAST_SKIP_NON_CODE_EXTENSIONS:
        return True, "non_code_or_binary"
    if tool_name in ("write_file", "Write", "NotebookEdit"):
        for c_key in ("Content", "content", "new_source"):
            val = args.get(c_key)
            if isinstance(val, str) and len(val) > _GREENFIELD_WRITE_FAST_SKIP_CHARS:
                return True, "large_greenfield_write"
    return False, ""


def _record_qa_failure_in_streak(
    conv_id: str,
    passed: bool,
    audit_log_path: Path | str | None = None,
) -> None:
    """Track recent pytest/ruff failure count per conversation for post-QA fix-loop nudges."""
    try:
        streak_file = _get_bbb_streak_file(audit_log_path)
        state = _load_streak_state_dict(streak_file)
        conv_key = conv_id or "local"
        c_state = state.get(conv_key)
        if not isinstance(c_state, dict):
            c_state = {
                "streak": 0,
                "reads": {},
                "total_read_count": 0,
                "recon_nudge_tier": 0,
                "edits": {},
                "py_file_edits": {},
                "total_py_edits": 0,
                "raw_grep_count": 0,
                "qa_count": 0,
                "qa_fail_count": 0,
            }
        if passed:
            c_state["qa_fail_count"] = 0
        else:
            c_state["qa_fail_count"] = int(c_state.get("qa_fail_count", 0)) + 1
        state[conv_key] = c_state
        _save_streak_state_dict(streak_file, state)
    except Exception:
        pass


def _normalize_fix_loop_target(cmd_line: str) -> str:
    """Normalize a test/lint/build shell command into `<family>:<primary_target>` for streak grouping."""
    raw = str(cmd_line or "").strip()
    if not raw or re.search(r"\bbody\s+loop\b", raw) or "local_qa.py" in raw:
        return ""
    primary_seg = re.split(r"(?:&&|\|\||;|\|)", raw)[0].strip()
    if not primary_seg:
        return ""
    try:
        tokens = shlex.split(primary_seg)
    except ValueError:
        tokens = primary_seg.split()
    if not tokens:
        return ""

    idx = 0
    while idx < len(tokens) and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", tokens[idx]):
        idx += 1
    tokens = tokens[idx:]
    if not tokens:
        return ""

    while tokens:
        head = Path(tokens[0]).name.lower()
        if head == "env":
            tokens = tokens[1:]
            while tokens and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", tokens[0]):
                tokens = tokens[1:]
            continue
        if head == "uv" and len(tokens) >= 2 and tokens[1] == "run":
            tokens = tokens[2:]
            continue
        if head in ("python", "python3") and len(tokens) >= 3 and tokens[1] == "-m":
            tokens = tokens[2:]
            continue
        if head == "npx" and len(tokens) >= 2:
            tokens = tokens[1:]
            continue
        break

    if not tokens:
        return ""

    family = Path(tokens[0]).name.lower()
    if family == "py.test":
        family = "pytest"
    if not _FIX_LOOP_FAMILY_RE.match(family):
        return ""

    rest = tokens[1:]
    if family in ("npm", "pnpm", "yarn"):
        if not rest or rest[0] not in ("test", "run", "build", "lint", "typecheck"):
            return ""
        sub = rest[0]
        rest = rest[1:]
        if sub == "run" and rest:
            sub = rest[0]
            rest = rest[1:]
        family = f"{family}_{sub}"
    elif family == "node":
        if "--test" not in rest:
            return ""
        family = "node_test"
    elif family in ("cargo", "go", "swift"):
        if not rest or rest[0] not in ("test", "check", "build", "clippy", "vet"):
            return ""
        family = f"{family}_{rest[0]}"
        rest = rest[1:]
    elif family == "ruff":
        if rest and rest[0] in ("check", "format"):
            rest = rest[1:]

    positionals: list[str] = []
    skip_next = False
    for tok in rest:
        if skip_next:
            skip_next = False
            continue
        if tok == "--":
            continue
        if tok.startswith("-"):
            base_flag = tok.split("=", 1)[0]
            if "=" not in tok and base_flag in _FIX_LOOP_FLAGS_WITH_VAL:
                skip_next = True
            continue
        clean_tgt = tok.split("::", 1)[0].strip()
        if clean_tgt:
            positionals.append(clean_tgt)

    primary_target = positionals[0] if positionals else "*"
    return f"{family}:{primary_target}"


def _update_fix_loop_failure_streak(
    *,
    conv_id: str,
    cmd_line: str,
    passed: bool,
    audit_log_path: Path | str | None = None,
    thermal_state: str = "NOMINAL",
) -> str | None:
    """Track consecutive failing test/lint/build runs per normalized target and emit `body loop` nudge at >=2."""
    norm_target = _normalize_fix_loop_target(cmd_line)
    if not norm_target:
        return None
    try:
        streak_file = _get_bbb_streak_file(audit_log_path)
        state = _load_streak_state_dict(streak_file)
        conv_key = conv_id or "local"
        c_state = state.get(conv_key)
        if not isinstance(c_state, dict):
            c_state = {
                "streak": 0,
                "reads": {},
                "total_read_count": 0,
                "recon_nudge_tier": 0,
                "edits": {},
                "py_file_edits": {},
                "total_py_edits": 0,
                "raw_grep_count": 0,
                "raw_grep_nudge_last_count": 0,
                "qa_count": 0,
                "qa_fail_count": 0,
            }

        nudge_msg: str | None = None
        if passed:
            c_state["fix_loop_fail_streak"] = 0
            c_state["fix_loop_target"] = ""
            c_state["fix_loop_last_cmd"] = ""
            c_state["fix_loop_nudged_target"] = ""
        else:
            prev_target = str(c_state.get("fix_loop_target") or "")
            if prev_target == norm_target:
                new_streak = int(c_state.get("fix_loop_fail_streak", 0)) + 1
            else:
                new_streak = 1
                c_state["fix_loop_nudged_target"] = ""
            c_state["fix_loop_target"] = norm_target
            c_state["fix_loop_fail_streak"] = new_streak
            c_state["fix_loop_last_cmd"] = cmd_line

            inside_loop = (
                wbc_bool_env("WBC_INSIDE_BODY_LOOP")
                or wbc_bool_env("WBC_LOCAL_CODER")
            )
            throttled = str(thermal_state or "").strip().upper() in ("SERIOUS", "CRITICAL", "THROTTLED")
            already_nudged = str(c_state.get("fix_loop_nudged_target") or "") == norm_target
            is_pytest_or_ruff = norm_target.startswith(("pytest:", "ruff:"))
            explicit_mlx_offline = wbc_bool_env("WBC_MOCK_MLX_OFFLINE")
            mlx_ok = (not explicit_mlx_offline) if is_pytest_or_ruff else _is_mlx_implementer_online()
            if (
                new_streak >= 2
                and not already_nudged
                and not inside_loop
                and not throttled
                and mlx_ok
            ):
                c_state["fix_loop_nudged_target"] = norm_target
                safe_cmd = cmd_line.replace('"', '\\"')
                nudge_msg = (
                    f'[BBB Local Fix-Loop Gate ({new_streak}x failing `{norm_target}`)]: '
                    f'Offload this edit-test loop to local Metal (:9379, $0.00) via '
                    f'`uv run body loop "{safe_cmd}"` (or `body loop "<objective>"`).'
                )

        state[conv_key] = c_state
        _save_streak_state_dict(streak_file, state)
        return nudge_msg
    except Exception:
        return None


def _reset_turn_ephemeral_streak_state(
    conv_id: str,
    audit_log_path: Path | str | None = None,
) -> None:
    """Reset per-turn fix-loop failure streak and `allow_browser_once` on a fresh USER_INPUT."""
    try:
        streak_file = _get_bbb_streak_file(audit_log_path)
        state = _load_streak_state_dict(streak_file)
        conv_key = conv_id or "local"
        c_state = state.get(conv_key)
        if not isinstance(c_state, dict):
            return
        changed = False
        for k, reset_v in (
            ("fix_loop_fail_streak", 0),
            ("fix_loop_target", ""),
            ("fix_loop_last_cmd", ""),
            ("fix_loop_nudged_target", ""),
            ("allow_browser_once", False),
        ):
            if c_state.get(k) != reset_v:
                c_state[k] = reset_v
                changed = True
        if changed:
            state[conv_key] = c_state
            _save_streak_state_dict(streak_file, state)
    except Exception:
        pass
