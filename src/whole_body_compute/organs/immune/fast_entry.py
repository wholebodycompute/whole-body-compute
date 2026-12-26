"""Ultra-fast (<3ms) stdlib-only CLI entrypoint for `body-immune-hook`."""

from __future__ import annotations

import json
import os
import sys
from typing import Any


def _flag_str(args_list: list[str], flag: str, default: str = "") -> str:
    if flag in args_list:
        idx = args_list.index(flag)
        if idx + 1 < len(args_list):
            return args_list[idx + 1].strip() or default
    return default


def _flag_int(args_list: list[str], flag: str, default: int = 0) -> int:
    raw = _flag_str(args_list, flag)
    if raw:
        try:
            return int(raw)
        except Exception:  # noqa: BLE001
            return default
    return default


_NOOP_DEDUP_PHASES = frozenset(
    {
        "post",
        "pre-invocation",
        "pre_invocation",
        "user-prompt-submit",
        "user_prompt_submit",
        "stop",
        "subagent-stop",
        "subagent_stop",
    }
)


def _dedup_noop_output(phase_arg: str, in_payload: Any) -> str:
    if phase_arg in _NOOP_DEDUP_PHASES:
        _is_cursor_claude_or_hermes = isinstance(in_payload, dict) and (
            "hook_event_name" in in_payload
            or "hookEventName" in in_payload
            or "transcript_path" in in_payload
            or in_payload.get("harness") == "hermes"
            or in_payload.get("harness_name") in ("cursor", "grok-build")
            or in_payload.get("harness") in ("cursor", "grok-build")
        )
        return "{}\n" if _is_cursor_claude_or_hermes else '{"injectSteps": []}\n'
    return "{}\n"


def _extract_dedup_lock_key(phase_arg: str, in_payload: Any, raw_stdin: str) -> str:
    if isinstance(in_payload, dict):
        conv_id = str(
            in_payload.get("conversation_id")
            or in_payload.get("conversationId")
            or in_payload.get("session_id")
            or in_payload.get("sessionId")
            or in_payload.get("composerId")
            or in_payload.get("cascadeId")
            or ""
        ).strip()
        tool_call = in_payload.get("toolCall") if isinstance(in_payload.get("toolCall"), dict) else {}
        tool_name = str(
            in_payload.get("tool_name")
            or in_payload.get("tool")
            or tool_call.get("name")
            or ""
        ).strip()
        raw_ti: Any = (
            in_payload.get("tool_input")
            or in_payload.get("input")
            or in_payload.get("args")
            or in_payload.get("arguments")
            or in_payload.get("parameters")
            or tool_call.get("args")
            or tool_call.get("arguments")
            or tool_call.get("input")
            or {}
        )
        if isinstance(raw_ti, str) and raw_ti.strip().startswith("{"):
            try:
                parsed = json.loads(raw_ti.strip())
                raw_ti = parsed if isinstance(parsed, dict) else {}
            except Exception:  # noqa: BLE001
                raw_ti = {}
        ti = dict(raw_ti) if isinstance(raw_ti, dict) else {}
        for nested_k in ("input", "arguments", "parameters", "args", "tool_input"):
            nested_val = ti.get(nested_k)
            if isinstance(nested_val, str) and nested_val.strip().startswith("{"):
                try:
                    nested_val = json.loads(nested_val.strip())
                except Exception:  # noqa: BLE001
                    nested_val = None
            if isinstance(nested_val, dict):
                ti = {**ti, **nested_val}
        primary_target = str(
            ti.get("file_path")
            or ti.get("path")
            or ti.get("Path")
            or ti.get("notebook_path")
            or ti.get("target_file")
            or ti.get("command")
            or ti.get("CommandLine")
            or ti.get("cmd")
            or ti.get("pattern")
            or ti.get("query")
            or ti.get("Query")
            or ti.get("sql")
            or ti.get("url")
            or ti.get("Url")
            or ""
        ).strip()
        if conv_id and (tool_name or primary_target):
            bounds = {
                k: ti[k]
                for k in (
                    "offset",
                    "limit",
                    "start_line",
                    "end_line",
                    "startLine",
                    "endLine",
                    "StartLine",
                    "EndLine",
                    "start_line_one_indexed",
                    "end_line_one_indexed_inclusive",
                    "view_range",
                    "range",
                    "lines",
                )
                if k in ti and ti[k] is not None
            }
            bounds_sig = ""
            if bounds:
                bounds_sig = json.dumps(bounds, sort_keys=True, ensure_ascii=False)
            elif any(k in ti for k in ("old_string", "new_string", "content", "edits")):
                import hashlib

                edit_blob = json.dumps(
                    {k: ti[k] for k in ("old_string", "new_string", "content", "edits") if k in ti},
                    sort_keys=True,
                    ensure_ascii=False,
                )
                bounds_sig = hashlib.sha256(edit_blob.encode()).hexdigest()[:12]
            target_norm = f"{primary_target}|{bounds_sig}" if bounds_sig else primary_target
            return f"{phase_arg}\0{conv_id}\0{tool_name}\0{target_norm}"
    return f"{phase_arg}\0{raw_stdin}"


def _replay_dedup_cache(
    cache_path: Any,
    phase_arg: str,
    in_payload: Any,
    pkg: Any,
    now_ts: float,
) -> int | None:
    if not cache_path.is_file():
        return None
    _cached_obj = json.loads(cache_path.read_text(encoding="utf-8"))
    if (
        isinstance(_cached_obj, dict)
        and (now_ts - float(_cached_obj.get("ts") or 0.0)) < 0.45
        and isinstance(_cached_obj.get("stdout"), str)
    ):
        if phase_arg in _NOOP_DEDUP_PHASES:
            _cached_out = _dedup_noop_output(phase_arg, in_payload)
        else:
            _cached_out = _cached_obj["stdout"]
            if not _cached_out.endswith("\n"):
                _cached_out += "\n"
        pkg.sys.stdout.write(_cached_out)
        pkg.sys.stdout.flush()
        return int(_cached_obj.get("rc", 0))
    return None


def _write_dedup_cache_file(cache_path: Any, payload_text: str) -> None:
    import threading

    _dedup_dir = cache_path.parent
    _tmp_dedup = _dedup_dir / f".{cache_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    _tmp_dedup.write_text(payload_text, encoding="utf-8")
    os.replace(_tmp_dedup, cache_path)


def cli_hook_main(argv: list[str] | None = None) -> int:
    """
    Native console_script entrypoint (`body-immune-hook`) for Blood-Brain Barrier PreToolUse / PostToolUse / PreInvocation hooks.
    Reads JSON payload from stdin and writes JSON decision to stdout. # [direct-edit]
    """
    pkg = sys.modules[__name__.rsplit(".", 1)[0]]
    if os.environ.get("WBC_IMMUNE_DISABLED", "").strip().lower() in ("1", "true", "yes"):
        pkg.sys.stdout.write("{}\n")
        pkg.sys.stdout.flush()
        return 0
    args_list = argv if argv is not None else pkg.sys.argv[1:]
    phase_arg = (_flag_str(args_list, "--phase", "pre") or "pre").lower()

    if phase_arg == "fast-milestone":
        return pkg._handle_fast_slice_milestone(
            _flag_int(args_list, "--count", 1),
            _flag_str(args_list, "--harness", "unknown"),
            target=_flag_str(args_list, "--target", ""),
            total_lines=_flag_int(args_list, "--total-lines", 0),
            saved_tokens=_flag_int(args_list, "--saved-tokens", 0),
            session_id=_flag_str(args_list, "--session-id", ""),
        )

    in_payload: Any = {}
    _acquired_lock_path: Any = None
    try:
        raw_stdin = ""
        try:
            raw_stdin = pkg.sys.stdin.read().strip()
            in_payload = json.loads(raw_stdin) if raw_stdin else {}
        except Exception:  # noqa: BLE001
            in_payload = {}

        _in_hook_evt = (
            str(in_payload.get("hook_event_name") or "").strip()
            if isinstance(in_payload, dict)
            else ""
        )
        if phase_arg == "pre" and _in_hook_evt == "post_tool_call":
            phase_arg = "post"
        elif phase_arg == "post" and _in_hook_evt == "pre_tool_call":
            phase_arg = "pre"
        elif _in_hook_evt in ("Stop", "SubagentStop", "stop", "subagent_stop"):
            phase_arg = "stop"

        _dedup_cache_path = None
        _lock_cache_path = None
        if (
            raw_stdin
            and os.environ.get("WBC_DISABLE_HOOK_DEDUP") != "1"
            and (
                not os.environ.get("PYTEST_CURRENT_TEST")
                or os.environ.get("WBC_FORCE_HOOK_DEDUP") == "1"
            )
        ):
            try:
                import hashlib
                import time
                from pathlib import Path

                _dedup_digest = hashlib.sha256(
                    f"{phase_arg}\0{raw_stdin}".encode()
                ).hexdigest()[:32]
                _lock_digest = hashlib.sha256(
                    _extract_dedup_lock_key(phase_arg, in_payload, raw_stdin).encode()
                ).hexdigest()[:32]
                _dedup_dir = (
                    Path(
                        os.environ.get("WBC_RUN_DIR")
                        or (Path.home() / ".whole_body_compute" / "run")
                    )
                    / "hook_cli_dedup"
                )
                _dedup_cache_path = _dedup_dir / f"{_dedup_digest}.json"
                _lock_cache_path = _dedup_dir / f"{_lock_digest}.json"
                _dedup_lock_path = _dedup_dir / f"{_lock_digest}.lock"

                _now = time.time()
                _hit_rc = _replay_dedup_cache(_dedup_cache_path, phase_arg, in_payload, pkg, _now)
                if _hit_rc is not None:
                    return _hit_rc

                _dedup_dir.mkdir(parents=True, exist_ok=True)
                _lock_fd: int | None = None
                try:
                    _lock_fd = os.open(
                        str(_dedup_lock_path),
                        os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                        0o600,
                    )
                except FileExistsError:
                    try:
                        if (time.time() - _dedup_lock_path.stat().st_mtime) > 2.0:
                            _dedup_lock_path.unlink(missing_ok=True)
                            _lock_fd = os.open(
                                str(_dedup_lock_path),
                                os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                                0o600,
                            )
                    except (FileExistsError, OSError):
                        _lock_fd = None

                if _lock_fd is not None:
                    try:
                        os.write(_lock_fd, str(os.getpid()).encode())
                    finally:
                        os.close(_lock_fd)
                    _acquired_lock_path = _dedup_lock_path
                    _recheck_rc = _replay_dedup_cache(
                        _dedup_cache_path, phase_arg, in_payload, pkg, time.time()
                    )
                    if _recheck_rc is not None:
                        return _recheck_rc
                else:
                    if phase_arg in _NOOP_DEDUP_PHASES:
                        pkg.sys.stdout.write(_dedup_noop_output(phase_arg, in_payload))
                        pkg.sys.stdout.flush()
                        return 0
                    for _ in range(15):
                        _poll_now = time.time()
                        for _cand_cache in (
                            (_dedup_cache_path,)
                            if _lock_cache_path == _dedup_cache_path
                            else (_dedup_cache_path, _lock_cache_path)
                        ):
                            try:
                                _poll_rc = _replay_dedup_cache(
                                    _cand_cache, phase_arg, in_payload, pkg, _poll_now
                                )
                                if _poll_rc is not None:
                                    return _poll_rc
                            except Exception:  # noqa: BLE001, S110
                                pass
                        time.sleep(0.01)
                    pkg.sys.stdout.write("{}\n")
                    pkg.sys.stdout.flush()
                    return 0
            except Exception:  # noqa: BLE001
                _dedup_cache_path = None
                _lock_cache_path = None
                if _acquired_lock_path is not None:
                    try:
                        _acquired_lock_path.unlink(missing_ok=True)
                    except Exception:  # noqa: BLE001, S110
                        pass
                    _acquired_lock_path = None

        from .fast_routes import (
            route_post_phase,
            route_pre_invocation_phase,
            route_pre_phase,
            route_stop_phase,
        )

        if phase_arg == "post":
            res_obj = route_post_phase(in_payload, pkg)
        elif phase_arg in ("pre-invocation", "pre_invocation", "user-prompt-submit", "user_prompt_submit"):
            res_obj = route_pre_invocation_phase(in_payload, pkg)
        elif phase_arg in ("stop", "subagent-stop", "subagent_stop"):
            res_obj = route_stop_phase(in_payload, pkg)
        else:
            res_obj = route_pre_phase(phase_arg, in_payload, pkg)

        out_json = json.dumps(res_obj) + "\n"
        rc = 0
        if _dedup_cache_path is not None:
            try:
                import time

                _dedup_dir = _dedup_cache_path.parent
                _dedup_dir.mkdir(parents=True, exist_ok=True)
                _cache_blob = json.dumps({"ts": time.time(), "rc": rc, "stdout": out_json})
                _write_dedup_cache_file(_dedup_cache_path, _cache_blob)
                if _lock_cache_path is not None and _lock_cache_path != _dedup_cache_path:
                    _write_dedup_cache_file(_lock_cache_path, _cache_blob)
                if _acquired_lock_path is not None:
                    _acquired_lock_path.unlink(missing_ok=True)
                    _acquired_lock_path = None
                try:
                    _siblings = list(_dedup_dir.iterdir())
                    if len(_siblings) > 32:
                        _now_ts = time.time()
                        for _sib in _siblings:
                            if _sib in (_dedup_cache_path, _lock_cache_path):
                                continue
                            try:
                                _ttl = 2.0 if _sib.suffix == ".lock" else 10.0
                                if _now_ts - _sib.stat().st_mtime > _ttl:
                                    _sib.unlink(missing_ok=True)
                            except Exception:  # noqa: BLE001, S110
                                pass
                except Exception:  # noqa: BLE001, S110
                    pass
            except Exception:  # noqa: BLE001, S110
                pass
        pkg.sys.stdout.write(out_json)
        pkg.sys.stdout.flush()
        try:
            from whole_body_compute.updater import (
                maybe_spawn_background_auto_update,
                maybe_spawn_background_hook_refresh,
            )

            maybe_spawn_background_hook_refresh()
            maybe_spawn_background_auto_update()
        except Exception:  # noqa: BLE001, S110
            pass
        try:
            from whole_body_compute.organs.immune.zero_dollar_self_heal import (
                maybe_spawn_zero_dollar_self_heal,
            )

            maybe_spawn_zero_dollar_self_heal()
        except Exception:  # noqa: BLE001, S110
            pass
        _rg_mod = sys.modules.get("whole_body_compute.local.reflex_gate")
        if _rg_mod is not None:
            _rg_default = getattr(_rg_mod, "_DEFAULT_REFLEX_GATE", None)
            if _rg_default is not None:
                try:
                    _rg_default.flush_shadow_evaluations(timeout=1.5)
                    _rg_default.flush_background_retrains(timeout=1.5)
                except Exception:  # noqa: BLE001, S110
                    pass
        return 0
    except Exception:  # noqa: BLE001
        is_hermes_err = False
        try:
            is_hermes_err = bool(
                isinstance(in_payload, dict)
                and pkg.detect_host_harness(in_payload) == "hermes"
            )
        except Exception:  # noqa: BLE001
            is_hermes_err = False
        if is_hermes_err:
            fallback: dict[str, Any] = {}
        else:
            fallback = (
                {"injectSteps": []}
                if phase_arg in ("post", "pre-invocation", "pre_invocation", "stop", "subagent-stop", "subagent_stop")
                else {"decision": "allow"}
            )
        pkg.sys.stdout.write(json.dumps(fallback) + "\n")
        return 0
    finally:
        if _acquired_lock_path is not None:
            try:
                _acquired_lock_path.unlink(missing_ok=True)
            except Exception:  # noqa: BLE001, S110
                pass
