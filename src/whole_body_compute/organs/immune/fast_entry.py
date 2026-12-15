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


def cli_hook_main(argv: list[str] | None = None) -> int:
    """
    Native console_script entrypoint (`body-immune-hook`) for Blood-Brain Barrier PreToolUse / PostToolUse / PreInvocation hooks.
    Reads JSON payload from stdin and writes JSON decision to stdout. # [direct-edit]
    """
    pkg = sys.modules[__name__.rsplit(".", 1)[0]]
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
                _dedup_dir = (
                    Path(
                        os.environ.get("WBC_RUN_DIR")
                        or (Path.home() / ".whole_body_compute" / "run")
                    )
                    / "hook_cli_dedup"
                )
                _dedup_cache_path = _dedup_dir / f"{_dedup_digest}.json"
                if _dedup_cache_path.is_file():
                    _cached_obj = json.loads(_dedup_cache_path.read_text(encoding="utf-8"))
                    if (
                        isinstance(_cached_obj, dict)
                        and (time.time() - float(_cached_obj.get("ts") or 0.0)) < 0.45
                        and isinstance(_cached_obj.get("stdout"), str)
                    ):
                        if phase_arg in (
                            "post",
                            "pre-invocation",
                            "pre_invocation",
                            "user-prompt-submit",
                            "user_prompt_submit",
                            "stop",
                            "subagent-stop",
                            "subagent_stop",
                        ):
                            _is_claude_or_hermes = isinstance(in_payload, dict) and (
                                "hook_event_name" in in_payload
                                or "hookEventName" in in_payload
                                or "transcript_path" in in_payload
                                or in_payload.get("harness") == "hermes"
                            )
                            _cached_out = (
                                "{}\n" if _is_claude_or_hermes else '{"injectSteps": []}\n'
                            )
                        else:
                            _cached_out = _cached_obj["stdout"]
                            if not _cached_out.endswith("\n"):
                                _cached_out += "\n"
                        pkg.sys.stdout.write(_cached_out)
                        pkg.sys.stdout.flush()
                        return int(_cached_obj.get("rc", 0))
            except Exception:  # noqa: BLE001
                _dedup_cache_path = None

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
                import threading
                import time

                _dedup_dir = _dedup_cache_path.parent
                _dedup_dir.mkdir(parents=True, exist_ok=True)
                _tmp_dedup = (
                    _dedup_dir
                    / f".{_dedup_cache_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
                )
                _tmp_dedup.write_text(
                    json.dumps({"ts": time.time(), "rc": rc, "stdout": out_json}),
                    encoding="utf-8",
                )
                os.replace(_tmp_dedup, _dedup_cache_path)
                try:
                    _siblings = list(_dedup_dir.iterdir())
                    if len(_siblings) > 32:
                        _now_ts = time.time()
                        for _sib in _siblings:
                            if _sib == _dedup_cache_path:
                                continue
                            try:
                                if _now_ts - _sib.stat().st_mtime > 10.0:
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
