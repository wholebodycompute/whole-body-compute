"""SBFL fault localization validation and execution mixin for Local Agents MCP."""

from __future__ import annotations

import logging
import os
import re
import shlex
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from whole_body_compute.local.run_events import _sanitize_text, _sanitize_value
from whole_body_compute.mcp.local_agents_pro.constants import (
    _SBFL_DANGEROUS_PYTEST_FLAGS,
    _SBFL_DISALLOWED_UV_FLAGS,
    _SBFL_INLINE_INTERP_FLAGS,
    _SBFL_SAFE_PYTEST_VALUE_FLAGS,
    _SBFL_SHELL_METACHARS,
    MAX_SCOUT_PAYLOAD_BYTES,
    SCOUT_VALID_BUDGETS,
)


class ScoutSBFLMixin:
    """Zero-cost SBFL command validation, request dispatch, and localization."""

    if TYPE_CHECKING:
        def _get_allowed_scout_roots(self) -> tuple[Path, ...]: ...

        def _check_path_boundaries(
            self,
            resolved: Path,
            raw_display: str,
            roots: tuple[Path, ...],
        ) -> tuple[str | None, str | None]: ...

        def _validate_scout_path(self, raw_path: str) -> tuple[Path | None, str | None, str | None]: ...

        @staticmethod
        def _fit_scout_payload(
            text_output: str,
            structured: dict[str, Any],
            *,
            max_bytes: int = MAX_SCOUT_PAYLOAD_BYTES,
            is_error: bool = False,
        ) -> dict[str, Any]: ...

    def _validate_mcp_sbfl_command(
        self,
        cmd: str,
        *,
        resolved_root: Path,
        pytest_only: bool,
    ) -> tuple[str | None, str | None]:
        from whole_body_compute.local.sbfl import (
            _ENV_ASSIGN_RE,
            _extract_pytest_args,
            _is_blocked_sbfl_env_key,
            _is_pytest_invocation,
        )
        from whole_body_compute.organs.immune_vascular_monitor import (
            VascularTrafficMonitor,
        )

        raw = str(cmd or "")
        stripped = raw.strip()
        if not stripped:
            return "invalid_command", "SBFL command must not be empty."
        if any(ch in raw for ch in ("\x00", "\n", "\r")):
            return "invalid_command", "SBFL command contains disallowed control characters."
        for meta in _SBFL_SHELL_METACHARS:
            if meta in raw:
                return (
                    "shell_metachar_denied",
                    f"SBFL command contains disallowed shell metacharacter '{meta}'.",
                )

        try:
            tokens = shlex.split(stripped)
        except ValueError as exc:
            return "invalid_command", f"Malformed SBFL command quoting: {_sanitize_text(str(exc))}"
        if not tokens:
            return "invalid_command", "SBFL command must not be empty."

        idx = 0
        while idx < len(tokens):
            m = _ENV_ASSIGN_RE.match(tokens[idx])
            if not m or "/" in m.group(1):
                break
            env_key = m.group(1)
            if _is_blocked_sbfl_env_key(env_key):
                return (
                    "unsafe_env_denied",
                    f"Blocked unsafe environment override '{_sanitize_text(env_key)}' in SBFL command.",
                )
            idx += 1

        vasc_res = VascularTrafficMonitor.inspect_shell_command(
            stripped, record_antigen_on_block=False
        )
        if not vasc_res.get("allowed", True):
            return "blocked_command", str(
                vasc_res.get("reason") or "SBFL command blocked by VascularTrafficMonitor."
            )

        rest_tokens = list(tokens[idx:])
        if not rest_tokens:
            return "invalid_command", "SBFL command is missing an executable target."

        if len(rest_tokens) >= 2 and Path(rest_tokens[0]).name == "uv" and rest_tokens[1] == "run":
            rest_tokens = rest_tokens[2:]
            while rest_tokens and rest_tokens[0].startswith("-"):
                uv_flag = rest_tokens.pop(0)
                uv_flag_name = uv_flag.split("=", 1)[0]
                if uv_flag_name in _SBFL_DISALLOWED_UV_FLAGS:
                    return (
                        "unsafe_flag_denied",
                        f"Disallowed `uv run` flag '{_sanitize_text(uv_flag_name)}' in SBFL command.",
                    )
            if not rest_tokens:
                return "invalid_command", "SBFL command after `uv run` is missing an executable target."

        roots = self._get_allowed_scout_roots()
        is_pytest = _is_pytest_invocation(rest_tokens, resolved_root)
        if pytest_only and not is_pytest:
            return (
                "readonly_exec_denied",
                (
                    "local_scout only supports pytest localization when pytest_only=True."
                ),
            )

        if is_pytest:
            pytest_args = _extract_pytest_args(rest_tokens)
            i = 0
            while i < len(pytest_args):
                arg = pytest_args[i]
                if arg in _SBFL_SAFE_PYTEST_VALUE_FLAGS:
                    i += 2
                    continue
                if arg.startswith("-"):
                    flag_name = arg.split("=", 1)[0]
                    if flag_name in _SBFL_DANGEROUS_PYTEST_FLAGS or (
                        not arg.startswith("--") and arg[:2] in {"-c", "-o", "-p"}
                    ):
                        return (
                            "unsafe_flag_denied",
                            f"Disallowed pytest flag '{_sanitize_text(arg)}' in SBFL command.",
                        )
                    i += 1
                    continue

                target_part = arg.split("::", 1)[0]
                cand = Path(os.path.expanduser(target_part))
                try:
                    resolved_arg = (
                        cand if cand.is_absolute() else (resolved_root / cand)
                    ).resolve()
                except (OSError, RuntimeError, ValueError) as exc:
                    return (
                        "invalid_path",
                        f"Could not resolve SBFL target path: {_sanitize_text(str(exc))}",
                    )
                err_code, err_msg = self._check_path_boundaries(resolved_arg, target_part, roots)
                if err_code:
                    return err_code, err_msg
                i += 1
            return None, None

        head = rest_tokens[0]
        head_base = Path(head).name
        is_shell_interp = head_base in {"bash", "sh", "zsh", "dash", "ksh"}
        is_python_interp = head_base == "python" or bool(
            re.match(r"^python3(?:\.\d+)?$", head_base)
        )
        is_other_interp = head_base in {"osascript", "node", "perl", "ruby"}
        script_arg: str | None = None
        if is_shell_interp or is_python_interp or is_other_interp:
            skip_next_interp_val = False
            for tok in rest_tokens[1:]:
                if skip_next_interp_val:
                    skip_next_interp_val = False
                    continue
                if tok == "--":
                    continue
                if tok.startswith("-"):
                    flag_name = tok.split("=", 1)[0]
                    if flag_name in _SBFL_INLINE_INTERP_FLAGS or (
                        not tok.startswith("--") and tok[:2] in {"-c", "-e"}
                    ):
                        return (
                            "unsafe_exec_denied",
                            f"Inline interpreter flag '{_sanitize_text(tok)}' is not permitted in local_scout.",
                        )
                    if is_python_interp and (flag_name == "-m" or tok.startswith("-m")):
                        return (
                            "unsafe_exec_denied",
                            "Module execution `-m` is not permitted for non-pytest local_scout; pass a workspace script path.",
                        )
                    if is_python_interp and flag_name in {"-W", "-X"}:
                        skip_next_interp_val = True
                    continue
                script_arg = tok
                break
            if script_arg is None:
                return (
                    "unsafe_exec_denied",
                    "Interpreter invocation in local_scout requires an existing workspace script file.",
                )
        else:
            script_arg = head

        cand = Path(os.path.expanduser(script_arg))
        cand_for_root = cand if cand.is_absolute() else (resolved_root / cand)
        resolved_script, err_code, err_msg = self._validate_scout_path(str(cand_for_root))
        if err_code or resolved_script is None:
            if err_code == "not_found":
                return (
                    "unsafe_exec_denied",
                    f"Target script for local_scout must be an existing file inside allowed workspace roots ({_sanitize_text(script_arg)}).",
                )
            return err_code, err_msg
        if not resolved_script.is_file():
            return (
                "unsafe_exec_denied",
                f"Target script for local_scout must be an existing file inside allowed workspace roots ({_sanitize_text(script_arg)}).",
            )
        return None, None

    @staticmethod
    def _sbfl_error_response(
        err_code: str,
        err_msg: str,
        localize_cmd: str,
    ) -> dict[str, Any]:
        return {
            "isError": True,
            "content": [{"type": "text", "text": _sanitize_text(err_msg)}],
            "structuredContent": _sanitize_value(
                {
                    "error": err_code,
                    "mode": "localize",
                    "status": "sbfl_error",
                    "localize_cmd": localize_cmd,
                    "suspects": [],
                }
            ),
        }

    def _run_mcp_sbfl_request(
        self,
        args: dict[str, Any],
        *,
        pytest_only: bool,
    ) -> dict[str, Any]:
        raw_target = str(args.get("target") or "").strip()
        localize_cmd = str(args.get("localize_cmd") or "").strip()
        raw_budget = str(args.get("budget") or "auto").strip().lower()
        budget = raw_budget if raw_budget in SCOUT_VALID_BUDGETS else "auto"

        max_tokens: int | None = None
        if args.get("max_tokens") is not None:
            try:
                max_tokens = max(100, min(16_000, int(args["max_tokens"])))
            except (TypeError, ValueError):
                return {
                    "isError": True,
                    "content": [{"type": "text", "text": "Invalid max_tokens: expected integer."}],
                    "structuredContent": {"error": "invalid_max_tokens"},
                }

        if not localize_cmd:
            return self._sbfl_error_response(
                "invalid_command",
                "Missing required argument: localize_cmd.",
                localize_cmd,
            )

        raw_pass = args.get("pass_cmd")
        pass_cmd: str | list[str] | None = None
        if isinstance(raw_pass, (list, tuple)):
            parsed_pass = [str(item).strip() for item in raw_pass if str(item).strip()]
            pass_cmd = parsed_pass or None
        elif isinstance(raw_pass, str) and raw_pass.strip():
            pass_cmd = raw_pass.strip()

        raw_top_k = args.get("top_k")
        try:
            top_k = max(1, min(20, int(raw_top_k))) if raw_top_k is not None else 6
        except (TypeError, ValueError):
            top_k = 6

        if raw_target:
            resolved_target, err_code, err_msg = self._validate_scout_path(raw_target)
            if err_code or resolved_target is None:
                return {
                    "isError": True,
                    "content": [{"type": "text", "text": err_msg or "Invalid target path."}],
                    "structuredContent": {"error": err_code or "invalid_path"},
                }
            resolved_root = resolved_target if resolved_target.is_dir() else resolved_target.parent
        else:
            roots = self._get_allowed_scout_roots()
            cwd_res = Path.cwd().resolve()
            resolved_root = (
                cwd_res
                if any(cwd_res == r or cwd_res.is_relative_to(r) for r in roots)
                else (roots[0] if roots else cwd_res)
            )

        err_code, err_msg = self._validate_mcp_sbfl_command(
            localize_cmd,
            resolved_root=resolved_root,
            pytest_only=pytest_only,
        )
        if err_code:
            return self._sbfl_error_response(
                err_code,
                err_msg or "Invalid SBFL command.",
                localize_cmd,
            )

        if pass_cmd is not None:
            pass_entries = [pass_cmd] if isinstance(pass_cmd, str) else list(pass_cmd)
            for pcmd in pass_entries:
                p_err_code, p_err_msg = self._validate_mcp_sbfl_command(
                    pcmd,
                    resolved_root=resolved_root,
                    pytest_only=pytest_only,
                )
                if p_err_code:
                    return self._sbfl_error_response(
                        p_err_code,
                        p_err_msg or "Invalid SBFL pass_cmd.",
                        localize_cmd,
                    )

        return self._tool_local_scout_localize(
            localize_cmd=localize_cmd,
            pass_cmd=pass_cmd,
            resolved_root=resolved_root,
            top_k=top_k,
            budget=budget,
            max_tokens=max_tokens,
        )

    def _tool_local_scout_localize(
        self,
        *,
        localize_cmd: str,
        pass_cmd: str | list[str] | None,
        resolved_root: Path,
        top_k: int,
        budget: str = "auto",
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Run zero-cost SBFL localization + batch AST symbol slicing."""
        t0 = time.perf_counter()

        try:
            from whole_body_compute.local.scout import scout_localize  # type: ignore[attr-defined]
        except ImportError:
            scout_localize = None

        report_dict: dict[str, Any] = {}
        slice_entries: dict[str, Any] = {}
        formatted = ""
        raw_tok = 0
        out_tok = 0
        saved_tok = 0
        sav_pct = 0.0
        used_scout_localize = False
        sbfl_exception_err = ""

        if callable(scout_localize):
            try:
                loc_out = scout_localize(
                    localize_cmd,
                    pass_cmd=pass_cmd,
                    repo_root=resolved_root,
                    top_k=top_k,
                    budget=budget,
                    max_tokens=max_tokens,
                )
                if isinstance(loc_out, dict):
                    if loc_out.get("status") == "error" or loc_out.get("error"):
                        sbfl_exception_err = str(
                            loc_out.get("error")
                            or loc_out.get("reason")
                            or "SBFL localization failed."
                        ).strip()
                        used_scout_localize = True
                    else:
                        raw_report = loc_out.get("report")
                        if isinstance(raw_report, dict):
                            report_dict = raw_report
                        elif hasattr(raw_report, "to_dict"):
                            report_dict = raw_report.to_dict()
                        raw_slices = loc_out.get("slices")
                        if isinstance(raw_slices, dict):
                            slice_entries = raw_slices
                        elif isinstance(loc_out.get("slice_result"), dict):
                            maybe_s = loc_out["slice_result"].get("slices")
                            if isinstance(maybe_s, dict):
                                slice_entries = maybe_s
                        formatted = str(loc_out.get("formatted") or loc_out.get("text") or "")
                        raw_tok = int(loc_out.get("raw_full_tokens") or 0)
                        out_tok = int(loc_out.get("emitted_tokens") or 0)
                        saved_tok = int(loc_out.get("tokens_saved") or 0)
                        sav_pct = float(loc_out.get("savings_pct") or 0.0)
                        used_scout_localize = bool(
                            report_dict or loc_out.get("status") == "skipped"
                        )
            except Exception as exc:  # noqa: BLE001
                logging.getLogger("whole_body_compute.mcp.local_agents_server").debug(
                    "scout_localize fallback to direct run_sbfl: %s", exc
                )
                report_dict = {}
                formatted = ""

        if not used_scout_localize:
            try:
                from whole_body_compute.local.sbfl import run_sbfl
                from whole_body_compute.local.symbols import extract_batch_symbol_slices

                report = run_sbfl(
                    localize_cmd,
                    pass_cmd=pass_cmd,
                    repo_root=resolved_root,
                    top_k=top_k,
                )
                report_dict = report.to_dict()
                slice_res: dict[str, Any] = {}
                if report.slice_specs:
                    slice_res = extract_batch_symbol_slices(
                        report.slice_specs,
                        root_dir=resolved_root,
                    )
                raw_slices = slice_res.get("slices")
                if isinstance(raw_slices, dict):
                    slice_entries = raw_slices
                header = report.format_header()
                slice_text = str(slice_res.get("formatted", "") or "").strip()
                formatted = f"{header}\n\n{slice_text}" if slice_text else header
            except Exception as exc:  # noqa: BLE001
                sbfl_exception_err = f"{type(exc).__name__}: {exc}"
                report_dict = {}
                slice_entries = {}
                formatted = ""

        suspects = report_dict.get("suspects", [])
        if not isinstance(suspects, list):
            suspects = []
        error_summary = str(report_dict.get("error_summary") or "").strip()
        timed_out = bool(report_dict.get("timed_out", False))

        if sbfl_exception_err or (not suspects and (error_summary or timed_out)):
            loc_status = "sbfl_error"
            err_msg = sbfl_exception_err or error_summary or "SBFL localization timed out."
            is_error = True
            formatted = f"SBFL localization error for `{localize_cmd}`: {err_msg}"
        elif not suspects:
            loc_status = "sbfl_empty"
            err_msg = ""
            is_error = False
            if not formatted.strip():
                formatted = f"No SBFL suspects captured for `{localize_cmd}`."
        else:
            loc_status = "ok"
            err_msg = ""
            is_error = False

        truncated = False
        if max_tokens is not None:
            char_cap = max(400, max_tokens * 4)
            if len(formatted) > char_cap:
                formatted = formatted[:char_cap] + "\n... [truncated to max_tokens budget]"
                truncated = True

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        compact_slices: list[dict[str, Any]] = []
        for spec_key, info in slice_entries.items():
            if not isinstance(info, dict):
                continue
            compact_slices.append(
                {
                    "spec": spec_key,
                    "status": info.get("status"),
                    "type": info.get("type"),
                    "symbol": info.get("symbol"),
                    "start_line": info.get("start_line"),
                    "end_line": info.get("end_line"),
                    "line_count": info.get("line_count"),
                    "reason": info.get("reason"),
                }
            )

        if not out_tok and formatted:
            out_tok = max(1, len(formatted) // 4)
        sbfl_mode = str(report_dict.get("mode") or "")
        structured = {
            "mode": "localize",
            "status": loc_status,
            "sbfl_mode": sbfl_mode,
            "repo_root": str(resolved_root),
            "localize_cmd": str(report_dict.get("localize_cmd") or localize_cmd),
            "pass_cmd": report_dict.get("pass_cmd"),
            "error": err_msg,
            "total_failing": int(report_dict.get("total_failing") or 0),
            "total_passing": int(report_dict.get("total_passing") or 0),
            "elapsed_ms": report_dict.get("elapsed_ms", latency_ms),
            "latency_ms": latency_ms,
            "suspects": suspects,
            "slice_specs": report_dict.get("slice_specs", []),
            "slices": compact_slices,
            "error_summary": error_summary,
            "timed_out": timed_out,
            "model_name": f"deterministic-sbfl [{sbfl_mode or 'sbfl'}]",
            "is_local": True,
            "input_tokens_est": raw_tok,
            "output_tokens": out_tok,
            "tokens_saved": saved_tok,
            "savings_pct": sav_pct,
            "truncated": truncated,
        }
        return self._fit_scout_payload(
            formatted,
            structured,
            max_bytes=MAX_SCOUT_PAYLOAD_BYTES,
            is_error=is_error,
        )
