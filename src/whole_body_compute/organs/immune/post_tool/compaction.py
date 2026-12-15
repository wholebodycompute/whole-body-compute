"""PostToolUse stdout compaction, local venv hint, idle shadow dispatch, and Docker table compactor."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shlex
import stat
import tempfile
from pathlib import Path
from typing import Any

from whole_body_compute._lazy_regex import lazy_compile
from whole_body_compute.core.env import (
    wbc_bool_env,
    wbc_data_dir,
    wbc_is_headless,
    wbc_is_testing,
    wbc_path_env,
)

from ..state import WRITE_EDIT_TOOL_NAMES, _is_sensitive_credential_path
from ..streak_state import _get_bbb_streak_file, _is_fast_skip_edit_offload


def _detect_local_venv_hint(
    args: dict[str, Any],
    raw_resp_text: str,
    payload: dict[str, Any],
) -> str | None:
    """
    Detect when a shell command fails due to a missing tool/module while an unused
    local `.venv` or `venv` exists in the target directory, and return a 1-line hint.
    """
    cmd_str = str(args.get("CommandLine") or args.get("command") or args.get("cmd") or "").strip()
    if not cmd_str or not raw_resp_text:
        return None

    cmd_lower = cmd_str.lower()
    if ".venv/bin/" in cmd_lower or "venv/bin/" in cmd_lower or "bin/activate" in cmd_lower:
        return None

    resp_lower = raw_resp_text.lower()
    python_tools = ("pytest", "python3", "python", "ruff", "mypy", "pip", "flake8", "black", "isort")
    has_missing_signal = any(
        sig in resp_lower
        for sig in (
            "command not found",
            "no module named",
            "modulenotfounderror",
            "executable file not found",
            "is not recognized",
        )
    )
    if not has_missing_signal and (
        ("not found" in resp_lower and any(re.search(rf"\b{t}\b", cmd_lower) for t in python_tools))
        or (
            any(probe in cmd_lower for probe in ("which pytest", "which python", "command -v pytest", "command -v python"))
            and ("exited with code 1" in resp_lower or not raw_resp_text.strip())
        )
    ):
        has_missing_signal = True
    if not has_missing_signal:
        return None

    candidate_dirs: list[Path] = []
    for m_cd in re.finditer(r"""(?:^|&&|;|\|\|)\s*cd\s+(?:"([^"]+)"|'([^']+)'|([^\s;&|]+))""", cmd_str):
        cd_raw = m_cd.group(1) or m_cd.group(2) or m_cd.group(3)
        if cd_raw:
            candidate_dirs.append(Path(cd_raw))

    for key in ("Cwd", "cwd"):
        if args.get(key):
            candidate_dirs.append(Path(str(args[key])))

    for ws in payload.get("workspacePaths") or []:
        if ws:
            candidate_dirs.append(Path(str(ws)))

    seen: set[str] = set()
    for cand in candidate_dirs:
        try:
            cand_resolved = cand.resolve()
        except Exception:  # noqa: BLE001
            cand_resolved = cand
        cand_key = str(cand_resolved)
        if cand_key in seen or not cand_resolved.is_dir():
            continue
        seen.add(cand_key)

        for venv_name in (".venv", "venv"):
            bin_dir = cand_resolved / venv_name / "bin"
            if not bin_dir.is_dir():
                continue
            avail = [t for t in python_tools if os.access(bin_dir / t, os.X_OK)]
            if not avail:
                continue
            preferred = next((t for t in avail if re.search(rf"\b{t}\b", cmd_lower)), avail[0])
            tools_preview = ", ".join(f"{venv_name}/bin/{t}" for t in avail[:3])
            return (
                f"[⚡ Blood-Brain Barrier Local Venv Hint]: Found `{venv_name}/bin` in `{cand_resolved}` "
                f"({tools_preview}). Run `{venv_name}/bin/{preferred}` directly instead of probing system Python."
            )
    return None


_AMBIGUOUS_STDOUT_WARNING_RE = lazy_compile(
    r"\b(?:warning|warnings|warn|deprecated|deprecationwarning|userwarning|runtimewarning|"
    r"futurewarning|syntaxwarning|flaky|skipped|xfail)\b",
    re.IGNORECASE,
)


def _extract_shell_stdout_and_exit_zero(tool_resp: Any) -> tuple[str, bool]:
    """
    Extract unwrapped shell stdout/stderr text and determine whether the command exited 0.
    """
    exit_zero: bool | None = None
    if isinstance(tool_resp, dict):
        for rk in ("exitCode", "exit_code", "returncode"):
            if rk in tool_resp and tool_resp.get(rk) is not None:
                with contextlib.suppress(Exception):
                    exit_zero = int(tool_resp[rk]) == 0
                break
        parts: list[str] = []
        for k in ("output", "stdout", "result", "content", "stderr"):
            v = tool_resp.get(k)
            if isinstance(v, str) and v.strip():
                parts.append(v)
        out_text = "\n".join(parts) if parts else json.dumps(tool_resp)
    elif isinstance(tool_resp, (bytes, bytearray)):
        out_text = bytes(tool_resp).decode("utf-8", errors="replace")
    else:
        out_text = str(tool_resp or "")

    if exit_zero is None:
        m_rc = re.search(r"Command exited with code\s+(-?\d+)", out_text)
        if m_rc:
            exit_zero = int(m_rc.group(1)) == 0
        elif re.search(r"\b(?:FAILED|ERRORS|Traceback \(most recent call last\)|panicked at )\b", out_text):
            exit_zero = False
        else:
            exit_zero = True

    return out_text, bool(exit_zero)


def _evaluate_stdout_compaction_reflex(
    command: str,
    effective_resp: Any,
    payload: dict[str, Any],
    args: dict[str, Any],
    eff_line_cap: int,
    eff_byte_cap: int,
    step_idx: int = 0,
    conv_id: str = "",
    audit_log_path: Path | str | None = None,
    thermal_state: str | None = None,
) -> Any | None:
    """
    Evaluate and record the `stdout_compaction` SpinalReflexGate on `PostToolUse` shell commands
    that exit `0` with large/ambiguous warning output.
    Returns `ReflexDecision` when triggered, or `None` otherwise.
    """
    cmd_str = (command or "").strip()
    if not cmd_str or effective_resp is None:
        return None
    out_text, exited_zero = _extract_shell_stdout_and_exit_zero(effective_resp)
    if not exited_zero or not out_text:
        return None

    byte_len = len(out_text.encode("utf-8", errors="replace"))
    lines = out_text.splitlines()
    total_lines = len(lines)
    if total_lines <= eff_line_cap and byte_len <= eff_byte_cap:
        return None

    warning_hits = len(_AMBIGUOUS_STDOUT_WARNING_RE.findall(out_text[:32768]))
    if len(out_text) > 32768:
        warning_hits += len(_AMBIGUOUS_STDOUT_WARNING_RE.findall(out_text[-16384:]))
    if warning_hits == 0:
        return None

    from whole_body_compute.local.reflex_gate import (
        build_structural_signals,
        embed_for_reflex_gate,
        get_default_reflex_gate,
        get_last_embed_backend,
        normalize_shell_command_signature,
        resolve_repo_key,
        scope_gate_id_for_backend,
    )

    repo_hint = str(args.get("Cwd") or args.get("cwd") or "").strip()
    if not repo_hint:
        ws_list = payload.get("workspacePaths") or []
        if ws_list:
            repo_hint = str(ws_list[0])
    if not repo_hint and not os.environ.get("PYTEST_CURRENT_TEST"):
        repo_hint = str(Path.cwd())

    repo_key = resolve_repo_key(repo_hint) if repo_hint else "__global__"
    cmd_sig = normalize_shell_command_signature(cmd_str)
    tail_sample = "\n".join(ln.strip()[:120] for ln in lines[-8:] if ln.strip())[:360]
    cmd_path_match = re.search(r"([A-Za-z0-9_./-]+\.(?:py|ts|tsx|js|jsx|rs|go))\b", cmd_str)
    cmd_target = cmd_path_match.group(1) if cmd_path_match else ""
    signals = build_structural_signals(
        target_path=cmd_target,
        raw_content=out_text[:16384],
        query_or_hint=cmd_str,
        file_lines=total_lines,
        symbol_count=warning_hits,
        is_test_or_log=True,
        turn_depth=int(step_idx or 0),
        conv_id=conv_id or None,
        streak_file=_get_bbb_streak_file(audit_log_path),
        thermal_override=thermal_state,
    )
    feats = embed_for_reflex_gate(
        f"shell_exit0_warn | {cmd_sig} | {tail_sample}",
        signals=signals,
    )
    scoped_gid = scope_gate_id_for_backend("stdout_compaction", get_last_embed_backend())
    return get_default_reflex_gate().record_pending_stdout_compaction(
        command=cmd_str,
        features=feats,
        repo_key=repo_key,
        gate_id=scoped_gid,
        session_id=conv_id,
    )


def _maybe_dispatch_idle_edit_shadow(
    *,
    tool_name: str,
    raw_edit_path: Any | None,
    args: dict[str, Any],
    payload: dict[str, Any],
    pre_info: dict[str, Any],
    conv_id: str,
    step_idx: int,
) -> bool:
    """
    Dispatch idle-only background `:9379` shadow eval on single-file edits (`<= 40` lines)
    when `WBC_ROUTER_SHADOW=1`. Never spawns unmocked live HTTP calls under headless/testing
    unless `WBC_ENABLE_EDIT_SHADOW_IN_TESTS=1`.
    """
    if not wbc_bool_env("WBC_ROUTER_SHADOW"):
        return False
    in_test_or_headless = wbc_is_testing(include_pytest=True) or wbc_is_headless()
    if in_test_or_headless and not wbc_bool_env("WBC_ENABLE_EDIT_SHADOW_IN_TESTS"):
        return False
    if not raw_edit_path or tool_name not in WRITE_EDIT_TOOL_NAMES:
        return False
    if pre_info.get("decision") == "deny":
        return False
    if tool_name == "developer__text_editor" and str(args.get("command", "")).strip().lower() in ("view", "read"):
        return False

    raw_path = str(raw_edit_path).strip()
    if not raw_path or _is_sensitive_credential_path(raw_path):
        return False
    edit_p = Path(os.path.expanduser(raw_path))
    _skip_post_edit, _ = _is_fast_skip_edit_offload(tool_name, raw_path, args)
    if _skip_post_edit:
        return False

    post_code = ""
    if edit_p.is_file():
        try:
            raw_b = edit_p.read_bytes()
            if len(raw_b) <= 120_000:
                post_code = raw_b.decode("utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            post_code = ""

    old_snippet = str(args.get("old_string") or args.get("Target") or "")
    new_snippet = str(args.get("new_string") or args.get("Replacement") or "")
    if not old_snippet and not new_snippet and isinstance(args.get("edits"), list) and args["edits"]:
        first_ed = args["edits"][0]
        if isinstance(first_ed, dict):
            old_snippet = str(first_ed.get("old_string") or first_ed.get("Target") or "")
            new_snippet = str(first_ed.get("new_string") or first_ed.get("Replacement") or "")

    pre_code = str(pre_info.get("pre_code") or "")
    if not pre_code and post_code and old_snippet and new_snippet and new_snippet in post_code:
        pre_code = post_code.replace(new_snippet, old_snippet, 1)
    if not pre_code:
        return False

    instruction = str(
        args.get("Instruction")
        or args.get("instruction")
        or args.get("summary")
        or args.get("description")
        or payload.get("instruction")
        or ""
    ).strip()

    try:
        from whole_body_compute.local.reflex_gate import dispatch_idle_edit_shadow_eval

        return dispatch_idle_edit_shadow_eval(
            file_path=str(edit_p),
            pre_code=pre_code,
            post_code=post_code,
            instruction=instruction,
            old_snippet=old_snippet,
            new_snippet=new_snippet,
            conv_id=conv_id,
            step_idx=int(step_idx or 0),
        )
    except Exception:  # noqa: BLE001
        return False


_DOCKER_EXEC_CMD_RE = lazy_compile(r"(?:^|[;&|\s])docker\s+exec\b")
_DOCKER_PYTHON_C_RE = lazy_compile(
    r"\bpython(?:3(?:\.\d+)?)?\s+(?:-[A-Za-z]*c\b|--command\b)"
)
_SCI_NUM_TOKEN_RE = lazy_compile(
    r"^(?:[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|nan|inf|-inf|\+inf)$",
    re.IGNORECASE,
)
_PY_INLINE_ERROR_RE = lazy_compile(
    r"^(?:Traceback \(most recent call last\):|"
    r"[A-Za-z_][\w.]*(?:Error|Exception):|"
    r"(?:Error|Exception|SyntaxError|FATAL|CRITICAL):|"
    r"\[(?:ERROR|FATAL|CRITICAL)\]|"
    r"ERROR:|"
    r"Command exited with code -?\d+)"
)
_UV_RUN_VALUE_FLAGS = frozenset(
    {
        "--directory",
        "-C",
        "--python",
        "-p",
        "--with",
        "--with-editable",
        "--with-requirements",
        "--project",
        "--package",
        "--index",
        "--default-index",
        "--find-links",
        "--prerelease",
        "--resolution",
        "--python-preference",
    }
)


def _extract_shell_text_for_compactor(effective_resp: Any, *, include_stderr: bool = False) -> str:
    """Extract raw stdout text from str, bytes, or shell response dict envelopes."""
    if effective_resp is None:
        return ""
    if isinstance(effective_resp, str):
        return effective_resp
    if isinstance(effective_resp, (bytes, bytearray)):
        return bytes(effective_resp).decode("utf-8", errors="replace")
    if isinstance(effective_resp, dict):
        keys = ("stdout", "output", "content", "result", "text", "stderr") if include_stderr else ("stdout", "output", "content", "result", "text")
        parts: list[str] = []
        for k in keys:
            v = effective_resp.get(k)
            if isinstance(v, str) and v:
                parts.append(v)
        if parts:
            return "\n".join(parts)
    return ""


def _resolve_private_spill_tmp_dir() -> Path | None:
    """Resolve and validate a private 0o700 spill directory, refusing symlinks."""
    base_dir = wbc_path_env("WBC_STATE_DIR") or wbc_data_dir()
    private_tmp_dir = base_dir / "tmp"
    try:
        if base_dir.is_symlink() or private_tmp_dir.is_symlink():
            return None
        if base_dir.exists() and not base_dir.is_dir():
            return None
        if private_tmp_dir.exists() and not private_tmp_dir.is_dir():
            return None
        base_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        st_base = os.lstat(base_dir)
        if stat.S_ISLNK(st_base.st_mode) or not stat.S_ISDIR(st_base.st_mode):
            return None
        private_tmp_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        st_tmp = os.lstat(private_tmp_dir)
        if stat.S_ISLNK(st_tmp.st_mode) or not stat.S_ISDIR(st_tmp.st_mode):
            return None
        os.chmod(private_tmp_dir, 0o700)
        st_tmp = os.lstat(private_tmp_dir)
        if (
            stat.S_ISLNK(st_tmp.st_mode)
            or not stat.S_ISDIR(st_tmp.st_mode)
            or stat.S_IMODE(st_tmp.st_mode) != 0o700
        ):
            return None
        return private_tmp_dir
    except OSError:
        return None


def _write_private_spill_file(safe_text: str, digest: str) -> str:
    """Create an exclusive 0o600 spill file via mkstemp in private 0o700 dir; return '' on error."""
    private_tmp_dir = _resolve_private_spill_tmp_dir()
    if private_tmp_dir is None:
        return ""
    fd: int | None = None
    spill_str = ""
    wrote_ok = False
    try:
        fd, spill_str = tempfile.mkstemp(
            prefix=f"wbc_stdout_{digest[:12]}_",
            suffix=".txt",
            dir=str(private_tmp_dir),
        )
        st_fd = os.fstat(fd)
        if not stat.S_ISREG(st_fd.st_mode):
            return ""
        os.fchmod(fd, 0o600)
        payload_bytes = safe_text.encode("utf-8", errors="replace")
        view = memoryview(payload_bytes)
        total_written = 0
        while total_written < len(payload_bytes):
            written = os.write(fd, view[total_written:])
            if written <= 0:
                raise OSError("short write to spill file")
            total_written += written
        wrote_ok = True
        return spill_str
    except OSError:
        return ""
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        if not wrote_ok and spill_str:
            try:
                os.unlink(spill_str)
            except OSError:
                pass


def _unwrap_segment_tokens(seg: str) -> list[str]:
    """Unwrap env vars, `uv run`, `docker exec`, and `bash -c` from a single shell segment."""
    s = seg.strip().lstrip("(").rstrip(")").strip()
    if not s:
        return []
    try:
        toks = shlex.split(s)
    except ValueError:
        toks = s.split()
    for _ in range(4):
        idx = 0
        while idx < len(toks):
            t = toks[idx]
            if re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", t) or t in ("sudo", "nohup", "time"):
                idx += 1
                continue
            break
        toks = toks[idx:]
        if not toks:
            return []
        exe = Path(toks[0]).name.lower()
        if exe in ("uv", "poetry") and len(toks) >= 3 and toks[1] == "run":
            u_idx = 2
            while u_idx < len(toks):
                ut = toks[u_idx]
                if ut == "--":
                    u_idx += 1
                    break
                if ut in _UV_RUN_VALUE_FLAGS:
                    u_idx += 2 if u_idx + 1 < len(toks) else 1
                    continue
                if ut.startswith("-"):
                    u_idx += 1
                    continue
                break
            toks = toks[u_idx:]
            continue
        if exe == "docker" and len(toks) >= 4 and toks[1] == "exec":
            d_idx = 2
            while d_idx < len(toks):
                dt = toks[d_idx]
                if dt == "--":
                    d_idx += 1
                    break
                if dt in ("-u", "--user", "-w", "--workdir", "-e", "--env", "--env-file", "--detach-keys"):
                    d_idx += 2 if d_idx + 1 < len(toks) else 1
                    continue
                if dt.startswith("-"):
                    d_idx += 1
                    continue
                break
            if d_idx + 1 < len(toks):
                toks = toks[d_idx + 1 :]
                continue
        if exe in ("bash", "sh", "zsh") and len(toks) >= 3 and toks[1] in ("-c", "-lc"):
            from whole_body_compute.organs.immune_shell import (
                _split_shell_chains_respecting_quotes,
            )

            inner_chains = _split_shell_chains_respecting_quotes(toks[2])
            if inner_chains:
                return _unwrap_tokens_for_noisy_cli(inner_chains[-1])
        break
    return toks


def _unwrap_tokens_for_noisy_cli(command: str) -> list[str]:
    """Unwrap prep `cd`/`export`/`echo`, env vars, `uv run`, and `docker exec` into the core command tokens."""
    from whole_body_compute.organs.immune_shell import (
        _split_shell_chains_respecting_quotes,
    )

    cmd_clean = command.strip()
    if len(cmd_clean) >= 2 and cmd_clean.startswith("(") and cmd_clean.endswith(")"):
        cmd_clean = cmd_clean[1:-1].strip()
    chains = _split_shell_chains_respecting_quotes(cmd_clean)
    if not chains:
        return []
    for seg in chains:
        s = seg.strip().lstrip("(").rstrip(")").strip()
        if not s:
            continue
        if re.match(r"^(?:cd\s+|export\s+[A-Za-z_][A-Za-z0-9_]*=|echo\s+|printf\s+|true$|:$)", s):
            continue
        toks = _unwrap_segment_tokens(s)
        if toks:
            return toks
    return []


def _classify_tokens_for_noisy_cli(toks: list[str]) -> str | None:
    if not toks:
        return None
    exe = Path(toks[0]).name.lower()
    if exe == "ls":
        return "ls"
    if exe == "find":
        return "find"
    if exe in ("rg", "grep", "egrep", "fgrep"):
        return "rg"
    if exe == "pytest":
        return "pytest"
    if exe in ("ruff", "body"):
        return "cli_head_tail"
    if re.match(r"^python(?:3(?:\.\d+)?)?$", exe):
        for tok in toks[1:6]:
            if tok == "--":
                break
            if tok in ("-c", "--command", "-") or (
                tok.startswith("-") and not tok.startswith("--") and "c" in tok[1:]
            ):
                return "python_inline"
            if not tok.startswith("-"):
                break
    return None


def _classify_noisy_cli_for_compaction(command: str) -> str | None:
    """Classify `ls`, `find`, `rg`/`grep`, exit-0 `pytest`, and `python -c` commands (including compound chains)."""
    from whole_body_compute.organs.immune_shell import (
        _split_shell_chains_respecting_quotes,
    )

    cmd_clean = command.strip()
    if len(cmd_clean) >= 2 and cmd_clean.startswith("(") and cmd_clean.endswith(")"):
        cmd_clean = cmd_clean[1:-1].strip()
    chains = _split_shell_chains_respecting_quotes(cmd_clean)
    for seg in chains:
        s = seg.strip().lstrip("(").rstrip(")").strip()
        if not s or re.match(r"^(?:cd\s+|export\s+[A-Za-z_][A-Za-z0-9_]*=|echo\s+|printf\s+|true$|:$)", s):
            continue
        kind = _classify_tokens_for_noisy_cli(_unwrap_segment_tokens(s))
        if kind:
            return kind
    return None


def _finalize_noisy_cli_compaction(
    *,
    raw_text: str,
    compact_text: str,
    structural_map: str,
    fmt_name: str,
    tool_name: str,
    total_lines: int,
    byte_len: int,
    step_idx: int,
) -> dict[str, Any] | None:
    """Apply monotonicity guard, store raw stdout in Airlock vault, and return `post_slice_info`."""
    airlock_enabled = os.environ.get("WBC_AIRLOCK_VAULT_DISABLED") != "1"
    est_receipt_bytes = 210 if airlock_enabled else 0
    compact_bytes = len(compact_text.encode("utf-8", errors="replace"))
    if compact_bytes + est_receipt_bytes >= int(byte_len * 0.95):
        return None

    airlock_blob_id = ""
    airlock_receipt = ""
    if airlock_enabled:
        try:
            from whole_body_compute.organs.immune_vault import store_airlock_blob

            vault_info = store_airlock_blob(raw_text)
            airlock_blob_id = str(vault_info.get("blob_id") or "")
            airlock_receipt = str(vault_info.get("receipt") or "")
        except Exception:  # noqa: BLE001
            airlock_blob_id = ""
            airlock_receipt = ""

    if airlock_receipt:
        compact_text = f"{compact_text}\n{airlock_receipt}"

    final_bytes = len(compact_text.encode("utf-8", errors="replace"))
    raw_tok = max(1, byte_len // 4)
    comp_tok = max(1, final_bytes // 4)
    direct_saved = max(0, raw_tok - comp_tok)
    if direct_saved <= 0:
        return None
    remaining_turns = max(1, 25 - int(step_idx or 0))
    return {
        "sliced": True,
        "tool_name": tool_name,
        "target_path": "",
        "format_detected": fmt_name,
        "original_lines": total_lines,
        "original_bytes": byte_len,
        "structural_map": structural_map,
        "content": compact_text,
        "direct_tokens_saved": direct_saved,
        "quadratic_tokens_saved": direct_saved * remaining_turns,
        "airlock_blob_id": airlock_blob_id,
        "airlock_receipt": airlock_receipt,
    }


def _compact_ls_stdout(
    raw_text: str,
    *,
    tool_name: str,
    step_idx: int,
) -> dict[str, Any] | None:
    """Compact large `ls` / `ls -la` / `find` directory listings with entry summary, head/tail, and Airlock receipt."""
    lines = raw_text.splitlines()
    total_lines = len(lines)
    byte_len = len(raw_text.encode("utf-8", errors="replace"))
    if total_lines <= 15 and byte_len <= 1200:
        return None

    exit_code_line = ""
    for hdr_ln in lines[:8]:
        s_hdr = hdr_ln.strip()
        if s_hdr.startswith("Command exited with code "):
            exit_code_line = f"{s_hdr}\n"
            break

    clean_ls = [
        ln for ln in lines
        if ln.strip() and not ln.strip().startswith("Command exited with code ")
    ]
    total_hdr = next((ln for ln in clean_ls if ln.strip().startswith("total ")), "")
    entry_lines = [ln for ln in clean_ls if not ln.strip().startswith("total ")]
    dirs_cnt = sum(1 for ln in entry_lines if ln.lstrip().startswith("d"))
    files_cnt = sum(1 for ln in entry_lines if ln.lstrip().startswith("-"))
    links_cnt = sum(1 for ln in entry_lines if ln.lstrip().startswith("l"))

    head_n = 6 if len(entry_lines) <= 45 else (12 if len(entry_lines) <= 80 else 20)
    tail_n = 4 if len(entry_lines) <= 45 else (10 if len(entry_lines) <= 80 else 15)
    head_n = min(head_n, len(entry_lines))
    tail_n = min(tail_n, max(0, len(entry_lines) - head_n))
    omitted = max(0, len(entry_lines) - head_n - tail_n)

    summary_hdr = (
        f"[Directory Listing Digest: {len(entry_lines):,} entries "
        f"({dirs_cnt} dirs, {files_cnt} files, {links_cnt} symlinks)]:"
    )
    ls_parts = [summary_hdr]
    if total_hdr:
        ls_parts.append(f"  {total_hdr.strip()}")
    ls_parts.extend(f"  {ln[:160]}" for ln in entry_lines[:head_n])
    if omitted > 0:
        ls_parts.append(f"  ... [{omitted:,} middle entries omitted] ...")
    if tail_n > 0:
        ls_parts.extend(f"  {ln[:160]}" for ln in entry_lines[-tail_n:])
    outline = "\n".join(ls_parts)[:3200]
    compact_text = (
        f"🛡️ Blood-Brain Barrier PostToolOutput Semantic CLI Digest (dir_listing_stdout):\n"
        f"{exit_code_line}"
        f"Tool `{tool_name}` directory listing ({total_lines:,} lines, {byte_len / 1024:.1f} KB) "
        f"compacted with head/tail + entry summary:\n"
        f"{outline}"
    )
    return _finalize_noisy_cli_compaction(
        raw_text=raw_text,
        compact_text=compact_text,
        structural_map=outline,
        fmt_name="dir_listing_stdout",
        tool_name=tool_name,
        total_lines=total_lines,
        byte_len=byte_len,
        step_idx=step_idx,
    )


def _compact_python_inline_stdout(
    raw_text: str,
    *,
    tool_name: str,
    step_idx: int,
) -> dict[str, Any] | None:
    """Compact high-volume `python -c` / `python3 -c` stdout while preserving tracebacks & errors."""
    lines = raw_text.splitlines()
    total_lines = len(lines)
    byte_len = len(raw_text.encode("utf-8", errors="replace"))
    if total_lines <= 45 and byte_len <= 3000:
        return None

    exit_code_line = ""
    for hdr_ln in lines[:8]:
        s_hdr = hdr_ln.strip()
        if s_hdr.startswith("Command exited with code "):
            exit_code_line = f"{s_hdr}\n"
            break

    total_chars = len(raw_text)
    if total_lines <= 1 and byte_len > 3000:
        head_c = 800
        tail_c = 600
        omitted_c = max(0, total_chars - head_c - tail_c)
        outline = (
            f"{raw_text[:head_c]}\n"
            f"... [{omitted_c:,} middle chars omitted; 1 line, {total_chars:,} chars total] ...\n"
            f"{raw_text[-tail_c:]}"
        )
    else:
        tb_ranges: list[tuple[int, int]] = []
        idx = 0
        while idx < total_lines:
            if lines[idx].strip().startswith("Traceback (most recent call last):"):
                start = idx
                end = idx + 1
                while end < total_lines:
                    s = lines[end].strip()
                    if not s or lines[end].startswith((" ", "\t")):
                        end += 1
                        continue
                    if s.startswith(
                        (
                            "During handling of the above exception",
                            "The above exception was the direct cause",
                            "Traceback (most recent call last):",
                        )
                    ):
                        end += 1
                        continue
                    end += 1
                    if end < total_lines and lines[end].strip().startswith(
                        (
                            "During handling of the above exception",
                            "The above exception was the direct cause",
                        )
                    ):
                        continue
                    break
                tb_ranges.append((start, end))
                idx = end
            else:
                idx += 1

        in_tb = [False] * total_lines
        for t_s, t_e in tb_ranges:
            for ti in range(t_s, min(t_e, total_lines)):
                in_tb[ti] = True

        head_n = min(8 if tb_ranges else 15, total_lines)
        tail_n = min(8 if tb_ranges else 12, max(0, total_lines - head_n))
        mid_start = head_n
        mid_end = max(mid_start, total_lines - tail_n)

        mid_errors = [
            f"  [L{i + 1}] {lines[i][:200]}"
            for i in range(mid_start, mid_end)
            if not in_tb[i] and _PY_INLINE_ERROR_RE.match(lines[i].strip())
        ]

        out_parts: list[str] = [ln[:200] for idx_h, ln in enumerate(lines[:head_n]) if not in_tb[idx_h]]
        if tb_ranges:
            tb_lines_kept: list[str] = []
            for t_s, t_e in tb_ranges[:3]:
                tb_len = t_e - t_s
                if tb_len <= 25:
                    tb_lines_kept.extend(ln[:200] for ln in lines[t_s:t_e])
                else:
                    tb_lines_kept.extend(ln[:200] for ln in lines[t_s : t_s + 10])
                    tb_lines_kept.append(f"  ... [{tb_len - 25} traceback frames omitted] ...")
                    tb_lines_kept.extend(ln[:200] for ln in lines[t_e - 15 : t_e])
            tail_kept = [
                lines[idx_t][:200]
                for idx_t in range(max(head_n, total_lines - tail_n), total_lines)
                if not in_tb[idx_t]
            ]
            omitted_count = max(
                0,
                total_lines - len(out_parts) - len(tail_kept) - len(tb_lines_kept) - len(mid_errors),
            )
            if omitted_count > 0:
                out_parts.append(
                    f"... [{omitted_count:,} middle lines omitted; {total_lines:,} lines, {total_chars:,} chars total] ..."
                )
            out_parts.extend(tb_lines_kept)
        else:
            tail_kept = [ln[:200] for ln in lines[total_lines - tail_n :]] if tail_n > 0 else []
            omitted_count = max(0, mid_end - mid_start - len(mid_errors))
            if omitted_count > 0:
                out_parts.append(
                    f"... [{omitted_count:,} middle lines omitted; {total_lines:,} lines, {total_chars:,} chars total] ..."
                )

        if mid_errors:
            out_parts.extend(mid_errors[:10])
            if len(mid_errors) > 10:
                out_parts.append(f"... (+{len(mid_errors) - 10} more error lines omitted)")
        if tail_kept:
            out_parts.extend(tail_kept)
        outline = "\n".join(out_parts)
        if len(outline) > 3200:
            outline = f"{outline[:1800]}\n... [digest trimmed for context ceiling] ...\n{outline[-1200:]}"

    compact_text = (
        f"🛡️ Blood-Brain Barrier PostToolOutput Semantic CLI Digest (python_inline_stdout):\n"
        f"{exit_code_line}"
        f"Tool `{tool_name}` python -c stdout ({total_lines:,} lines, {byte_len / 1024:.1f} KB) "
        f"compacted with traceback/error recall:\n"
        f"{outline}"
    )
    return _finalize_noisy_cli_compaction(
        raw_text=raw_text,
        compact_text=compact_text,
        structural_map=outline,
        fmt_name="python_inline_stdout",
        tool_name=tool_name,
        total_lines=total_lines,
        byte_len=byte_len,
        step_idx=step_idx,
    )


def _compact_rg_stdout(
    raw_text: str,
    *,
    tool_name: str,
    step_idx: int,
) -> dict[str, Any] | None:
    """Compact high-volume `rg` / `grep` stdout by grouping matches per file with line numbers."""
    lines = raw_text.splitlines()
    total_lines = len(lines)
    byte_len = len(raw_text.encode("utf-8", errors="replace"))
    if total_lines <= 15 and byte_len <= 1200:
        return None

    exit_code_line = ""
    for hdr_ln in lines[:8]:
        s_hdr = hdr_ln.strip()
        if s_hdr.startswith("Command exited with code "):
            exit_code_line = f"{s_hdr}\n"
            break

    by_file: dict[str, list[tuple[str, str]]] = {}
    unparsed: list[str] = []
    rg_line_re = re.compile(r"^([^\s:][^:]*?):(\d+):(.*)$")
    for ln in lines:
        s = ln.strip()
        if not s or s.startswith("Command exited with code ") or s in ("Command output:", "--"):
            continue
        m = rg_line_re.match(ln)
        if m:
            fpath, lno, body = m.group(1), m.group(2), m.group(3).strip()[:120]
            by_file.setdefault(fpath, []).append((lno, body))
        else:
            unparsed.append(s[:160])

    if not by_file:
        return None

    total_hits = sum(len(v) for v in by_file.values())
    parts = [f"[Search Match Digest: {total_hits:,} hits across {len(by_file)} file(s)]:"]
    for idx_f, (fpath, hits) in enumerate(by_file.items()):
        if idx_f >= 25:
            parts.append(f"  ... (+{len(by_file) - 25} more files omitted)")
            break
        line_nums = ", ".join(f"L{ln}" for ln, _ in hits[:12])
        if len(hits) > 12:
            line_nums += f", +{len(hits) - 12}"
        parts.append(f"  • {fpath} ({len(hits)}x: {line_nums})")
        for lno, body in hits[:2]:
            if body:
                parts.append(f"      {fpath}:{lno}: {body}")
        if len(hits) > 2:
            parts.append(f"      ... (+{len(hits) - 2} more matches in {fpath})")

    outline = "\n".join(parts)[:3200]
    compact_text = (
        f"🛡️ Blood-Brain Barrier PostToolOutput Semantic CLI Digest (rg_grouped_stdout):\n"
        f"{exit_code_line}"
        f"Tool `{tool_name}` search stdout ({total_lines:,} lines, {byte_len / 1024:.1f} KB) "
        f"grouped by file:\n"
        f"{outline}"
    )
    return _finalize_noisy_cli_compaction(
        raw_text=raw_text,
        compact_text=compact_text,
        structural_map=outline,
        fmt_name="rg_grouped_stdout",
        tool_name=tool_name,
        total_lines=total_lines,
        byte_len=byte_len,
        step_idx=step_idx,
    )


def _compact_pytest_pass_stdout(
    raw_text: str,
    *,
    tool_name: str,
    step_idx: int,
) -> dict[str, Any] | None:
    """Compact clean exit-0 `pytest` stdout into a concise pass receipt while preserving warnings summary."""
    lines = raw_text.splitlines()
    total_lines = len(lines)
    byte_len = len(raw_text.encode("utf-8", errors="replace"))
    if total_lines <= 20 and byte_len <= 1500:
        return None

    if "Command exited with code 0" not in "\n".join(lines[:10]):
        return None
    if any(re.search(r"\b(?:FAILED|ERROR|Traceback \(most recent call last\)|AssertionError)\b", ln) for ln in lines):
        return None

    tail_non_empty = [ln.strip() for ln in lines[-12:] if ln.strip()]
    summary_line = next(
        (ln for ln in reversed(tail_non_empty) if re.search(r"\b\d+\s+passed\b", ln)),
        tail_non_empty[-1] if tail_non_empty else "pytest exited 0",
    )
    outline = f"[Pytest Exit-0 Digest]: {summary_line}"
    compact_text = (
        f"🛡️ Blood-Brain Barrier PostToolOutput Semantic CLI Digest (pytest_pass_stdout):\n"
        f"Command exited with code 0\n"
        f"{outline} ({total_lines:,} lines, {byte_len / 1024:.1f} KB compacted)"
    )
    return _finalize_noisy_cli_compaction(
        raw_text=raw_text,
        compact_text=compact_text,
        structural_map=outline,
        fmt_name="pytest_pass_stdout",
        tool_name=tool_name,
        total_lines=total_lines,
        byte_len=byte_len,
        step_idx=step_idx,
    )


def _compact_cli_head_tail_stdout(
    raw_text: str,
    *,
    tool_name: str,
    step_idx: int,
) -> dict[str, Any] | None:
    """Compact high-volume `uv run ruff` / `uv run body` stdout with head/tail and Airlock receipt."""
    lines = raw_text.splitlines()
    total_lines = len(lines)
    byte_len = len(raw_text.encode("utf-8", errors="replace"))
    if total_lines <= 20 and byte_len <= 1500:
        return None
    head_n = min(12, total_lines)
    tail_n = min(10, max(0, total_lines - head_n))
    omitted = max(0, total_lines - head_n - tail_n)
    parts = [ln[:200] for ln in lines[:head_n]]
    if omitted > 0:
        parts.append(f"... [{omitted:,} middle lines omitted; {total_lines:,} lines, {byte_len / 1024:.1f} KB total] ...")
    if tail_n > 0:
        parts.extend(ln[:200] for ln in lines[-tail_n:])
    outline = "\n".join(parts)[:3200]
    compact_text = (
        f"🛡️ Blood-Brain Barrier PostToolOutput Semantic CLI Digest (cli_head_tail_stdout):\n"
        f"{outline}"
    )
    return _finalize_noisy_cli_compaction(
        raw_text=raw_text,
        compact_text=compact_text,
        structural_map=outline,
        fmt_name="cli_head_tail_stdout",
        tool_name=tool_name,
        total_lines=total_lines,
        byte_len=byte_len,
        step_idx=step_idx,
    )


def compact_noisy_cli_stdout(
    command: str,
    effective_resp: Any,
    *,
    tool_name: str = "run_command",
    step_idx: int = 0,
) -> dict[str, Any] | None:
    """Compact high-volume `ls`, `find`, `rg`/`grep`, exit-0 `pytest`, `ruff`/`body`, and `python -c` stdout dumps."""
    if not command or effective_resp is None:
        return None
    kind = _classify_noisy_cli_for_compaction(command)
    if not kind:
        return None
    raw_text = _extract_shell_text_for_compactor(effective_resp, include_stderr=True)
    if not raw_text:
        return None
    if kind in ("ls", "find"):
        return _compact_ls_stdout(raw_text, tool_name=tool_name, step_idx=step_idx)
    if kind == "rg":
        return _compact_rg_stdout(raw_text, tool_name=tool_name, step_idx=step_idx)
    if kind == "pytest":
        return _compact_pytest_pass_stdout(raw_text, tool_name=tool_name, step_idx=step_idx)
    if kind == "python_inline":
        return _compact_python_inline_stdout(raw_text, tool_name=tool_name, step_idx=step_idx)
    if kind == "cli_head_tail":
        return _compact_cli_head_tail_stdout(raw_text, tool_name=tool_name, step_idx=step_idx)
    return None


def _compact_docker_scientific_table(
    command: str,
    effective_resp: Any,
    *,
    tool_name: str = "run_command",
    step_idx: int = 0,
) -> dict[str, Any] | None:
    """Compact >12,000-char dense numeric/scientific table dumps from `docker exec`,
    plus high-volume `ls` / `ls -la` and `python -c` / `python3 -c` stdout dumps.

    Redacts secrets first, spills the redacted output exclusively (0o600 via mkstemp)
    into a private 0o700 `~/.whole_body_compute/tmp` directory, and returns a
    `post_slice_info`-compatible dict with head (~20L), tail (~10L), shape summary,
    and `body scout` pointer (omitting spill_path if redaction or spill I/O fails).
    """
    if not command or not _DOCKER_EXEC_CMD_RE.search(command):
        return compact_noisy_cli_stdout(
            command,
            effective_resp,
            tool_name=tool_name,
            step_idx=step_idx,
        )
    raw_text = _extract_shell_text_for_compactor(effective_resp)
    if len(raw_text) <= 12_000:
        return compact_noisy_cli_stdout(
            command,
            effective_resp,
            tool_name=tool_name,
            step_idx=step_idx,
        )

    lines = raw_text.splitlines()
    non_empty = [ln for ln in lines if ln.strip()]
    if len(non_empty) < 20:
        return compact_noisy_cli_stdout(
            command,
            effective_resp,
            tool_name=tool_name,
            step_idx=step_idx,
        )

    # Exclude tracebacks and git diffs so crash frames and patches keep their specialized slicers
    sample_lines = non_empty[:200] + (non_empty[-50:] if len(non_empty) > 200 else [])
    if any("Traceback (most recent call last):" in ln for ln in sample_lines):
        return compact_noisy_cli_stdout(
            command,
            effective_resp,
            tool_name=tool_name,
            step_idx=step_idx,
        )
    if sum(1 for ln in sample_lines if ln.startswith("diff --git ")) >= 2:
        return None

    numeric_row_cols: list[int] = []
    for ln in sample_lines:
        cleaned_ln = ln.strip().strip("[]()")
        toks = [t for t in re.split(r"[\s,;\t|]+", cleaned_ln) if t]
        if len(toks) < 2:
            continue
        num_cnt = sum(1 for t in toks if _SCI_NUM_TOKEN_RE.match(t.strip("[]()")))
        if num_cnt >= 3 or (num_cnt >= 2 and num_cnt * 2 >= len(toks)):
            numeric_row_cols.append(len(toks))

    if len(numeric_row_cols) / len(sample_lines) < 0.60:
        return compact_noisy_cli_stdout(
            command,
            effective_resp,
            tool_name=tool_name,
            step_idx=step_idx,
        )

    redaction_ok = False
    safe_raw_text = ""
    try:
        from whole_body_compute.redaction import redact_secrets

        redacted_candidate = redact_secrets(raw_text)
        if isinstance(redacted_candidate, str):
            safe_raw_text = redacted_candidate
            redaction_ok = True
    except Exception:  # noqa: BLE001
        redaction_ok = False

    sorted_cols = sorted(numeric_row_cols)
    est_cols = sorted_cols[len(sorted_cols) // 2] if sorted_cols else 0
    total_chars = len(raw_text)
    byte_len = len(raw_text.encode("utf-8", errors="replace"))

    spill_str = ""
    if redaction_ok:
        digest = hashlib.sha256(safe_raw_text.encode("utf-8", errors="replace")).hexdigest()
        spill_str = _write_private_spill_file(safe_raw_text, digest)
        safe_lines = safe_raw_text.splitlines()
        total_rows = len(safe_lines)
        head_n = min(20, total_rows)
        tail_n = min(10, max(0, total_rows - head_n))
        omitted = max(0, total_rows - head_n - tail_n)
        shape_summary = (
            f"rows={total_rows:,}, est_cols={est_cols}, chars={total_chars:,}, bytes={byte_len:,}"
        )
        if spill_str:
            quoted_spill = shlex.quote(spill_str)
            summary_parts = [
                f"🛡️ Blood-Brain Barrier Scientific Table Compactor (docker exec, {shape_summary}):",
                f"Full redacted output saved atomically (0o600) to `{spill_str}`.",
                f"👉 Inspect deeper with: `body scout {quoted_spill} -q \"Summarize anomalies, schema, and key statistics\"`",
                "",
                f"--- Head ({head_n} lines) ---",
                *[ln[:240] for ln in safe_lines[:head_n]],
            ]
            if omitted > 0:
                summary_parts.append(
                    f"... [{omitted:,} middle rows omitted — full output at {spill_str}] ..."
                )
        else:
            summary_parts = [
                f"🛡️ Blood-Brain Barrier Scientific Table Compactor (docker exec, {shape_summary}):",
                "Private spill file unavailable; showing redacted head/tail preview only.",
                "",
                f"--- Head ({head_n} lines) ---",
                *[ln[:240] for ln in safe_lines[:head_n]],
            ]
            if omitted > 0:
                summary_parts.append(f"... [{omitted:,} middle rows omitted] ...")
        if tail_n > 0:
            summary_parts.extend(
                [
                    f"--- Tail ({tail_n} lines) ---",
                    *[ln[:240] for ln in safe_lines[-tail_n:]],
                ]
            )
    else:
        total_rows = len(lines)
        shape_summary = (
            f"rows={total_rows:,}, est_cols={est_cols}, chars={total_chars:,}, bytes={byte_len:,}"
        )
        summary_parts = [
            f"🛡️ Blood-Brain Barrier Scientific Table Compactor (docker exec, {shape_summary}):",
            "[REDACTED FALLBACK]: Secret redaction failed; raw unredacted table output and disk spill omitted for safety.",
        ]

    compact_text = "\n".join(summary_parts)
    raw_tok = max(1, byte_len // 4)
    comp_tok = max(1, len(compact_text) // 4)
    direct_saved = max(0, raw_tok - comp_tok)
    remaining_turns = max(1, 25 - int(step_idx or 0))
    res_dict: dict[str, Any] = {
        "sliced": True,
        "tool_name": tool_name,
        "target_path": spill_str,
        "format_detected": "docker_scientific_table",
        "original_lines": total_rows,
        "original_bytes": byte_len,
        "structural_map": shape_summary,
        "content": compact_text,
        "direct_tokens_saved": direct_saved,
        "quadratic_tokens_saved": direct_saved * remaining_turns,
        "airlock_blob_id": "",
        "airlock_receipt": "",
    }
    if spill_str:
        res_dict["spill_path"] = spill_str
    return res_dict
