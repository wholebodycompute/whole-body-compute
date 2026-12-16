"""
Layer 3: Terminal Command Prefix Normalization & Top-8 Output Trimmers.
"""

from __future__ import annotations

import json
import re
from typing import Any

from whole_body_compute._lazy_regex import lazy_compile

_LEADING_CD_CHAIN_RE = lazy_compile(
    r"^(?:cd\s+(?:\"[^\"]+\"|'[^']+'|[^&;\n]+?)\s*(?:&&|;)\s*)+",
    re.IGNORECASE,
)
_LEADING_ENV_ASSIGN_RE = lazy_compile(
    r"^(?:(?:env|export)\s+)?(?:[A-Za-z_][A-Za-z0-9_]*=(?:\"(?:[^\"\\]|\\.)*\"|'[^']*'|[^\s;&|]+)\s*(?:(?:&&|;)\s*)?)+"
)
_LEADING_UV_RUN_RE = lazy_compile(
    r"^(?:(?:[^\s/]+/)*uv)\s+run\s+"
    r"(?:(?:"
    r"--quiet|-q|--no-sync|--frozen|--offline|--locked|--no-dev|--all-extras|-s|--no-project|--active|"
    r"(?:--with|--python|--directory|--project|--extra)(?:=[^\s]+|\s+[^\s]+)"
    r")\s+)*"
)
_PY_MODULE_PREFIX_RE = lazy_compile(r"^(?:(?:[^\s/]+/)*python3?(?:\.\d+)?)\s+-m\s+")

_TRIM_PYTEST_RE = lazy_compile(r"^(?:(?:[^\s/]+/)*pytest)\b")
_TRIM_RUFF_RE = lazy_compile(r"^(?:(?:[^\s/]+/)*ruff)\b")
_TRIM_PY_INLINE_RE = lazy_compile(r"^(?:(?:[^\s/]+/)*python3?(?:\.\d+)?)\s+-(?:[A-Za-z]*c)\b")
_TRIM_SWIFT_RE = lazy_compile(r"^(?:(?:[^\s/]+/)*swift)\s+(?:build|test|run)\b")
_TRIM_RG_RE = lazy_compile(r"^(?:(?:[^\s/]+/)*(?:rg|grep|egrep|fgrep))\b")
_TRIM_GIT_STATUS_RE = lazy_compile(r"^(?:(?:[^\s/]+/)*git)\s+(?:-[A-Za-z]\s+\S+\s+)*status\b")
_TRIM_GIT_DIFF_RE = lazy_compile(r"^(?:(?:[^\s/]+/)*git)\s+(?:-[A-Za-z]\s+\S+\s+)*diff\b")
_TRIM_LS_RE = lazy_compile(r"^(?:(?:[^\s/]+/)*ls)\b")
_TRIM_ADB_RE = lazy_compile(r"^(?:(?:[^\s/]+/)*adb)\b")
_RUFF_CRITICAL_LINE_RE = lazy_compile(
    r"(?::\s*(?:E9\d*|F82[123]|F831|F63[1234]|F404|F70\d|PLE\d+|SyntaxError)\b|\bSyntaxError\b)"
)
_SWIFT_PROGRESS_LINE_RE = lazy_compile(
    r"^\s*(?:\[\d+/\d+\]\s+(?:Compiling|Planning|Linking|Emitting|Merging|Copying|Applying|Write|Building)\b|"
    r"(?:Fetching|Cloning|Computing version|Creating working copy|Working copy of|Compiling |Linking |Building for ))"
)
_SWIFT_DIAG_LINE_RE = lazy_compile(
    r"(?:^[^:\s]+:\d+(?::\d+)?:\s*(?:fatal\s+)?(?:error|warning|note):|^\s*(?:fatal\s+)?(?:error|warning):)"
)
_SWIFT_SUMMARY_LINE_RE = lazy_compile(
    r"(?:Build complete!|Build of product\s+.+\s+complete!|Build failed|Command exited with code \d+|"
    r"Test Suite\s+'.+'\s+(?:passed|failed)|Executed \d+ tests?)"
)
_TRIM_ERROR_LINE_RE = lazy_compile(
    r"(?:^Traceback \(most recent call last\):|"
    r"^\s*File \"[^\"]+\", line \d+|"
    r"^(?:[A-Za-z_][\w.]*(?:Error|Exception|Warning):|Command exited with code \d+)|"
    r"\b(?:AssertionError|ValueError|TypeError|KeyError|RuntimeError|ImportError|ModuleNotFoundError|SyntaxError|AttributeError)\b)"
)


def normalize_command_prefix(command: str) -> str:
    """
    Strip leading `cd <dir> &&`, `ENV=VAL` assignments (e.g. `PYTHONPATH=...`, `WBC_HEADLESS=1`),
    `uv run [flags]`, and `python3 -m` wrappers so wrapped commands hit the
    canonical command-family regexes.
    """
    s = (command or "").strip()
    if not s:
        return ""
    for _ in range(4):
        prev = s
        s = _LEADING_CD_CHAIN_RE.sub("", s, count=1).strip()
        s = _LEADING_ENV_ASSIGN_RE.sub("", s, count=1).strip()
        s = _LEADING_UV_RUN_RE.sub("", s, count=1).strip()
        s = _LEADING_ENV_ASSIGN_RE.sub("", s, count=1).strip()
        if s == prev:
            break
    if _PY_MODULE_PREFIX_RE.match(s):
        unwrapped = _PY_MODULE_PREFIX_RE.sub("", s, count=1).strip()
        if unwrapped.startswith(("pytest", "ruff")):
            s = unwrapped
    return s


def _trim_pytest_output(output: str, max_lines: int) -> str:
    lines = output.splitlines()
    if len(lines) <= max_lines:
        return output
    kept: list[str] = []
    in_traceback = False
    for ln in lines:
        s = ln.strip()
        if s.startswith("Traceback (most recent call last):"):
            in_traceback = True
            kept.append(ln[:200])
            continue
        if in_traceback:
            kept.append(ln[:200])
            if s and not ln.startswith((" ", "\t")) and ":" in s:
                in_traceback = False
            continue
        if (
            s.startswith(("FAILED ", "ERROR ", "E   ", "short test summary info", "___ ", "Command exited with code "))
            or _TRIM_ERROR_LINE_RE.search(s)
            or re.search(r"\b\d+\s+(?:passed|failed|error|errors|skipped|xfailed)\b", s)
        ):
            kept.append(ln[:200])
    if not kept:
        kept = [ln[:200] for ln in lines[-min(12, len(lines)) :]]
    elif len(kept) > max_lines:
        kept = [*kept[: max_lines - 4], f"... ({len(kept) - (max_lines - 4)} more pytest lines omitted) ...", *kept[-3:]]
    return "\n".join(kept)


def _trim_ruff_output(output: str, max_lines: int) -> str:
    lines = [ln for ln in output.splitlines() if ln.strip()]
    if len(lines) <= max_lines:
        return output
    # Keep diagnostic header lines (path:line:col: CODE msg), exit codes, and final summary line.
    # Always preserve critical syntax/undefined-name errors (`E9*`, `F821`, etc.) before capping warnings.
    critical: list[str] = []
    warnings: list[str] = []
    summaries: list[str] = []
    for ln in lines:
        if ln.startswith(("Found ", "All checks passed", "Command exited with code ")):
            summaries.append(ln[:200])
        elif re.match(r"^[^:\s]+:\d+:\d+:", ln):
            if _RUFF_CRITICAL_LINE_RE.search(ln):
                critical.append(ln[:200])
            else:
                warnings.append(ln[:200])
    if not critical and not warnings and not summaries:
        diag = [ln[:200] for ln in lines[:max_lines]]
        return "\n".join(diag)
    tail_summary = summaries[-2:] if summaries else []
    warn_budget = max(0, max_lines - len(critical) - len(tail_summary) - 1)
    out: list[str] = [*critical]
    if len(warnings) > warn_budget:
        omitted = len(warnings) - warn_budget
        out.extend(warnings[:warn_budget])
        out.append(f"... ({omitted} more ruff diagnostics omitted) ...")
    else:
        out.extend(warnings)
    out.extend(tail_summary)
    return "\n".join(out)


def _trim_swift_output(output: str, max_lines: int) -> str:
    lines = output.splitlines()
    if len(lines) <= max_lines:
        return output
    errors: list[str] = []
    warnings: list[str] = []
    summaries: list[str] = []
    elided_progress = 0
    for idx, ln in enumerate(lines):
        s = ln.strip()
        if not s:
            continue
        if _SWIFT_SUMMARY_LINE_RE.search(s):
            summaries.append(ln[:200])
            continue
        if _SWIFT_DIAG_LINE_RE.search(ln):
            if "error:" in s.lower():
                errors.append(ln[:200])
            else:
                warnings.append(ln[:200])
            continue
        if _SWIFT_PROGRESS_LINE_RE.match(ln):
            elided_progress += 1
            continue
        if re.match(r"^\s*\^~*\s*$", ln) and (errors or warnings):
            if errors and idx > 0 and errors[-1] == lines[idx - 1][:200]:
                errors.append(ln[:200])
            elif warnings and idx > 0 and warnings[-1] == lines[idx - 1][:200]:
                warnings.append(ln[:200])
    out: list[str] = []
    if elided_progress:
        out.append(
            f"[swift build: {elided_progress} compile/progress lines elided | "
            f"{len(errors)} error(s), {len(warnings)} warning(s)]"
        )
    out.extend(errors)
    warn_budget = max(0, max_lines - len(out) - len(summaries) - 1)
    if len(warnings) > warn_budget:
        out.extend(warnings[:warn_budget])
        out.append(f"... ({len(warnings) - warn_budget} more swift warnings omitted) ...")
    else:
        out.extend(warnings)
    if summaries:
        out.extend(summaries[-4:])
    elif not out:
        out = [ln[:200] for ln in lines[-min(12, len(lines)) :]]
    return "\n".join(out)


def _trim_python_inline_output(output: str, max_lines: int, max_chars: int) -> str:
    stripped = output.strip()
    lines = output.splitlines()
    if len(lines) <= max_lines and len(output) <= max_chars:
        return output
    # Preserve tracebacks / errors losslessly if present
    tb_idx = next(
        (i for i, ln in enumerate(lines) if ln.strip().startswith("Traceback (most recent call last):")),
        None,
    )
    if tb_idx is not None:
        head_n = min(6, tb_idx)
        tb_tail = [ln[:200] for ln in lines[tb_idx:]]
        if len(tb_tail) > max_lines:
            tb_tail = [
                *tb_tail[: max(6, max_lines // 2)],
                f"... ({len(tb_tail) - max(6, max_lines // 2) - 8} traceback lines omitted) ...",
                *tb_tail[-8:],
            ]
        prefix = [ln[:200] for ln in lines[:head_n]]
        if tb_idx > head_n:
            prefix.append(f"... ({tb_idx - head_n} preceding output lines omitted) ...")
        return "\n".join([*prefix, *tb_tail])
    # Structured JSON object/array summary
    if stripped.startswith(("{", "[")) and stripped.endswith(("}", "]")):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                keys = list(parsed.keys())
                preview_keys = ", ".join(str(k) for k in keys[:12])
                more = f" (+{len(keys) - 12} more)" if len(keys) > 12 else ""
                head = "\n".join(lines[: min(16, max_lines)])
                return f"{head}\n... [json dict: {len(keys)} keys ({preview_keys}{more}), {len(lines)} lines, {len(output)} chars]"
            if isinstance(parsed, list):
                head = "\n".join(lines[: min(16, max_lines)])
                return f"{head}\n... [json list: {len(parsed)} items, {len(lines)} lines, {len(output)} chars]"
        except ValueError:
            pass
    # JSONL or verbose log dump
    head_n = max(8, max_lines // 2)
    tail_n = max(4, min(8, max_lines // 4))
    head = [ln[:200] for ln in lines[:head_n]]
    tail = [ln[:200] for ln in lines[-tail_n:]] if len(lines) > head_n + tail_n else []
    omitted = max(0, len(lines) - len(head) - len(tail))
    parts = [*head]
    if omitted:
        parts.append(f"... ({omitted} python -c output lines omitted; {len(output)} chars total) ...")
    parts.extend(tail)
    return "\n".join(parts)


def _trim_rg_output(output: str, max_lines: int) -> str:
    lines = output.splitlines()
    if len(lines) <= max_lines and all(len(ln) <= 220 for ln in lines):
        return output
    grouped: dict[str, list[str]] = {}
    ungrouped: list[str] = []
    current_heading_file: str | None = None
    for ln in lines:
        s_ln = ln.strip()
        if not s_ln:
            current_heading_file = None
            continue
        if s_ln == "--":
            continue
        m = re.match(r"^([^:\n]+):(\d+):(.*)$", ln)
        if m:
            fpath, lineno, body = m.group(1), m.group(2), m.group(3).strip()
            grouped.setdefault(fpath, []).append(f"  {fpath}:{lineno}: {body[:140]}")
            current_heading_file = None
            continue
        m_hd = re.match(r"^(\d+):(.*)$", s_ln)
        if m_hd:
            lineno, body = m_hd.group(1), m_hd.group(2).strip()
            target_f = current_heading_file or "<stdin>"
            anchor = f"{current_heading_file}:{lineno}" if current_heading_file else f"L{lineno}"
            grouped.setdefault(target_f, []).append(f"  {anchor}: {body[:140]}")
            continue
        if not ln[:1].isspace() and ("/" in s_ln or "." in s_ln) and " " not in s_ln:
            current_heading_file = s_ln
            grouped.setdefault(current_heading_file, [])
            continue
        ungrouped.append(ln[:180])
    grouped = {k: v for k, v in grouped.items() if v}
    out: list[str] = []
    per_file_cap = 5
    for emitted_files, (fpath, matches) in enumerate(grouped.items()):
        if len(out) >= max_lines:
            remaining_files = len(grouped) - emitted_files
            if remaining_files > 0:
                out.append(f"... (+{remaining_files} more matching files omitted)")
            break
        out.append(f"{fpath} ({len(matches)} matches):")
        out.extend(matches[:per_file_cap])
        if len(matches) > per_file_cap:
            out.append(f"  ... (+{len(matches) - per_file_cap} more matches in {fpath})")
    if ungrouped and len(out) < max_lines:
        out.extend(ungrouped[: max_lines - len(out)])
    return "\n".join(out)


def _trim_git_status_output(output: str, max_lines: int) -> str:
    lines = output.splitlines()
    if len(lines) <= 15:
        return output
    kept: list[str] = []
    for ln in lines:
        s = ln.strip()
        if not s or s.startswith('(use "git '):
            continue
        kept.append(ln)
    if len(kept) > max_lines:
        omitted = len(kept) - (max_lines - 1)
        kept = [*kept[: max_lines - 1], f"... (+{omitted} more git status lines omitted)"]
    return "\n".join(kept)


def _trim_git_diff_output(output: str, max_lines: int) -> str:
    lines = output.splitlines()
    if len(lines) <= max_lines:
        return output
    files: list[dict[str, Any]] = []
    cur_file: dict[str, Any] | None = None
    cur_hunk: dict[str, Any] | None = None
    for ln in lines:
        if ln.startswith("diff --git "):
            if cur_file is not None:
                files.append(cur_file)
            path_part = ln[len("diff --git ") :].strip()
            b_idx = path_part.rfind(" b/")
            if b_idx != -1:
                a_path = path_part[2:b_idx] if path_part.startswith("a/") else path_part[:b_idx]
                b_path = path_part[b_idx + 3 :]
                display_path = b_path if a_path == b_path else f"{a_path} -> {b_path}"
            else:
                display_path = path_part
            cur_file = {
                "header": ln,
                "path": display_path,
                "added": 0,
                "removed": 0,
                "hunks": [],
            }
            cur_hunk = None
        elif cur_file is not None:
            if ln.startswith("@@ "):
                cur_hunk = {"header": ln[:180], "body": []}
                cur_file["hunks"].append(cur_hunk)
            elif ln.startswith(("+++ ", "--- ")):
                continue
            else:
                if ln.startswith("+"):
                    cur_file["added"] += 1
                elif ln.startswith("-"):
                    cur_file["removed"] += 1
                if cur_hunk is not None:
                    cur_hunk["body"].append(ln[:180])
    if cur_file is not None:
        files.append(cur_file)

    if not files:
        head_n = max(8, max_lines - 4)
        return "\n".join([*lines[:head_n], f"... (git diff truncated: {len(lines)} lines total)"])

    total_add = sum(f["added"] for f in files)
    total_rem = sum(f["removed"] for f in files)
    out: list[str] = [
        f"git diff summary: {len(files)} file(s), +{total_add} / -{total_rem} ({len(lines)} lines total)"
    ]
    # 1. Always preserve 100% of modified file paths with --stat-style hunk counts
    for f in files:
        out.append(
            f"  {f['path']} | +{f['added']} -{f['removed']} ({len(f['hunks'])} hunk(s))"
        )

    # 2. Preserve all @@ ... @@ hunk headers + bounded preview of key hunks
    max_hunk_lines = 10
    preview_budget = max(0, max_lines - len(out))
    for f in files:
        if not f["hunks"]:
            continue
        out.append(f["header"])
        for hk in f["hunks"]:
            out.append(hk["header"])
            body = hk["body"]
            if preview_budget > 0 and body:
                take = min(max_hunk_lines, preview_budget, len(body))
                out.extend(body[:take])
                preview_budget -= take
                if len(body) > take:
                    out.append(f"  ... (hunk truncated: +{len(body) - take} lines)")
            elif body:
                out.append(f"  ... (hunk truncated: {len(body)} lines)")
    return "\n".join(out)


def _trim_ls_output(output: str, max_lines: int) -> str:
    lines = output.splitlines()
    if len(lines) <= max_lines:
        return output
    header: list[str] = []
    entries: list[str] = []
    for ln in lines:
        if ln.startswith("total ") and not header:
            header.append(ln)
            continue
        parts = ln.split(None, 8)
        if len(parts) == 9 and parts[0] and parts[0][0] in "-dlcbps":
            # Keep mode, size, and name
            entries.append(f"{parts[0]} {parts[4]:>8} {parts[8]}")
        else:
            entries.append(ln[:160])
    total_compact = len(header) + len(entries)
    if total_compact > max_lines:
        avail_entries = max(2, max_lines - 1 - len(header))
        head_n = max(1, (avail_entries * 2) // 3)
        tail_n = max(1, avail_entries - head_n)
        omitted = total_compact - (max_lines - 1)
        return "\n".join(
            [
                *header,
                *entries[:head_n],
                f"... (+{omitted} more entries; {len(entries)} total)",
                *entries[-tail_n:],
            ]
        )
    return "\n".join([*header, *entries])


def _trim_adb_output(output: str, max_lines: int) -> str:
    lines = output.splitlines()
    if len(lines) <= max_lines:
        return output
    deduped: list[str] = []
    prev_sig = ""
    repeat_count = 0
    for ln in lines:
        # Strip leading timestamp/pid noise from logcat lines for dedup comparison
        sig = re.sub(r"^\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\.\d+\s+\d+\s+\d+\s+", "", ln).strip()
        if sig and sig == prev_sig:
            repeat_count += 1
            continue
        if repeat_count:
            deduped.append(f"  ... (previous line repeated {repeat_count}x)")
            repeat_count = 0
        deduped.append(ln[:180])
        prev_sig = sig
    if repeat_count:
        deduped.append(f"  ... (previous line repeated {repeat_count}x)")
    if len(deduped) > max_lines:
        head_n = max(10, max_lines // 2)
        tail_n = max(6, max_lines - head_n - 1)
        omitted = len(deduped) - head_n - tail_n
        deduped = [*deduped[:head_n], f"... ({omitted} adb lines omitted) ...", *deduped[-tail_n:]]
    return "\n".join(deduped)


def trim_command_output(
    command: str,
    output: str,
    *,
    max_lines: int = 40,
    max_chars: int = 3200,
) -> dict[str, Any]:
    """
    Normalize wrapper prefixes (`cd ... &&`, `PYTHONPATH=...`, `uv run`, `python3 -m`)
    and apply compact output trimming for the top terminal command families.
    """
    raw_out = output or ""
    raw_cmd = (command or "").strip()
    had_uv_run = bool(
        re.search(r"(?:^|[;&|\s])(?:[^\s/]+/)*uv\s+run\b", raw_cmd)
    )
    norm_cmd = normalize_command_prefix(raw_cmd)
    family = ""
    trimmed_out = raw_out

    if _TRIM_PYTEST_RE.match(norm_cmd):
        family = "pytest"
        trimmed_out = _trim_pytest_output(raw_out, max_lines=max_lines)
    elif _TRIM_RUFF_RE.match(norm_cmd):
        family = "ruff"
        trimmed_out = _trim_ruff_output(raw_out, max_lines=max_lines)
    elif _TRIM_PY_INLINE_RE.match(norm_cmd):
        family = "python_inline"
        trimmed_out = _trim_python_inline_output(raw_out, max_lines=max_lines, max_chars=max_chars)
    elif _TRIM_SWIFT_RE.match(norm_cmd):
        family = "swift_build"
        trimmed_out = _trim_swift_output(raw_out, max_lines=max_lines)
    elif _TRIM_RG_RE.match(norm_cmd):
        family = "rg"
        trimmed_out = _trim_rg_output(raw_out, max_lines=max_lines)
    elif _TRIM_GIT_STATUS_RE.match(norm_cmd):
        family = "git_status"
        trimmed_out = _trim_git_status_output(raw_out, max_lines=max_lines)
    elif _TRIM_GIT_DIFF_RE.match(norm_cmd):
        family = "git_diff"
        trimmed_out = _trim_git_diff_output(raw_out, max_lines=max_lines)
    elif _TRIM_LS_RE.match(norm_cmd):
        family = "ls"
        trimmed_out = _trim_ls_output(raw_out, max_lines=max_lines)
    elif _TRIM_ADB_RE.match(norm_cmd):
        family = "adb"
        trimmed_out = _trim_adb_output(raw_out, max_lines=max_lines)
    elif had_uv_run:
        family = "uv_run"
        trimmed_out = _trim_python_inline_output(raw_out, max_lines=max_lines, max_chars=max_chars)

    raw_chars = len(raw_out)
    trimmed_chars = len(trimmed_out)
    did_trim = bool(family) and trimmed_chars < raw_chars
    if not did_trim:
        trimmed_out = raw_out
        trimmed_chars = raw_chars

    return {
        "trimmed": did_trim,
        "family": family,
        "normalized_command": norm_cmd,
        "output": trimmed_out,
        "raw_chars": raw_chars,
        "trimmed_chars": trimmed_chars,
        "chars_saved": max(0, raw_chars - trimmed_chars),
    }
