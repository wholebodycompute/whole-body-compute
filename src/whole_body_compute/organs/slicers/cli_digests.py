# ruff: noqa: ISC004, SIM102, UP006, UP035, UP045
"""
Blood-Brain Barrier (Organ 05): CLI Stdout Digests (Git, Grep, Linter, Swift, Shell Unwrapping).
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from whole_body_compute._lazy_regex import lazy_compile

_SHELL_OUTPUT_TOOL_NAMES = {
    "run_command",
    "bash",
    "sh",
    "zsh",
    "cmd",
    "powershell",
    "terminal",
    "execute_command",
    "run_terminal_cmd",
    "developer__shell",
    "tool_output",
    "post_tool",
}

_GIT_PORCELAIN_LINE_RE = lazy_compile(
    r"^(?:[MADRCU?!][ MADRCU?!]| [MADRCU?!])\s+\S+"
)
_GREP_LINE_RE = lazy_compile(
    r"^(?!https?://)(?P<file>[^\s:\0][^:\0]{0,240}):(?P<line>\d{1,7})(?::|-)(?P<text>.*)$"
)
_RG_HEADING_LINE_RE = lazy_compile(r"^(?P<line>\d{1,7})(?::|-)(?P<text>.*)$")
_LINTER_DIAG_RE = lazy_compile(
    r"^(?P<file>[^\s:\0][^:\0]{0,220}):(?P<line>\d{1,7}):(?P<col>\d{1,5}):\s+"
    r"(?P<code>[A-Z]{1,6}\d{1,5}|error|warning|note)\b\s*(?P<msg>.*)$"
)
_RUFF_FULL_HEAD_RE = lazy_compile(
    r"^(?P<code>[A-Z]{1,6}\d{1,5})\s+(?:\[\*\]\s+)?(?P<msg>.+?)\s*$"
)
_LINTER_ARROW_RE = lazy_compile(
    r"^\s*-->\s+(?P<file>[^\s:\0][^:\0]{0,220}):(?P<line>\d{1,7}):(?P<col>\d{1,5})\s*$"
)
_LS_LONG_LINE_RE = lazy_compile(
    r"^[d\-lcbpsD][rwxstST\-]{9}[+@.]?\s+\d+\s+\S+\s+\S+\s+[0-9.,]+[BKMGTPEZY]?\s+"
)
_HARNESS_SHELL_WRAPPER_PREFIXES = (
    "Created At:",
    "Completed At:",
    "Command exited with code ",
    "Command output:",
    "A pre-tool hook changed the arguments",
)

_SHELL_CD_CHAIN_RE = lazy_compile(
    r"^(?:cd\s+(?:\"[^\"]+\"|'[^']+'|[^&;\n]+?)\s*(?:&&|;)\s*)+",
    re.IGNORECASE,
)
_SHELL_ENV_ASSIGN_RE = lazy_compile(
    r"^(?:(?:env|export)\s+)?(?:[A-Za-z_][A-Za-z0-9_]*=(?:\"(?:[^\"\\]|\\.)*\"|'[^']*'|[^\s;&|]+)\s*(?:(?:&&|;)\s*)?)+"
)
_SHELL_UV_RUN_RE = lazy_compile(
    r"^(?:(?:[^\s/]+/)*uv)\s+run\s+"
    r"(?:(?:"
    r"--quiet|-q|--no-sync|--frozen|--offline|--locked|--no-dev|--all-extras|-s|--no-project|--active|"
    r"(?:--with|--python|--directory|--project|--extra)(?:=[^\s]+|\s+[^\s]+)"
    r")\s+)*"
)
_SHELL_PY_MOD_RE = lazy_compile(r"^(?:(?:[^\s/]+/)*python3?(?:\.\d+)?)\s+-m\s+")
_SHELL_CMD_RUFF_RE = lazy_compile(r"^(?:(?:[^\s/]+/)*ruff)\b")
_SHELL_CMD_PY_INLINE_RE = lazy_compile(r"^(?:(?:[^\s/]+/)*python3?(?:\.\d+)?)\s+-(?:[A-Za-z]*c)\b")
_SHELL_CMD_SWIFT_RE = lazy_compile(r"^(?:(?:[^\s/]+/)*swift)\s+(?:build|test|run)\b")
_SHELL_CMD_PYTEST_RE = lazy_compile(r"^(?:(?:[^\s/]+/)*pytest)\b")
_SHELL_CMD_RG_RE = lazy_compile(r"^(?:(?:[^\s/]+/)*(?:rg|grep|egrep|fgrep))\b")
_SHELL_CMD_GIT_DIFF_RE = lazy_compile(r"^(?:(?:[^\s/]+/)*git)\s+(?:-[A-Za-z]\s+\S+\s+)*(?:diff|status|show)\b")
_SHELL_CMD_LS_RE = lazy_compile(r"^(?:(?:[^\s/]+/)*ls)\b")

_RUFF_CRITICAL_CODE_RE = lazy_compile(
    r"^(?:E9\d*|F82[123]|F831|F63[1234]|F404|F70\d|PLE\d+|SyntaxError|error)$"
)
_SWIFT_PROGRESS_RE = lazy_compile(
    r"^\s*(?:\[\d+/\d+\]\s+(?:Compiling|Planning|Linking|Emitting|Merging|Copying|Applying|Write|Building)\b|"
    r"(?:Fetching|Cloning|Computing version|Creating working copy|Working copy of|Compiling |Linking |Building for ))"
)
_SWIFT_DIAG_RE = lazy_compile(
    r"(?:^[^:\s]+:\d+(?::\d+)?:\s*(?:fatal\s+)?(?:error|warning|note):|^\s*(?:fatal\s+)?(?:error|warning):)"
)
_SWIFT_SUMMARY_RE = lazy_compile(
    r"(?:Build complete!|Build of product\s+.+\s+complete!|Build failed|Command exited with code \d+|"
    r"Test Suite\s+'.+'\s+(?:passed|failed)|Executed \d+ tests?)"
)


def _unwrap_shell_command_prefix(cmd: str) -> str:
    """
    Strip leading `cd <dir> &&` / `cd <dir>;` chains, `KEY=VAL` env-var assignments
    (including quoted values like `FOO="bar baz"`), `uv run [flags]`, and `python3 -m`
    wrappers so inner commands route cleanly to their appropriate compactors.
    """
    s = (cmd or "").strip()
    if not s:
        return ""
    for _ in range(6):
        prev = s
        s = _SHELL_CD_CHAIN_RE.sub("", s, count=1).strip()
        s = _SHELL_ENV_ASSIGN_RE.sub("", s, count=1).strip()
        s = _SHELL_UV_RUN_RE.sub("", s, count=1).strip()
        s = _SHELL_ENV_ASSIGN_RE.sub("", s, count=1).strip()
        if s == prev:
            break
    if _SHELL_PY_MOD_RE.match(s):
        unwrapped = _SHELL_PY_MOD_RE.sub("", s, count=1).strip()
        if unwrapped.startswith(("pytest", "ruff")):
            s = unwrapped
    return s


def _classify_shell_command_compactor(cmd: str) -> Optional[str]:
    """Classify an unwrapped shell command into a specialized output compactor family."""
    inner = _unwrap_shell_command_prefix(cmd)
    if not inner:
        return None
    if _SHELL_CMD_RUFF_RE.match(inner):
        return "ruff"
    if _SHELL_CMD_PY_INLINE_RE.match(inner):
        return "python_inline"
    if _SHELL_CMD_SWIFT_RE.match(inner):
        return "swift_build"
    if _SHELL_CMD_PYTEST_RE.match(inner):
        return "pytest"
    if _SHELL_CMD_RG_RE.match(inner):
        return "rg"
    if _SHELL_CMD_GIT_DIFF_RE.match(inner):
        return "git_diff_status"
    if _SHELL_CMD_LS_RE.match(inner):
        return "ls"
    return None


def _strip_harness_shell_wrapper_lines(lines: List[str]) -> List[str]:
    """Strip leading IDE shell envelope metadata lines so schema detection sees actual stdout."""
    idx = 0
    limit = min(len(lines), 8)
    while idx < limit:
        s = lines[idx].strip()
        if not s or s.startswith(_HARNESS_SHELL_WRAPPER_PREFIXES):
            idx += 1
        else:
            break
    return lines[idx:]


def _looks_like_grep_file_token(token: str) -> bool:
    if not token or token.startswith(("-", "[")):
        return False
    if "/" in token or "\\" in token:
        return True
    dot_idx = token.rfind(".")
    return 0 < dot_idx < len(token) - 1 and token[dot_idx + 1 :].isalnum()


def _build_git_diff_status_digest(lines: List[str], max_bytes: int = 8000) -> str:
    """
    Deterministic `git_diff_status` digest: preserves 100% of modified file paths,
    per-file `+added / -removed` counts, and `@@ ... @@` hunk headers with raw line coordinates.
    """
    has_diff_headers = any(ln.startswith("diff --git ") for ln in lines[:200]) or any(
        ln.startswith("diff --git ") for ln in lines
    )
    if not has_diff_headers:
        # git status (verbose or porcelain)
        branch_hdr: List[str] = []
        grouped: Dict[str, List[str]] = {
            "modified": [],
            "added": [],
            "deleted": [],
            "renamed": [],
            "untracked": [],
            "other": [],
        }
        in_untracked = False
        for ln in lines:
            s = ln.strip()
            if not s:
                continue
            if s.startswith(("On branch ", "HEAD detached at ", "Your branch is ")):
                branch_hdr.append(s)
                continue
            if s.startswith("Untracked files:"):
                in_untracked = True
                continue
            if s.startswith(("Changes to be committed:", "Changes not staged for commit:")):
                in_untracked = False
                continue
            if s.startswith("(use \"git "):
                continue
            m_porc = _GIT_PORCELAIN_LINE_RE.match(ln)
            if m_porc:
                code = ln[:2]
                fpath = ln[2:].strip()
                if "?" in code:
                    grouped["untracked"].append(fpath)
                elif "D" in code:
                    grouped["deleted"].append(fpath)
                elif "A" in code:
                    grouped["added"].append(fpath)
                elif "R" in code:
                    grouped["renamed"].append(fpath)
                elif "M" in code:
                    grouped["modified"].append(fpath)
                else:
                    grouped["other"].append(f"{code.strip()} {fpath}")
            elif s.startswith("modified:"):
                grouped["modified"].append(s.split(":", 1)[1].strip())
            elif s.startswith("new file:"):
                grouped["added"].append(s.split(":", 1)[1].strip())
            elif s.startswith("deleted:"):
                grouped["deleted"].append(s.split(":", 1)[1].strip())
            elif s.startswith("renamed:"):
                grouped["renamed"].append(s.split(":", 1)[1].strip())
            elif in_untracked and ln.startswith(("\t", "  ")):
                grouped["untracked"].append(s)

        out = ["[Git Working Tree Status Digest]:"]
        out.extend(branch_hdr[:3])
        for bucket, items in grouped.items():
            if items:
                out.append(f"  {bucket} ({len(items)}): " + ", ".join(items))
        return "\n".join(out)

    # Full `git diff` / `git show` parser
    commit_preamble: List[str] = []
    files: List[Dict[str, Any]] = []
    cur_file: Optional[Dict[str, Any]] = None
    cur_hunk: Optional[Dict[str, Any]] = None

    for idx, ln in enumerate(lines, start=1):
        if ln.startswith("diff --git "):
            if cur_file is not None:
                files.append(cur_file)
            # Parse `diff --git a/foo b/bar`
            path_part = ln[len("diff --git ") :].strip()
            b_idx = path_part.rfind(" b/")
            if b_idx != -1:
                a_path = path_part[2:b_idx] if path_part.startswith("a/") else path_part[:b_idx]
                b_path = path_part[b_idx + 3 :]
                display_path = b_path if a_path == b_path else f"{a_path} -> {b_path}"
            else:
                display_path = path_part
            cur_file = {
                "path": display_path,
                "status": "modified",
                "added": 0,
                "removed": 0,
                "start_line": idx,
                "hunks": [],
            }
            cur_hunk = None
            continue

        if cur_file is None:
            if len(commit_preamble) < 8 and ln.strip():
                commit_preamble.append(ln[:160])
            continue

        if ln.startswith("new file mode"):
            cur_file["status"] = "added"
        elif ln.startswith("deleted file mode"):
            cur_file["status"] = "deleted"
        elif ln.startswith("rename to "):
            cur_file["status"] = "renamed"
        elif ln.startswith("Binary files "):
            cur_file["status"] = "binary"
        elif ln.startswith("@@ "):
            cur_hunk = {
                "line_no": idx,
                "header": ln[:160],
                "samples": [],
            }
            cur_file["hunks"].append(cur_hunk)
        elif ln.startswith("+") and not ln.startswith("+++"):
            cur_file["added"] += 1
            if cur_hunk is not None and len(cur_hunk["samples"]) < 2 and ln[1:].strip():
                cur_hunk["samples"].append(ln[:110])
        elif ln.startswith("-") and not ln.startswith("---"):
            cur_file["removed"] += 1
            if cur_hunk is not None and len(cur_hunk["samples"]) < 2 and ln[1:].strip():
                cur_hunk["samples"].append(ln[:110])

    if cur_file is not None:
        files.append(cur_file)

    total_add = sum(f["added"] for f in files)
    total_rem = sum(f["removed"] for f in files)
    parts: List[str] = []
    if commit_preamble:
        parts.append("[Commit Header]:")
        parts.extend(commit_preamble)
    parts.append(
        f"[Git Diff File Manifest ({len(files)} file(s), +{total_add} / -{total_rem} lines)]:"
    )
    # 100% file path recall guaranteed first
    for f in files:
        tag = f" [{f['status']}]" if f["status"] != "modified" else ""
        parts.append(
            f"  • {f['path']}{tag} (+{f['added']} / -{f['removed']}, {len(f['hunks'])} hunk(s), raw L{f['start_line']})"
        )

    manifest_str = "\n".join(parts)
    budget = max(2400, max_bytes)
    hunk_lines: List[str] = ["[Modified Hunk Headers]:"]
    used_bytes = len(manifest_str.encode("utf-8", errors="replace")) + 32

    for f in files:
        if not f["hunks"]:
            continue
        file_hdr = f"  {f['path']}:"
        hdr_cost = len(file_hdr) + 1
        if used_bytes + hdr_cost > budget:
            break
        hunk_lines.append(file_hdr)
        used_bytes += hdr_cost
        for hk in f["hunks"]:
            hk_line = f"    L{hk['line_no']}: {hk['header']}"
            if used_bytes + len(hk_line) + 1 > budget:
                break
            hunk_lines.append(hk_line)
            used_bytes += len(hk_line) + 1
            for smp in hk["samples"]:
                smp_line = f"      {smp}"
                if used_bytes + len(smp_line) + 1 <= budget:
                    hunk_lines.append(smp_line)
                    used_bytes += len(smp_line) + 1

    if len(hunk_lines) > 1:
        return manifest_str + "\n" + "\n".join(hunk_lines)
    return manifest_str


def _build_grep_grouped_stdout_digest(lines: List[str], max_bytes: int = 8000) -> str:
    """
    Deterministic `grep_grouped_stdout` digest: groups `rg` / `grep` matches by file path
    (`file.py (N matches): L12, L45...`) preserving 100% of matched files + compact snippets
    for both `--no-heading` (`file:line:text`) and PTY `--heading` (`file\nline:text`) formats.
    """
    grouped: Dict[str, List[Tuple[int, str]]] = {}
    unparsed: List[str] = []
    total_matches = 0
    current_heading_file: Optional[str] = None

    for ln in lines:
        s_ln = ln.strip()
        if not s_ln:
            current_heading_file = None
            continue
        if s_ln == "--":
            continue
        m = _GREP_LINE_RE.match(ln)
        if m and _looks_like_grep_file_token(m.group("file")):
            fpath = m.group("file")
            lno = int(m.group("line"))
            txt = m.group("text").strip()
            grouped.setdefault(fpath, []).append((lno, txt))
            total_matches += 1
            current_heading_file = None
            continue
        m_hd = _RG_HEADING_LINE_RE.match(s_ln)
        if m_hd:
            lno = int(m_hd.group("line"))
            txt = m_hd.group("text").strip()
            target_f = current_heading_file if current_heading_file is not None else "<single-file>"
            grouped.setdefault(target_f, []).append((lno, txt))
            total_matches += 1
            continue
        if not ln[:1].isspace() and _looks_like_grep_file_token(s_ln) and not m_hd:
            current_heading_file = s_ln
            grouped.setdefault(current_heading_file, [])
            continue
        if len(unparsed) < 5:
            unparsed.append(ln[:120])

    grouped = {k: v for k, v in grouped.items() if v}

    out_lines: List[str] = [
        f"[Grouped Search Digest: {total_matches:,} match(es) across {len(grouped):,} file(s)]:"
    ]
    # Guarantee 100% file path + line coordinate visibility first
    file_summaries: List[str] = []
    for fpath, hits in grouped.items():
        line_refs = ", ".join(f"L{lno}" for lno, _ in hits[:18])
        if len(hits) > 18:
            line_refs += f", ... (+{len(hits) - 18} more matches in {fpath})"
        file_summaries.append(f"  • {fpath} ({len(hits)} match{'es' if len(hits) != 1 else ''}): {line_refs}")

    base_text = "\n".join(out_lines + file_summaries)
    budget = max(2400, max_bytes)
    if len(base_text.encode("utf-8", errors="replace")) >= budget:
        return base_text

    # Enrich with up to 2 sample match snippets per file (with file:line anchors) while within byte budget
    enriched: List[str] = list(out_lines)
    used = len(out_lines[0]) + 1
    remaining_summary_cost = sum(len(s) + 1 for s in file_summaries)

    for idx, (fpath, hits) in enumerate(grouped.items()):
        summary_line = file_summaries[idx]
        enriched.append(summary_line)
        used += len(summary_line) + 1
        remaining_summary_cost -= len(summary_line) + 1

        preview_shown = 0
        for lno, txt in hits[:2]:
            if not txt:
                continue
            anchor = f"{fpath}:{lno}" if fpath != "<single-file>" else f"L{lno}"
            snippet = f"      {anchor}: {txt[:96] + '...' if len(txt) > 96 else txt}"
            if used + len(snippet) + 1 + remaining_summary_cost <= budget:
                enriched.append(snippet)
                used += len(snippet) + 1
                preview_shown += 1
        if preview_shown > 0 and len(hits) > preview_shown:
            more_line = f"      ... (+{len(hits) - preview_shown} more matches in {fpath})"
            if used + len(more_line) + 1 + remaining_summary_cost <= budget:
                enriched.append(more_line)
                used += len(more_line) + 1

    if unparsed and used + 120 <= budget:
        enriched.extend(f"  [note] {u}" for u in unparsed[:2])

    return "\n".join(enriched)


def _build_linter_diagnostics_digest(lines: List[str], max_bytes: int = 8000) -> str:
    """
    Deterministic `linter_diagnostics_stdout` digest (`ruff check`, `mypy`, `flake8`, `eslint`, `tsc`):
    collapses multi-line source/caret frames while retaining 100% of affected files,
    100% of critical error/syntax lines (`E9*`, `F821`, etc.), grouped/capped warnings per rule/file,
    and the final `Found N errors.` summary line.
    """
    by_file: Dict[str, List[Tuple[int, int, str, str]]] = {}
    critical_errors: List[Tuple[str, int, int, str, str]] = []
    code_counts: Dict[str, int] = {}
    summary_tail: List[str] = []
    total_diags = 0

    pending_head: Optional[Tuple[str, str]] = None

    def _is_critical_diag(code: str, msg: str) -> bool:
        return bool(_RUFF_CRITICAL_CODE_RE.match(code)) or "syntaxerror" in msg.lower()

    for ln in lines:
        s_ln = ln.strip()
        if not s_ln:
            pending_head = None
            continue
        m = _LINTER_DIAG_RE.match(ln)
        if m and _looks_like_grep_file_token(m.group("file")):
            fpath = m.group("file")
            lno = int(m.group("line"))
            col = int(m.group("col"))
            code = m.group("code")
            msg = m.group("msg").strip()
            by_file.setdefault(fpath, []).append((lno, col, code, msg))
            if _is_critical_diag(code, msg):
                critical_errors.append((fpath, lno, col, code, msg))
            code_counts[code] = code_counts.get(code, 0) + 1
            total_diags += 1
            pending_head = None
            continue
        m_arr = _LINTER_ARROW_RE.match(ln)
        if m_arr and pending_head is not None and _looks_like_grep_file_token(m_arr.group("file")):
            fpath = m_arr.group("file")
            lno = int(m_arr.group("line"))
            col = int(m_arr.group("col"))
            code, msg = pending_head
            by_file.setdefault(fpath, []).append((lno, col, code, msg))
            if _is_critical_diag(code, msg):
                critical_errors.append((fpath, lno, col, code, msg))
            code_counts[code] = code_counts.get(code, 0) + 1
            total_diags += 1
            pending_head = None
            continue
        m_head = _RUFF_FULL_HEAD_RE.match(ln)
        if m_head:
            pending_head = (m_head.group("code"), m_head.group("msg").strip())
            continue
        pending_head = None
        if s_ln.startswith(("Found ", "Checked ", "All checks passed", "Command exited with code ")) or re.match(
            r"^\[\*\]\s+\d+\s+fixable", s_ln
        ):
            summary_tail.append(s_ln[:140])

    top_codes = ", ".join(
        f"{code} x{cnt}" for code, cnt in sorted(code_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:8]
    )
    header = (
        f"[Linter Diagnostics Digest: {total_diags:,} issue(s) across {len(by_file):,} file(s)"
        + (f" | {top_codes}" if top_codes else "")
        + "]:"
    )
    critical_lines: List[str] = []
    if critical_errors:
        critical_lines.append(f"[Critical Errors ({len(critical_errors)}) - preserved verbatim]:")
        for fpath, lno, col, code, msg in critical_errors:
            critical_lines.append(f"  ! {fpath}:{lno}:{col}: {code} {msg}".rstrip())

    file_summaries: List[str] = []
    for fpath, entries in by_file.items():
        file_codes: Dict[str, int] = {}
        for _, _, code, _ in entries:
            file_codes[code] = file_codes.get(code, 0) + 1
        fc_str = ", ".join(
            f"{c}x{n}" if n > 1 else c for c, n in sorted(file_codes.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
        )
        loc_refs = ", ".join(f"L{lno}" for lno, _, _, _ in entries[:12])
        if len(entries) > 12:
            loc_refs += f", +{len(entries) - 12}"
        file_summaries.append(f"  • {fpath} ({len(entries)}: {fc_str}): {loc_refs}")

    summary_str = " | ".join(summary_tail[-2:]) if summary_tail else ""
    budget = max(2400, max_bytes)
    base_parts = [header, *critical_lines, *file_summaries]
    if summary_str:
        base_parts.append(f"[Summary]: {summary_str}")
    base_text = "\n".join(base_parts)
    if len(base_text.encode("utf-8", errors="replace")) >= budget:
        return base_text

    enriched: List[str] = [header, *critical_lines]
    used = sum(len(x) + 1 for x in enriched)
    rem_cost = sum(len(s) + 1 for s in file_summaries) + (len(summary_str) + 16 if summary_str else 0)
    for idx, (_fpath, entries) in enumerate(by_file.items()):
        s_line = file_summaries[idx]
        enriched.append(s_line)
        used += len(s_line) + 1
        rem_cost -= len(s_line) + 1
        # Group/cap repetitive warnings per rule within each file (max 2 samples per code, max 4 total per file)
        rule_seen: Dict[str, int] = {}
        emitted_for_file = 0
        for lno, col, code, msg in entries:
            if _is_critical_diag(code, msg):
                continue  # Already preserved verbatim in [Critical Errors]
            if rule_seen.get(code, 0) >= 2 or emitted_for_file >= 4:
                continue
            msg_short = msg[:96] + "..." if len(msg) > 96 else msg
            d_line = f"      L{lno}:{col} {code} {msg_short}".rstrip()
            if used + len(d_line) + 1 + rem_cost <= budget:
                enriched.append(d_line)
                used += len(d_line) + 1
                rule_seen[code] = rule_seen.get(code, 0) + 1
                emitted_for_file += 1
    if summary_str:
        enriched.append(f"[Summary]: {summary_str}")
    return "\n".join(enriched)


def _build_swift_build_digest(lines: List[str], max_bytes: int = 8000) -> str:
    """
    Deterministic `swift_build_stdout` digest for `swift build` / `swift test` / compiler logs:
    preserves all `error:` / `warning:` lines and final `Build complete!` / failure summary
    while eliding intermediate `[12/45] Compiling ...` progress lines.
    """
    errors: List[str] = []
    warnings: List[str] = []
    summaries: List[str] = []
    other_head: List[str] = []
    elided_progress = 0

    clean_lines = _strip_harness_shell_wrapper_lines(lines)
    for idx, ln in enumerate(clean_lines):
        s = ln.strip()
        if not s:
            continue
        if _SWIFT_SUMMARY_RE.search(s):
            summaries.append(ln[:240])
            continue
        if _SWIFT_DIAG_RE.search(ln):
            is_err = "error:" in s.lower()
            target_list = errors if is_err else warnings
            target_list.append(ln[:240])
            # Attach up to 2 immediate source/caret lines if present
            for off in (1, 2):
                if idx + off < len(clean_lines):
                    nxt = clean_lines[idx + off]
                    nxt_s = nxt.strip()
                    if nxt_s and (nxt.startswith((" ", "\t")) or "^" in nxt_s or nxt_s.startswith("|")):
                        if not _SWIFT_PROGRESS_RE.match(nxt) and not _SWIFT_DIAG_RE.search(nxt):
                            target_list.append(nxt[:240])
                            continue
                break
            continue
        if _SWIFT_PROGRESS_RE.match(ln):
            elided_progress += 1
            continue
        if len(other_head) < 4:
            other_head.append(ln[:200])

    err_count = sum(1 for ln in errors if _SWIFT_DIAG_RE.search(ln))
    warn_count = sum(1 for ln in warnings if _SWIFT_DIAG_RE.search(ln))
    parts: List[str] = [
        f"[Swift Build Digest: {elided_progress:,} compile/progress lines elided | "
        f"{err_count} error(s), {warn_count} warning(s)]:"
    ]
    if errors:
        parts.append("[Errors - preserved verbatim]:")
        parts.extend(f"  {ln}" for ln in errors)
    if warnings:
        parts.append("[Warnings]:")
        max_warn_lines = 40
        parts.extend(f"  {ln}" for ln in warnings[:max_warn_lines])
        if len(warnings) > max_warn_lines:
            parts.append(f"  ... (+{len(warnings) - max_warn_lines} more warning lines omitted)")
    if not errors and not warnings and other_head:
        parts.extend(f"  {ln}" for ln in other_head[:3])
    if summaries:
        parts.append("[Build Summary]:")
        parts.extend(f"  {ln}" for ln in summaries[-5:])
    digest = "\n".join(parts)
    if len(digest.encode("utf-8", errors="replace")) > max(2400, max_bytes) and not errors:
        return digest[: max(2400, max_bytes)]
    return digest
