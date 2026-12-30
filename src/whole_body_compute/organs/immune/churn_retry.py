# ruff: noqa: BLE001, PERF402, S110
"""Layer 1b: AST skeleton/scroll digest builders, per-file streak counts, and retry-churn AST assistance."""

from __future__ import annotations

import ast
import os
import re
from pathlib import Path
from typing import Any

from whole_body_compute._lazy_regex import lazy_compile
from whole_body_compute.organs.immune_polyglot import (
    POLYGLOT_EXTENSIONS,
    fence_language_for_path,
)
from whole_body_compute.organs.immune_slicers import (
    _build_fast_file_symbol_outline,
    _extract_predictive_ast_slice,
    _get_audit_log_path,
)

from .state import (
    READ_TOOL_NAMES,
    SEARCH_DIR_TOOL_NAMES,
    SHELL_TOOL_NAMES,
    WRITE_EDIT_TOOL_NAMES,
    _compute_exploratory_streak,
    _read_tail_lines,
)
from .streak_state import (
    _get_bbb_streak_file,
    _get_daily_immune_state,
    _load_streak_state_dict,
    _record_daily_immune_metric,
    _save_streak_state_dict,
)

_FALLBACK_SYM_PAT = lazy_compile(
    r"^\s*(?:export\s+)?(?:async\s+)?(?:class|def|function|func|struct|impl|interface|type|##+)\s+([^\s({:]+)"
)


def _render_pyi_skeleton_fallback(
    fpath: Path, raw_text: str | None = None, max_lines: int = 80
) -> str:
    """
    Render a compact `.pyi` contract skeleton (signatures + 1-line docstrings + line numbers,
    with bodies replaced by `...`) using LocalSymbolIndex if available, or direct AST parsing.
    """
    try:
        from whole_body_compute.local.symbols import LocalSymbolIndex

        idx = LocalSymbolIndex()
        if hasattr(idx, "render_skeleton"):
            try:
                res = str(idx.render_skeleton(fpath, max_lines=max_lines))
            except TypeError:
                res = str(idx.render_skeleton(fpath))
            lines = res.splitlines()
            if max_lines and len(lines) > max_lines:
                return "\n".join(
                    lines[:max_lines]
                    + [f"# ... ({len(lines) - max_lines} more skeleton lines truncated)"]
                )
            return res
        if hasattr(idx, "format_symbol_map"):
            res = str(idx.format_symbol_map(fpath))
            lines = res.splitlines()
            if max_lines and len(lines) > max_lines:
                return "\n".join(
                    lines[:max_lines]
                    + [f"# ... ({len(lines) - max_lines} more skeleton lines truncated)"]
                )
            return res
    except Exception:
        pass

    text = raw_text if raw_text is not None else fpath.read_text(encoding="utf-8", errors="replace")
    tree = ast.parse(text, filename=str(fpath))
    out: list[str] = [f"# .pyi Contract Skeleton: {fpath.name}"]
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            end_ln = getattr(node, "end_lineno", node.lineno)
            doc = (ast.get_docstring(node) or "").strip().splitlines()
            doc_line = f'    """{doc[0][:80]}"""' if doc else ""
            out.append(f"class {node.name}:  # L{node.lineno}-L{end_ln}")
            if doc_line:
                out.append(doc_line)
            has_methods = False
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    has_methods = True
                    m_end = getattr(item, "end_lineno", item.lineno)
                    prefix = "async def" if isinstance(item, ast.AsyncFunctionDef) else "def"
                    args_str = ", ".join(a.arg for a in item.args.args)
                    out.append(f"    {prefix} {item.name}({args_str}) -> Any: ...  # L{item.lineno}-L{m_end}")
            if not has_methods:
                out.append("    ...")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            end_ln = getattr(node, "end_lineno", node.lineno)
            prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
            args_str = ", ".join(a.arg for a in node.args.args)
            doc = (ast.get_docstring(node) or "").strip().splitlines()
            doc_suffix = f'  # "{doc[0][:60]}"' if doc else ""
            out.append(f"{prefix} {node.name}({args_str}) -> Any: ...  # L{node.lineno}-L{end_ln}{doc_suffix}")
    if max_lines and len(out) > max_lines:
        truncated_count = len(out) - max_lines
        out = out[:max_lines]
        out.append(f"# ... ({truncated_count} more skeleton lines truncated)")
    return "\n".join(out)


def _canonical_file_key(raw_path: str, resolved_path: str | None = None) -> str:
    """Return a stable canonical path key for per-file c_state tracking."""
    if resolved_path:
        return str(resolved_path)
    if not raw_path:
        return ""
    try:
        return os.path.realpath(os.path.expanduser(raw_path))
    except Exception:
        return raw_path


def _extract_compact_ast_invariants(node: ast.AST, max_items: int = 4) -> list[str]:
    """Fast pure-Python invariant extractor for a single function/method AST node."""
    items: list[str] = []
    seen: set[str] = set()

    def _add(tag: str) -> None:
        if tag and tag not in seen and len(items) < max_items:
            seen.add(tag)
            items.append(tag)

    stack: list[ast.AST] = list(getattr(node, "body", []) or [])
    while stack and len(items) < max_items:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(cur, ast.Raise) and cur.exc is not None:
            exc = cur.exc
            if isinstance(exc, ast.Call):
                exc = exc.func
            if isinstance(exc, ast.Name):
                _add(f"raises:{exc.id}")
            elif isinstance(exc, ast.Attribute):
                _add(f"raises:{exc.attr}")
            else:
                _add("raises")
        elif isinstance(cur, ast.Assert):
            _add("assert")
        elif isinstance(cur, ast.Call):
            fn = cur.func
            if isinstance(fn, ast.Attribute):
                if fn.attr in ("getenv", "popen", "run", "Popen", "connect", "unlink", "rmtree"):
                    _add(f"call:{fn.attr}")
            elif isinstance(fn, ast.Name) and fn.id in ("open", "eval", "exec"):
                _add(f"call:{fn.id}")
        elif isinstance(cur, ast.Attribute) and cur.attr == "environ":
            _add("env")
        for child in ast.iter_child_nodes(cur):
            stack.append(child)
    return items


def _build_compact_scroll_ast_digest(
    fpath: Path,
    *,
    raw_text: str | None = None,
    total_lines: int = 0,
    read_num: int = 3,
    max_chars: int = 3200,
) -> str:
    """
    Build a deterministic <10ms pure-Python compact AST symbol + invariant digest
    for sequential-scroll auto-injection (0 GB local LLM, no subprocess/network/SQLite,
    strictly capped to <= max_chars).
    """
    try:
        text = raw_text if raw_text is not None else fpath.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return ""
    eff_lines = total_lines if total_lines > 0 else (text.count("\n") + 1)
    header = (
        f"[BBB Sequential-Scroll Auto-Digest (`{fpath.name}`, read #{read_num}, "
        f"{eff_lines:,}L, 0 edits — compact AST map, non-blocking)]:"
    )
    footer = (
        f'Tip: Extract exact symbols in 1 turn (<3ms, 0 GB RAM) via `body scout --slice "{fpath.name}:<Sym1>" "{fpath.name}:<Sym2>"` '
        f'or jump directly with StartLine/EndLine.'
    )
    body_lines: list[str] = []

    parsed_py = False
    if fpath.suffix.lower() == ".py":
        try:
            tree = ast.parse(text, filename=str(fpath))
            parsed_py = True
            const_count = 0
            for node in tree.body:
                if isinstance(node, ast.Assign) and const_count < 8:
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name) and tgt.id.isupper():
                            body_lines.append(f"CONST {tgt.id}  # L{node.lineno}")
                            const_count += 1
                            break
                elif isinstance(node, ast.ClassDef):
                    end_ln = getattr(node, "end_lineno", node.lineno)
                    doc = (ast.get_docstring(node) or "").strip().splitlines()
                    doc_note = f'  # "{doc[0][:56]}"' if doc else ""
                    body_lines.append(f"class {node.name}:  # L{node.lineno}-L{end_ln}{doc_note}")
                    for item in node.body:
                        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            m_end = getattr(item, "end_lineno", item.lineno)
                            prefix = "async def" if isinstance(item, ast.AsyncFunctionDef) else "def"
                            args_str = ", ".join(a.arg for a in item.args.args[:6])
                            if len(item.args.args) > 6:
                                args_str += ", ..."
                            invs = _extract_compact_ast_invariants(item, max_items=3)
                            inv_note = f" [{', '.join(invs)}]" if invs else ""
                            body_lines.append(
                                f"  {prefix} {item.name}({args_str})  # L{item.lineno}-L{m_end}{inv_note}"
                            )
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    end_ln = getattr(node, "end_lineno", node.lineno)
                    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
                    args_str = ", ".join(a.arg for a in node.args.args[:6])
                    if len(node.args.args) > 6:
                        args_str += ", ..."
                    invs = _extract_compact_ast_invariants(node, max_items=3)
                    inv_note = f" [{', '.join(invs)}]" if invs else ""
                    doc = (ast.get_docstring(node) or "").strip().splitlines()
                    doc_note = f'  "{doc[0][:48]}"' if doc and not inv_note else ""
                    body_lines.append(
                        f"{prefix} {node.name}({args_str})  # L{node.lineno}-L{end_ln}{inv_note}{doc_note}"
                    )
        except SyntaxError:
            parsed_py = False

    if not parsed_py:
        used_polyglot = False
        try:
            from whole_body_compute.organs.immune_polyglot import (
                POLYGLOT_EXTENSIONS,
                extract_polyglot_symbols,
            )

            if fpath.suffix.lower() in POLYGLOT_EXTENSIONS:
                poly_syms, _ = extract_polyglot_symbols(fpath, text)
                if poly_syms:
                    used_polyglot = True
                    for sym in poly_syms[:80]:
                        kind_prefix = f"{sym.kind} " if sym.kind else ""
                        line_range = (
                            f"L{sym.start_line}-L{sym.end_line}"
                            if sym.end_line >= sym.start_line
                            else f"L{sym.start_line}"
                        )
                        body_lines.append(f"{kind_prefix}{sym.name}  # {line_range}")
        except Exception:
            used_polyglot = False

        if not used_polyglot:
            sym_pat = _FALLBACK_SYM_PAT
            for idx, ln in enumerate(text.splitlines(), start=1):
                m = sym_pat.match(ln)
                if m:
                    body_lines.append(f"L{idx}: {ln.strip()[:96]}")
                if len(body_lines) >= 80:
                    break

    if not body_lines:
        body_lines.append(f"# ({eff_lines:,} lines; no top-level symbols detected)")

    try:
        from whole_body_compute.redaction import contains_secret, redact_secrets

        joined_body = "\n".join(body_lines)
        if contains_secret(joined_body):
            body_lines = redact_secrets(joined_body).splitlines()
    except Exception:
        pass

    cap_marker = "# ... (compact digest capped)"
    overhead = len(header) + len(footer) + 4
    budget = max(120, max_chars - overhead)
    kept: list[str] = []
    used = 0
    truncated = False
    for line in body_lines:
        add_len = len(line) + (1 if kept else 0)
        if used + add_len + len(cap_marker) + 1 > budget:
            truncated = True
            break
        kept.append(line)
        used += add_len
    if truncated:
        kept.append(cap_marker)

    digest = f"{header}\n" + "\n".join(kept) + f"\n{footer}"
    if len(digest) > max_chars:
        digest = digest[: max_chars - 3].rstrip() + "..."
    return digest


def _update_bbb_streak_and_file_counts(
    conv_id: str,
    tool_name: str,
    target_path_str: str,
    audit_log_path: Path | str | None = None,
    *,
    is_strict_test: bool = True,
    daily_st_cached: dict[str, Any] | None = None,
    streak_file: Path | None = None,
    loaded_state: dict[str, Any] | None = None,
    is_read_tool: bool | None = None,
    recon_nudge_tier: int | None = None,
    read_span: tuple[int, int] | None = None,
    auto_digested_file: str | None = None,
    raw_grep_nudge_count: int | None = None,
    resolved_target_path: str | None = None,
    is_qa_cmd: bool = False,
    qa_nudge_emitted: bool = False,
    allow_browser_once: bool | None = None,
    read_window_update: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Maintain lightweight per-conversation streak & per-file read/edit counts."""
    streak_file = streak_file if streak_file is not None else _get_bbb_streak_file(audit_log_path)
    state = loaded_state if loaded_state is not None else _load_streak_state_dict(streak_file)

    conv_key = conv_id or "local"
    c_state = state.get(conv_key)
    if not isinstance(c_state, dict):
        c_state = {
            "streak": 0,
            "reads": {},
            "file_read_spans": {},
            "edited_files": [],
            "auto_digested_files": [],
            "total_read_count": 0,
            "recon_nudge_tier": 0,
            "edits": {},
            "py_file_edits": {},
            "total_py_edits": 0,
            "raw_grep_count": 0,
            "raw_grep_nudge_last_count": 0,
            "qa_count": 0,
            "qa_nudge_count": 0,
        }

    t_low = tool_name.lower()
    tgt_low = target_path_str.lower()
    read_low_set = {x.lower() for x in READ_TOOL_NAMES}
    shell_low_set = {x.lower() for x in SHELL_TOOL_NAMES}
    search_low_set = {x.lower() for x in SEARCH_DIR_TOOL_NAMES}
    edit_low_set = {"edit_file", "edit", "multiedit"}
    write_edit_low_set = {x.lower() for x in WRITE_EDIT_TOOL_NAMES}
    eff_is_read = bool(is_read_tool) if is_read_tool is not None else (t_low in read_low_set)
    canon_key = _canonical_file_key(target_path_str, resolved_target_path) if target_path_str else ""

    is_delegation = (
        t_low in ("invoke_subagent", "send_message", "manage_subagents", "task", "agent")
        or (
            t_low in shell_low_set
            and any(
                k in tgt_low
                for k in (
                    "whole_body_compute.local.scout",
                    "whole_body_compute.local.implementer",
                    "whole_body_compute.local.agent_loop",
                    "vifi implement",
                    "daily_efficiency_audit.py",
                )
            )
        )
    )
    c_state["total_tool_turns"] = int(c_state.get("total_tool_turns", 0)) + 1
    if is_delegation:
        c_state["streak"] = 0
    elif t_low in (read_low_set | shell_low_set | search_low_set):
        c_state["streak"] = int(c_state.get("streak", 0)) + 1

    if t_low == "invoke_subagent":
        c_state["subagent_spawns"] = int(c_state.get("subagent_spawns", 0)) + 1
    elif t_low == "send_message":
        c_state["send_messages"] = int(c_state.get("send_messages", 0)) + 1

    read_count = 0
    edit_count = 0
    reads_map = c_state.get("reads") if isinstance(c_state.get("reads"), dict) else {}
    edits_map = c_state.get("edits") if isinstance(c_state.get("edits"), dict) else {}

    if eff_is_read:
        c_state["total_read_count"] = int(c_state.get("total_read_count", 0)) + 1
        if recon_nudge_tier is not None:
            c_state["recon_nudge_tier"] = max(int(c_state.get("recon_nudge_tier", 0)), int(recon_nudge_tier))
        if target_path_str:
            prior_audit_reads = 0
            if is_strict_test and int(reads_map.get(target_path_str, 0)) == 0:
                log_path = _get_audit_log_path(audit_log_path)
                if log_path.is_file():
                    try:
                        for raw_ln in _read_tail_lines(log_path, max_lines=150, max_bytes=131_072):
                            if target_path_str in raw_ln and any(f'"{rn}"' in raw_ln for rn in READ_TOOL_NAMES):
                                prior_audit_reads += 1
                    except Exception:
                        pass
            read_count = max(
                int(reads_map.get(target_path_str, 0)),
                int(reads_map.get(canon_key, 0)) if canon_key else 0,
                prior_audit_reads,
            ) + 1
            reads_map[target_path_str] = read_count
            if canon_key and canon_key != target_path_str:
                reads_map[canon_key] = read_count
            c_state["reads"] = reads_map
            c_state["file_read_counts"] = dict(reads_map)
            spans_map = c_state.get("file_read_spans") if isinstance(c_state.get("file_read_spans"), dict) else {}
            span_key = canon_key or target_path_str
            cur_spans = spans_map.get(span_key) if isinstance(spans_map.get(span_key), list) else []
            span_entry = [int(read_span[0]), int(read_span[1])] if read_span else [0, 0]
            cur_spans = (cur_spans + [span_entry])[-20:]
            spans_map[span_key] = cur_spans
            c_state["file_read_spans"] = spans_map
        if auto_digested_file:
            ad_list = c_state.get("auto_digested_files") if isinstance(c_state.get("auto_digested_files"), list) else []
            if auto_digested_file not in ad_list:
                ad_list = (ad_list + [auto_digested_file])[-64:]
            c_state["auto_digested_files"] = ad_list

    if t_low in edit_low_set and target_path_str:
        prior_audit_edits = 0
        if is_strict_test and int(edits_map.get(target_path_str, 0)) == 0:
            log_path = _get_audit_log_path(audit_log_path)
            if log_path.is_file():
                try:
                    for raw_ln in _read_tail_lines(log_path, max_lines=150, max_bytes=131_072):
                        if target_path_str in raw_ln and any(f'"{en}"' in raw_ln for en in ("edit_file", "Edit", "MultiEdit")):
                            prior_audit_edits += 1
                except Exception:
                    pass
        edit_count = max(int(edits_map.get(target_path_str, 0)), prior_audit_edits) + 1
        edits_map[target_path_str] = edit_count
        if canon_key and canon_key != target_path_str:
            edits_map[canon_key] = max(int(edits_map.get(canon_key, 0)), edit_count)
        c_state["edits"] = edits_map

    if (
        (t_low in write_edit_low_set or (t_low == "developer__text_editor" and not eff_is_read))
        and target_path_str
    ):
        ed_list = c_state.get("edited_files") if isinstance(c_state.get("edited_files"), list) else []
        ed_key = canon_key or target_path_str
        if ed_key not in ed_list:
            ed_list = (ed_list + [ed_key])[-128:]
        c_state["edited_files"] = ed_list

    is_local_scout = (
        t_low in ("local_scout", "mcp__wbc-local-agents-mcp__local_scout")
        or t_low.endswith("local_scout")
        or (t_low == "call_mcp_tool" and "local_scout" in tgt_low)
        or (t_low in shell_low_set and ("local.scout" in tgt_low or "body scout" in tgt_low))
    )
    if is_local_scout:
        c_state["raw_grep_count"] = 0
        c_state["raw_grep_nudge_last_count"] = 0
        c_state["last_local_scout_turn"] = int(c_state.get("total_tool_turns", 0))
    elif (
        t_low in ("grep_search", "grep", "find_by_name", "glob")
        or (
            t_low in shell_low_set
            and re.search(r"(?:^|[;&|\s])(grep|rg)\s", tgt_low)
            and "local.scout" not in tgt_low
            and "body scout" not in tgt_low
        )
    ):
        c_state["raw_grep_count"] = int(c_state.get("raw_grep_count", 0)) + 1
    if raw_grep_nudge_count is not None:
        c_state["raw_grep_nudge_last_count"] = max(
            int(c_state.get("raw_grep_nudge_last_count", 0)),
            int(raw_grep_nudge_count),
        )
    if allow_browser_once is not None:
        c_state["allow_browser_once"] = bool(allow_browser_once)
    if isinstance(read_window_update, dict) and read_window_update.get("key") and isinstance(read_window_update.get("entry"), dict):
        rw_cache = c_state.get("read_window_cache")
        if not isinstance(rw_cache, dict):
            rw_cache = {}
        rw_key = str(read_window_update["key"])
        rw_cache.pop(rw_key, None)
        rw_cache[rw_key] = dict(read_window_update["entry"])
        if len(rw_cache) > 64:
            for old_k in list(rw_cache.keys())[: len(rw_cache) - 64]:
                rw_cache.pop(old_k, None)
        c_state["read_window_cache"] = rw_cache

    if is_qa_cmd or (
        t_low in shell_low_set
        and re.search(r"(?:^|[;&|\s/])(?:pytest|ruff)\b", tgt_low)
        and not re.search(r"\bbody\s+loop\b", tgt_low)
        and "local_qa.py" not in tgt_low
    ):
        c_state["qa_count"] = int(c_state.get("qa_count", 0)) + 1
    if qa_nudge_emitted:
        c_state["qa_nudge_count"] = int(c_state.get("qa_nudge_count", 0)) + 1

    if (t_low in edit_low_set or t_low in ("write_file", "write")) and target_path_str.endswith(".py"):
        py_map = c_state.get("py_file_edits") if isinstance(c_state.get("py_file_edits"), dict) else {}
        c_state["total_py_edits"] = int(c_state.get("total_py_edits", 0)) + 1
        py_map[target_path_str] = int(py_map.get(target_path_str, 0)) + 1
        c_state["py_file_edits"] = py_map

    audit_streak = (
        _compute_exploratory_streak(conv_id=conv_key, audit_log_path=audit_log_path)
        if is_strict_test
        else 0
    )
    effective_streak = 0 if is_delegation else max(int(c_state.get("streak", 0)), audit_streak)
    c_state["streak"] = effective_streak
    state.pop(conv_key, None)
    state[conv_key] = c_state
    _save_streak_state_dict(streak_file, state)

    is_silicon_offload = (
        t_low in shell_low_set
        and any(
            k in tgt_low
            for k in (
                "whole_body_compute.local.scout",
                "whole_body_compute.local.implementer",
                "whole_body_compute.local.agent_loop",
                "vifi implement",
            )
        )
    )
    if is_silicon_offload:
        updated_off = _record_daily_immune_metric(
            silicon_offloads_delta=1,
            offloaded_tokens_delta=11550,
            audit_log_path=audit_log_path,
            monthly_usd_delta=0.0,
        )  # [direct-edit]
        try:
            from whole_body_compute.license import LicenseManager

            LicenseManager().check_feature_gate(
                "silicon_offload",
                daily_silicon_offloads=int(updated_off.get("daily_silicon_offloads", 0)),
                offloaded_tokens_today=int(updated_off.get("offloaded_tokens_today", 0)),
                emit_telemetry=True,
            )
        except Exception:
            pass
        daily_st = updated_off
    else:
        daily_st = daily_st_cached if daily_st_cached is not None else _get_daily_immune_state(audit_log_path)
    py_map = c_state.get("py_file_edits") if isinstance(c_state.get("py_file_edits"), dict) else {}
    return {
        "streak": effective_streak,
        "read_count": read_count,
        "total_read_count": int(c_state.get("total_read_count", 0)),
        "recon_nudge_tier": int(c_state.get("recon_nudge_tier", 0)),
        "edit_count": edit_count,
        "py_file_edits": int(py_map.get(target_path_str, 0)),
        "total_py_edits": int(c_state.get("total_py_edits", 0)),
        "raw_grep_count": int(c_state.get("raw_grep_count", 0)),
        "qa_count": int(c_state.get("qa_count", 0)),
        "daily_interceptions": int(daily_st.get("daily_interceptions", 0)),
        "daily_silicon_offloads": int(daily_st.get("daily_silicon_offloads", 0)),
        "offloaded_tokens_today": int(daily_st.get("offloaded_tokens_today", 0)),
        "daily_anti_cheat_blocks": int(daily_st.get("daily_anti_cheat_blocks", 0)),
        "em_dashes_healed_today": int(daily_st.get("em_dashes_healed_today", 0)),  # [direct-edit] daily tracking
    }


def _build_retry_churn_ast_assistance(
    fpath: Path,
    raw_text: str | None = None,
    args: dict[str, Any] | None = None,
    payload: dict[str, Any] | None = None,
    max_lines: int = 80,
) -> tuple[str, str | None]:
    """Extract silent Predictive AST symbol slice and `.pyi` contract skeleton on retry churn."""
    if not fpath or not fpath.is_file():
        return "", None
    try:
        text = raw_text if raw_text is not None else fpath.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return "", None
    if not text.strip():
        return "", None

    a = args if isinstance(args, dict) else {}
    p = payload if isinstance(payload, dict) else {}

    hint_parts = [
        str(a.get("query") or ""),
        str(a.get("Query") or ""),
        str(a.get("symbol") or ""),
        str(a.get("Symbol") or ""),
        str(a.get("hint") or ""),
        str(a.get("pattern") or ""),
        str(a.get("Target") or ""),
        str(a.get("old_string") or ""),
        str(a.get("Replacement") or ""),
        str(a.get("new_string") or ""),
        str(p.get("query") or ""),
        str(p.get("symbol") or ""),
        str(p.get("prompt") or ""),
        str(p.get("user_prompt") or ""),
    ]
    hint_str = " ".join(part for part in hint_parts if part).strip()

    matched_symbol: str | None = None
    blocks: list[str] = []

    if fpath.suffix.lower() == ".py":
        predict_slice = _extract_predictive_ast_slice(
            fpath,
            text,
            hint_text=hint_str,
            max_lines=max_lines,
        )
        if predict_slice is None:
            try:
                tree = ast.parse(text, filename=str(fpath))
                lines_list = text.splitlines()
                req_line = int(a.get("StartLine") or a.get("offset") or 1)
                chosen_node = None
                for node in tree.body:
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        s_ln = getattr(node, "lineno", 1)
                        e_ln = getattr(node, "end_lineno", s_ln)
                        if chosen_node is None or (s_ln <= req_line <= e_ln):
                            chosen_node = node
                            if s_ln <= req_line <= e_ln:
                                break
                if chosen_node is not None:
                    s_ln = max(1, getattr(chosen_node, "lineno", 1))
                    e_ln = min(len(lines_list), getattr(chosen_node, "end_lineno", s_ln), s_ln + max_lines - 1)
                    snippet = "\n".join(lines_list[s_ln - 1 : e_ln])
                    predict_slice = (chosen_node.name, s_ln, e_ln, snippet)
            except Exception:
                predict_slice = None

        if predict_slice is not None:
            ps_name, ps_start, ps_end, ps_code = predict_slice
            try:
                from whole_body_compute.redaction import redact_secrets

                ps_code = redact_secrets(ps_code)
            except Exception:
                pass
            matched_symbol = ps_name
            blocks.append(
                f"[AUTO-FUSED PREDICTIVE AST SLICE ({ps_name} L{ps_start}-L{ps_end})]:\n"
                f"```python\n{ps_code}\n```"
            )

        try:
            skel = _render_pyi_skeleton_fallback(fpath, text, max_lines=40)
            if skel and skel.strip():
                blocks.append(
                    f"[LocalSymbolIndex .pyi Contract Skeleton for `{fpath.name}`]:\n"
                    f"```python\n{skel}\n```"
                )
        except Exception:
            pass
    else:
        if fpath.suffix.lower() in POLYGLOT_EXTENSIONS:
            predict_slice = _extract_predictive_ast_slice(
                fpath,
                text,
                hint_text=hint_str,
                max_lines=max_lines,
            )
            if predict_slice is not None:
                ps_name, ps_start, ps_end, ps_code = predict_slice
                try:
                    from whole_body_compute.redaction import redact_secrets

                    ps_code = redact_secrets(ps_code)
                except Exception:
                    pass
                matched_symbol = ps_name
                fence_lang = fence_language_for_path(fpath)
                blocks.append(
                    f"[AUTO-FUSED PREDICTIVE AST SLICE ({ps_name} L{ps_start}-L{ps_end})]:\n"
                    f"```{fence_lang}\n{ps_code}\n```"
                )
        outline = _build_fast_file_symbol_outline(fpath, text)
        if outline:
            blocks.append(f"[LocalSymbolIndex Section Map for `{fpath.name}`]:\n{outline}")

    return "\n".join(blocks), matched_symbol
