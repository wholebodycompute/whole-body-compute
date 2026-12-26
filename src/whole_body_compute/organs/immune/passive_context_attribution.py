"""Grounded, conservative passive-context attribution for `AGENTS.md` hot-maps and `.agents/rules/`."""

from __future__ import annotations

import contextlib
import json
import os
import re
import shlex
import time
from pathlib import Path
from typing import Any

_TAIL_BYTES = 32 * 1024
_MAX_AGENTS_BYTES = 256 * 1024
_MAX_CACHE = 64
_HOT_MAP_CACHE: dict[tuple[str, int], tuple[frozenset[str], frozenset[str], int]] = {}
_RULE_MAP_CACHE: dict[tuple[str, int], frozenset[str]] = {}
_HOT_PATH_RE = re.compile(
    r"(?<![:/A-Za-z0-9_.-])([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+\.[A-Za-z0-9]{1,8})(?=[:#`\"'\s,)\]]|$)"
)
_GROUPED_DIR_LINE_RE = re.compile(r"`([A-Za-z0-9_./-]+/)`[^:\n]*:\s*(.+)")
_GROUPED_FILE_RE = re.compile(
    r"^([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*\.[A-Za-z0-9]{1,8})$"
)
_HOT_MAP_HEADING_RE = re.compile(
    r"(?m)^##\s+(?:WBC Generated Hot-Map|Generated Repo Hot-Map)\b.*$"
)
_SCOUT_CMD_RE = re.compile(r"\b(?:body|wbc)\s+scout\b")
_SKILL_MD_RE = re.compile(r"(?:^|/)skills/([^/]+)/SKILL\.md$", re.IGNORECASE)
_SHELL_SEARCH_RE = re.compile(
    r"^\s*(?:cd\s+[^&;\n]+(?:&&|;)\s*)*(?:rg|grep|find|ag|fd)\b"
)
_GENERIC_BASENAMES = frozenset(
    {
        "__init__.py",
        "readme.md",
        "skill.md",
        "agents.md",
        "index.html",
        "index.ts",
        "index.js",
        "main.py",
        "utils.py",
        "constants.py",
        "types.py",
    }
)
_READ_TOOLS = frozenset({"read_file", "view_file", "Read", "NotebookRead"})
_DIRECT_FILE_TOOLS = _READ_TOOLS | frozenset(
    {
        "edit_file",
        "write_file",
        "Edit",
        "MultiEdit",
        "Write",
        "NotebookEdit",
        "replace_file_content",
        "multi_replace_file_content",
        "write_to_file",
        "patch",
    }
)
_SEARCH_TOOLS = frozenset(
    {
        "grep_search",
        "Grep",
        "find_by_name",
        "Glob",
        "list_dir",
        "LS",
        "ripgrep",
        "search_files",
        "find_files",
    }
)
_SHELL_TOOLS = frozenset({"run_command", "Bash", "execute_command", "developer__shell"})
_PATH_KEYS = (
    "TargetFile",
    "file_path",
    "AbsolutePath",
    "target_file",
    "path",
    "Path",
    "notebook_path",
    "filepath",
    "filename",
    "file",
    "target",
)


def _load_hot_map_with_tax(
    repo_root: Path,
) -> tuple[frozenset[str], frozenset[str], int]:
    agents_md = repo_root / "AGENTS.md"
    try:
        if agents_md.is_symlink() or not agents_md.is_file():
            return frozenset(), frozenset(), 300
        key = (str(agents_md), int(agents_md.stat().st_mtime_ns))
        if key in _HOT_MAP_CACHE:
            return _HOT_MAP_CACHE[key]
        text = agents_md.read_text(encoding="utf-8", errors="replace")[
            :_MAX_AGENTS_BYTES
        ]
    except OSError:
        return frozenset(), frozenset(), 300
    rel_paths, basenames = set(), set()
    for m in _HOT_PATH_RE.finditer(text):
        if "://" in text[max(0, m.start() - 6) : m.start()]:
            continue
        cand = m.group(1).lstrip("./").replace("\\", "/")
        rel_paths.add(cand)
        base = cand.rsplit("/", 1)[-1].lower()
        if base not in _GENERIC_BASENAMES:
            basenames.add(base)
    for gm in _GROUPED_DIR_LINE_RE.finditer(text):
        dir_prefix = gm.group(1).lstrip("./").replace("\\", "/")
        if dir_prefix and not dir_prefix.endswith("/"):
            dir_prefix += "/"
        for raw_part in gm.group(2).split(","):
            tok = raw_part.strip().strip("`\"'")
            if not tok or tok.startswith("+"):
                continue
            tok_first = tok.split()[0].strip("`\"',;)")
            if not _GROUPED_FILE_RE.match(tok_first):
                continue
            tok_clean = tok_first.lstrip("./").replace("\\", "/")
            cand = (
                tok_clean
                if tok_clean.startswith(dir_prefix)
                else f"{dir_prefix}{tok_clean}"
            )
            rel_paths.add(cand)
            base = cand.rsplit("/", 1)[-1].lower()
            if base not in _GENERIC_BASENAMES:
                basenames.add(base)
    prompt_tax_tokens = 300
    hm_match = _HOT_MAP_HEADING_RE.search(text)
    if hm_match is not None:
        sec_start = hm_match.start()
        body_after = text[hm_match.end() :]
        end_candidates = []
        shield_end = body_after.find("<!-- /WBC-BBB-SHIELD -->")
        if shield_end != -1:
            end_candidates.append(shield_end)
        next_h2 = re.search(r"\n##\s+", body_after)
        if next_h2 is not None:
            end_candidates.append(next_h2.start())
        sec_end = (
            hm_match.end() + min(end_candidates) if end_candidates else len(text)
        )
        section_bytes = len(text[sec_start:sec_end].encode("utf-8"))
        full_tok = max(1, section_bytes // 4)
        prompt_tax_tokens = max(80, min(350, round(full_tok * 0.25)))
    res = (frozenset(rel_paths), frozenset(basenames), prompt_tax_tokens)
    if len(_HOT_MAP_CACHE) >= _MAX_CACHE:
        _HOT_MAP_CACHE.clear()
    _HOT_MAP_CACHE[key] = res
    return res


def _load_hot_map(repo_root: Path) -> tuple[frozenset[str], frozenset[str]]:
    rel_paths, basenames, _ = _load_hot_map_with_tax(repo_root)
    return rel_paths, basenames


def _load_rule_names(repo_root: Path) -> frozenset[str]:
    rules_dir = repo_root / ".agents" / "rules"
    try:
        if rules_dir.is_symlink() or not rules_dir.is_dir():
            return frozenset()
        key = (str(rules_dir), int(rules_dir.stat().st_mtime_ns))
        if key in _RULE_MAP_CACHE:
            return _RULE_MAP_CACHE[key]
        names = frozenset(
            p.name.lower()
            for p in rules_dir.iterdir()
            if p.suffix.lower() == ".md" and p.is_file()
        )
    except OSError:
        return frozenset()
    if len(_RULE_MAP_CACHE) >= _MAX_CACHE:
        _RULE_MAP_CACHE.clear()
    _RULE_MAP_CACHE[key] = names
    return names


def _coerce_args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip().startswith("{"):
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {}
        except ValueError:
            return {}
    return {}


def _extract_event_pairs(ev: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    if str(ev.get("type") or "").strip() == "TOOL_CALL":
        tc = ev.get("toolCall") if isinstance(ev.get("toolCall"), dict) else {}
        name = str(ev.get("toolName") or ev.get("name") or tc.get("name") or "").strip()
        return (
            [
                (
                    name,
                    _coerce_args(
                        tc.get("args")
                        or tc.get("input")
                        or ev.get("args")
                        or ev.get("input")
                    ),
                )
            ]
            if name
            else []
        )
    direct = str(
        ev.get("tool")
        or ev.get("tool_name")
        or ev.get("name")
        or ev.get("toolName")
        or ""
    ).strip()
    if direct:
        args = _coerce_args(
            ev.get("args")
            or ev.get("input")
            or ev.get("arguments")
            or ev.get("tool_input")
        )
        return [(direct, {**ev, **args} if args else ev)]
    pairs: list[tuple[str, dict[str, Any]]] = []
    msg = ev.get("message") if isinstance(ev.get("message"), dict) else None
    for cont in (ev, msg) if msg is not None else (ev,):
        for tc in (
            cont.get("tool_calls") if isinstance(cont.get("tool_calls"), list) else ()
        ):
            if isinstance(tc, dict):
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                tn = str(
                    tc.get("name") or tc.get("tool") or fn.get("name") or ""
                ).strip()
                if tn:
                    pairs.append(
                        (
                            tn,
                            _coerce_args(
                                tc.get("args")
                                or tc.get("input")
                                or tc.get("arguments")
                                or fn.get("arguments")
                            ),
                        )
                    )
        for blk in cont.get("content") if isinstance(cont.get("content"), list) else ():
            if (
                isinstance(blk, dict)
                and blk.get("type") == "tool_use"
                and str(blk.get("name") or "").strip()
            ):
                pairs.append((str(blk["name"]).strip(), _coerce_args(blk.get("input"))))
    return pairs


def _read_turn_events_from_transcript(
    transcript_path: Path | str | None,
) -> list[tuple[str, dict[str, Any]]]:
    if not transcript_path:
        return []
    tp = Path(transcript_path).expanduser()
    try:
        if tp.is_symlink() or not tp.is_file():
            return []
        size = tp.stat().st_size
        with tp.open("rb") as fh:
            if size > _TAIL_BYTES:
                fh.seek(size - _TAIL_BYTES)
            chunk = fh.read(_TAIL_BYTES).decode("utf-8", errors="replace")
    except OSError:
        return []
    events: list[tuple[str, dict[str, Any]]] = []
    for line in chunk.splitlines():
        s = line.strip()
        if not s.startswith("{"):
            continue
        try:
            obj = json.loads(s)
        except ValueError:
            continue
        if not isinstance(obj, dict):
            continue
        role = str(obj.get("role") or obj.get("type") or "").strip().lower()
        msg = obj.get("message") if isinstance(obj.get("message"), dict) else obj
        content = msg.get("content")
        is_user = obj.get("type") == "USER_INPUT" or (
            role == "user"
            and (
                any(
                    isinstance(b, dict) and b.get("type") != "tool_result"
                    for b in content
                )
                if isinstance(content, list)
                else True
            )
        )
        if is_user:
            events.clear()
        else:
            events.extend(_extract_event_pairs(obj))
    return events


def _is_compact_state_card(card_path: Path) -> bool:
    try:
        if card_path.is_symlink() or not card_path.is_file():
            return False
        head = card_path.read_text(encoding="utf-8", errors="ignore")[:2048]
        return "<!-- WBC-GENERATED-STATE -->" in head or "```yaml pipeline-state" in head
    except OSError:
        return False


def _estimate_agents_corpus_bytes(root: Path) -> int:
    agents_dir = root / ".agents"
    if not agents_dir.is_dir():
        return 0
    total = 0
    with contextlib.suppress(OSError):
        for md_path in agents_dir.glob("*.md"):
            if md_path.is_file() and not md_path.is_symlink():
                total += md_path.stat().st_size
    db_file = agents_dir / "state.db"
    if db_file.is_file():
        with contextlib.suppress(Exception):
            from whole_body_compute.onboarding.work_state_store import list_items

            for it in list_items(root):
                total += len(json.dumps(it, separators=(",", ":")).encode("utf-8"))
    return total


def _strip_slice_spec(spec: str) -> str:
    s = spec.strip().strip("\"'`")
    if not s:
        return ""
    if "#" in s:
        s = s.split("#", 1)[0]
    colon_idx = s.find(":", 2)
    if colon_idx != -1:
        s = s[:colon_idx]
    return s.strip()


def _has_file_ext(path_str: str) -> bool:
    if not path_str or path_str.endswith(("/", "\\")):
        return False
    base = path_str.replace("\\", "/").rsplit("/", 1)[-1]
    return bool(re.search(r"[^/\\]\.[A-Za-z0-9]{1,8}$", base))


def _extract_scout_targets(
    tool_name: str, args: dict[str, Any]
) -> tuple[list[str], bool]:
    is_direct = tool_name == "local_scout" or tool_name.endswith("_local_scout")
    is_lazy = (
        tool_name == "call_mcp_tool"
        and str(args.get("ToolName") or args.get("tool_name") or "").strip()
        == "local_scout"
    )
    if is_direct or is_lazy:
        inner = (
            _coerce_args(args.get("Arguments") or args.get("arguments"))
            if is_lazy
            else args
        )
        targets: list[str] = []
        slices_val = inner.get("slices")
        if isinstance(slices_val, list):
            for item in slices_val:
                if isinstance(item, str) and item.strip():
                    cleaned = _strip_slice_spec(item)
                    if cleaned and cleaned not in targets:
                        targets.append(cleaned)
        target_val = inner.get("target")
        if isinstance(target_val, str) and target_val.strip():
            cleaned_t = _strip_slice_spec(target_val)
            if cleaned_t:
                if _has_file_ext(cleaned_t):
                    if cleaned_t not in targets:
                        targets.append(cleaned_t)
                elif not targets:
                    return [], True
        return targets, False
    if tool_name in _SHELL_TOOLS:
        cmd = str(
            args.get("CommandLine") or args.get("command") or args.get("cmd") or ""
        )
        if _SCOUT_CMD_RE.search(cmd) and "--slice" in cmd:
            try:
                lex = shlex.shlex(cmd, posix=True, punctuation_chars=";&|")
                lex.whitespace_split = True
                toks = list(lex)
            except ValueError:
                toks = cmd.split()
            targets = []
            in_slice = False
            for tok in toks:
                if tok == "--slice":
                    in_slice = True
                    continue
                if tok.startswith("--slice="):
                    cleaned = _strip_slice_spec(tok.split("=", 1)[1])
                    if cleaned and _has_file_ext(cleaned) and cleaned not in targets:
                        targets.append(cleaned)
                    in_slice = False
                    continue
                if in_slice:
                    if tok.startswith("-") or tok in (";", "&&", "||", "|", "&"):
                        in_slice = False
                    else:
                        cleaned = _strip_slice_spec(tok)
                        if (
                            cleaned
                            and _has_file_ext(cleaned)
                            and cleaned not in targets
                        ):
                            targets.append(cleaned)
            return targets, False
    return [], False


def _resolve_ws_rel(
    raw_target: str, repo_prefix: str, real_prefix: str
) -> tuple[str, bool]:
    norm = os.path.normpath(raw_target).replace("\\", "/")
    if norm.startswith(repo_prefix):
        return norm[len(repo_prefix) :].lstrip("/"), True
    if norm.startswith(real_prefix):
        return norm[len(real_prefix) :].lstrip("/"), True
    if not os.path.isabs(raw_target):
        rel = norm.lstrip("./")
        return rel, bool(rel and not rel.startswith(".."))
    return norm, False


def _is_hot_map_match(
    rel: str, hot_paths: frozenset[str], hot_basenames: frozenset[str]
) -> bool:
    base_low = rel.rsplit("/", 1)[-1].lower()
    return (
        rel in hot_paths
        or any("/" in hp and rel.endswith("/" + hp) for hp in hot_paths)
        or base_low in hot_basenames
    )


def attribute_passive_context_hits(
    *,
    repo_root: Path | None,
    tool_events: list[dict[str, Any]] | None = None,
    transcript_path: Path | str | None = None,
    bot_name: str | None = None,
    session_id: str | None = None,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Attribute conservative `hot_map_direct_hit`, `rule_map_direct_hit`, and `structured_next_served` savings at Stop."""
    if repo_root is None:
        return []
    try:
        t0 = time.perf_counter()
        root = Path(repo_root).expanduser()
        if not root.is_dir():
            return []
        repo_prefix = os.path.normpath(str(root)).replace("\\", "/").rstrip("/") + "/"
        real_prefix = os.path.realpath(str(root)).replace("\\", "/").rstrip("/") + "/"
        events = (
            [
                p
                for ev in tool_events
                if isinstance(ev, dict)
                for p in _extract_event_pairs(ev)
            ]
            if tool_events is not None
            else _read_turn_events_from_transcript(transcript_path)
        )
        if not events:
            return []
        hot_paths, hot_basenames, prompt_tax_tokens = _load_hot_map_with_tax(root)
        rule_names = _load_rule_names(root)
        saw_search, matched_rule_targets = False, False
        matched_hot: list[str] = []
        matched_hot_scout: list[str] = []
        read_rules: list[str] = []
        compact_cards_read: list[str] = []
        compact_card_bytes = 0
        read_full_agents_plan = False
        searched_agents = False
        has_state_db = (root / ".agents" / "state.db").is_file()
        for tool_name, args in events:
            scout_targets, is_broad_scout = _extract_scout_targets(tool_name, args)
            if is_broad_scout:
                saw_search = True
                continue
            if scout_targets:
                if not saw_search:
                    for raw_s in scout_targets:
                        rel_s, in_ws_s = _resolve_ws_rel(
                            raw_s, repo_prefix, real_prefix
                        )
                        if (
                            not in_ws_s
                            or not rel_s
                            or rel_s == "AGENTS.md"
                            or ".agents/rules/" in rel_s.lower()
                        ):
                            continue
                        if (
                            _is_hot_map_match(rel_s, hot_paths, hot_basenames)
                            and rel_s not in matched_hot
                            and rel_s not in matched_hot_scout
                        ):
                            matched_hot_scout.append(rel_s)
                continue
            if tool_name in _SEARCH_TOOLS:
                saw_search = True
                if ".agents" in json.dumps(args).lower():
                    searched_agents = True
                continue
            if tool_name in _SHELL_TOOLS:
                cmd = str(
                    args.get("CommandLine")
                    or args.get("command")
                    or args.get("cmd")
                    or ""
                )
                if _SHELL_SEARCH_RE.match(cmd):
                    saw_search = True
                    if ".agents" in cmd.lower():
                        searched_agents = True
                continue
            if tool_name not in _DIRECT_FILE_TOOLS:
                continue
            raw_target = next(
                (
                    str(args[k]).strip()
                    for k in _PATH_KEYS
                    if isinstance(args.get(k), str) and args[k].strip()
                ),
                "",
            )
            if not raw_target:
                continue
            rel, in_ws = _resolve_ws_rel(raw_target, repo_prefix, real_prefix)
            if tool_name in _READ_TOOLS:
                low, sm = rel.lower(), _SKILL_MD_RE.search(rel)
                if in_ws and (".agents/" in low or low.startswith(".agents/")) and low.endswith("_plan.md"):
                    has_slice_bounds = any(
                        args.get(k) is not None
                        for k in ("StartLine", "EndLine", "start_line", "end_line", "offset", "limit")
                    )
                    if not has_slice_bounds or (
                        args.get("StartLine") == 1 and args.get("EndLine") is None
                    ):
                        read_full_agents_plan = True
                if in_ws and low in (".agents/active_pipelines.md", ".agents/roadmap.md"):
                    card_p = root / rel
                    if (has_state_db or _is_compact_state_card(card_p)) and rel not in compact_cards_read:
                        compact_cards_read.append(rel)
                        with contextlib.suppress(OSError):
                            compact_card_bytes += card_p.stat().st_size if card_p.is_file() else 0
                rule_lbl = (
                    rel.rsplit("/", 1)[-1]
                    if ".agents/rules/" in low
                    and low.endswith(".md")
                    and low.rsplit("/", 1)[-1] in rule_names
                    else (f"skills/{sm.group(1)}/SKILL.md" if sm else None)
                )
                if rule_lbl is not None:
                    if rule_lbl not in read_rules:
                        read_rules.append(rule_lbl)
                    continue
            if (
                not in_ws
                or not rel
                or rel == "AGENTS.md"
                or ".agents/rules/" in rel.lower()
                or saw_search
            ):
                continue
            if read_rules:
                matched_rule_targets = True
            if _is_hot_map_match(rel, hot_paths, hot_basenames) and rel not in matched_hot:
                matched_hot.append(rel)
        specs: list[tuple[str, list[str], int, int]] = []
        new_scout_hot = [p for p in matched_hot_scout if p not in matched_hot]
        all_matched_hot = [*matched_hot, *new_scout_hot]
        if all_matched_hot:
            raw_est = min(4800, 1200 * len(matched_hot) + 900 * len(new_scout_hot))
            specs.append(
                (
                    "hot_map_direct_hit",
                    all_matched_hot,
                    raw_est,
                    prompt_tax_tokens,
                )
            )
        if matched_rule_targets and read_rules:
            specs.append(
                (
                    "rule_map_direct_hit",
                    read_rules,
                    min(3600, 1200 * len(read_rules)),
                    250,
                )
            )
        if compact_cards_read and not read_full_agents_plan and not searched_agents:
            corpus_bytes = _estimate_agents_corpus_bytes(root)
            comp_est = max(60, compact_card_bytes // 4)
            raw_est = min(5000, max(comp_est, corpus_bytes // 4))
            if raw_est > comp_est:
                specs.append(
                    (
                        "structured_next_served",
                        compact_cards_read,
                        raw_est,
                        comp_est,
                    )
                )
        if not specs:
            return []
        from whole_body_compute.finops.shield.events import record_shield_event

        lat_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        recorded: list[dict[str, Any]] = []
        for ev_type, items, raw_est, comp_est in specs:
            saved = max(0, raw_est - comp_est)
            if saved <= 0:
                continue
            target_str = ", ".join(items[:4])[:120]
            try:
                ok = record_shield_event(
                    event_type=ev_type,
                    target=target_str,
                    raw_tokens_est=raw_est,
                    compressed_tokens_est=comp_est,
                    tokens_saved=saved,
                    latency_ms=lat_ms,
                    bot_name=bot_name,
                    session_id=session_id,
                    action_mode="context_assisted",
                    db_path=db_path,
                )
            except Exception:  # noqa: BLE001
                ok = False
            if ok is not False:
                recorded.append(
                    {
                        "event_type": ev_type,
                        "target": target_str,
                        "raw_tokens_est": raw_est,
                        "compressed_tokens_est": comp_est,
                        "tokens_saved": saved,
                        "action_mode": "context_assisted",
                        "matched": items,
                    }
                )
        return recorded
    except Exception:  # noqa: BLE001
        return []
