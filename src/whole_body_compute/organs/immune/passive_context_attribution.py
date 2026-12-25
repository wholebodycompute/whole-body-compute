"""Grounded, conservative passive-context attribution for `AGENTS.md` hot-maps and `.agents/rules/`."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

_TAIL_BYTES = 32 * 1024
_MAX_AGENTS_BYTES = 256 * 1024
_MAX_CACHE = 64
_HOT_MAP_CACHE: dict[tuple[str, int], tuple[frozenset[str], frozenset[str]]] = {}
_RULE_MAP_CACHE: dict[tuple[str, int], frozenset[str]] = {}
_HOT_PATH_RE = re.compile(
    r"(?<![:/A-Za-z0-9_.-])([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+\.[A-Za-z0-9]{1,8})(?=[:#`\"'\s,)\]]|$)"
)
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


def _load_hot_map(repo_root: Path) -> tuple[frozenset[str], frozenset[str]]:
    agents_md = repo_root / "AGENTS.md"
    try:
        if agents_md.is_symlink() or not agents_md.is_file():
            return frozenset(), frozenset()
        key = (str(agents_md), int(agents_md.stat().st_mtime_ns))
        if key in _HOT_MAP_CACHE:
            return _HOT_MAP_CACHE[key]
        text = agents_md.read_text(encoding="utf-8", errors="replace")[
            :_MAX_AGENTS_BYTES
        ]
    except OSError:
        return frozenset(), frozenset()
    rel_paths, basenames = set(), set()
    for m in _HOT_PATH_RE.finditer(text):
        if "://" in text[max(0, m.start() - 6) : m.start()]:
            continue
        cand = m.group(1).lstrip("./").replace("\\", "/")
        rel_paths.add(cand)
        base = cand.rsplit("/", 1)[-1].lower()
        if base not in _GENERIC_BASENAMES:
            basenames.add(base)
    res = (frozenset(rel_paths), frozenset(basenames))
    if len(_HOT_MAP_CACHE) >= _MAX_CACHE:
        _HOT_MAP_CACHE.clear()
    _HOT_MAP_CACHE[key] = res
    return res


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


def attribute_passive_context_hits(
    *,
    repo_root: Path | None,
    tool_events: list[dict[str, Any]] | None = None,
    transcript_path: Path | str | None = None,
    bot_name: str | None = None,
    session_id: str | None = None,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Attribute conservative `hot_map_direct_hit` and `rule_map_direct_hit` savings at Stop."""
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
        hot_paths, hot_basenames = _load_hot_map(root)
        rule_names = _load_rule_names(root)
        saw_search, matched_rule_targets, matched_hot, read_rules = False, False, [], []
        for tool_name, args in events:
            if tool_name in _SEARCH_TOOLS or (
                tool_name in _SHELL_TOOLS
                and _SHELL_SEARCH_RE.match(
                    str(
                        args.get("CommandLine")
                        or args.get("command")
                        or args.get("cmd")
                        or ""
                    )
                )
            ):
                saw_search = True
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
            norm = os.path.normpath(raw_target).replace("\\", "/")
            if norm.startswith(repo_prefix):
                rel, in_ws = norm[len(repo_prefix) :].lstrip("/"), True
            elif norm.startswith(real_prefix):
                rel, in_ws = norm[len(real_prefix) :].lstrip("/"), True
            elif not os.path.isabs(raw_target):
                rel = norm.lstrip("./")
                in_ws = bool(rel and not rel.startswith(".."))
            else:
                rel, in_ws = norm, False
            if tool_name in _READ_TOOLS:
                low, sm = rel.lower(), _SKILL_MD_RE.search(rel)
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
            base_low = rel.rsplit("/", 1)[-1].lower()
            if (
                rel in hot_paths
                or any(rel.endswith("/" + hp) for hp in hot_paths)
                or base_low in hot_basenames
            ) and rel not in matched_hot:
                matched_hot.append(rel)
        specs: list[tuple[str, list[str], int, int]] = []
        if matched_hot:
            specs.append(
                (
                    "hot_map_direct_hit",
                    matched_hot,
                    min(4800, 1200 * len(matched_hot)),
                    300,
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
