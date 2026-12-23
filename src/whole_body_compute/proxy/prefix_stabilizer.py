"""
Universal prompt-cache prefix stabilization, provider prefix ordering, and
post-breakpoint sliding-window tool aging for `body proxy`.

Keeps `tools` and `system` prefixes byte-identical across turns by relocating
volatile timestamps, UUIDs, and per-turn state capsules out of system prompts
into the tail user message, and compacts raw tool outputs >6 turns old only
after the last pinned `cache_control` breakpoint.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from typing import Any

_CAPSULE_TAG_RE = re.compile(
    r"<(wbc_turn_state|wbc_state_capsule|turn_state|session_state|ephemeral_context|current_time)>"
    r"(.*?)"
    r"</\1>",
    re.DOTALL | re.IGNORECASE,
)

_VOLATILE_KV_LINE_RE = re.compile(
    r"^\s*(?:"
    r"(?:current[_\s-]*time|timestamp|utc[_\s-]*time|date|now)"
    r"|(?:request[_\s-]*id|trace[_\s-]*id|session[_\s-]*id|correlation[_\s-]*id|turn[_\s-]*id|step[_\s-]*id)"
    r")\s*:\s*.+$",
    re.IGNORECASE,
)

_BRACKET_STATE_LINE_RE = re.compile(
    r"^\s*\[(?:Turn\s+State|Current\s+Time|Session|Request\s+ID|Trace\s+ID|Timestamp)\s*:[^\]]+\]\s*$",
    re.IGNORECASE,
)

_ISO_TS_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2}|\s*UTC)?\b"
)

_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)

_AGED_PREFIX = "[WBC Aged Tool Output"
_DEFAULT_MAX_TOOL_AGE_TURNS = 6
_MIN_TOOL_COMPACT_CHARS = 240
_TOOL_PREVIEW_CHARS = 120


@dataclass(frozen=True)
class PrefixStabilizationStats:
    """Summary of prefix stabilization and tool-aging mutations."""

    relocated_items: int = 0
    reordered_tools: bool = False
    reordered_system_messages: bool = False
    aged_tool_outputs: int = 0
    compacted_chars: int = 0


def _strip_volatile_from_text(text: str) -> tuple[str, list[str]]:
    """
    Extract volatile capsules, key-value lines, timestamps, and UUIDs from a
    system prompt string, returning `(stabilized_text, extracted_items)`.
    """
    if not text or not text.strip():
        return text, []

    extracted: list[str] = []
    working = text

    def _cap_sub(match: re.Match[str]) -> str:
        extracted.append(match.group(0).strip())
        return ""

    working = _CAPSULE_TAG_RE.sub(_cap_sub, working)

    kept_lines: list[str] = []
    for line in working.splitlines():
        if _VOLATILE_KV_LINE_RE.match(line) or _BRACKET_STATE_LINE_RE.match(line):
            stripped = line.strip()
            if stripped:
                extracted.append(stripped)
            continue

        new_line = line
        if _ISO_TS_RE.search(new_line):
            ts_matches = _ISO_TS_RE.findall(new_line)
            extracted.extend(f"timestamp={m}" for m in ts_matches)
            new_line = _ISO_TS_RE.sub("<TIMESTAMP>", new_line)

        if _UUID_RE.search(new_line):
            uuid_matches = _UUID_RE.findall(new_line)
            extracted.extend(f"uuid={m}" for m in uuid_matches)
            new_line = _UUID_RE.sub("<UUID>", new_line)

        kept_lines.append(new_line)

    # Collapse excess blank lines left behind by removed capsules/lines
    stabilized = "\n".join(kept_lines)
    stabilized = re.sub(r"\n{3,}", "\n\n", stabilized).strip()
    return stabilized, extracted


def _append_relocated_to_tail_user(
    messages: list[dict[str, Any]],
    extracted: list[str],
) -> bool:
    """Append relocated dynamic context as a trailing `user` message without mutating history."""
    if not extracted or not messages:
        return False

    target_msg: dict[str, Any] | None = None
    for msg in reversed(messages):
        if isinstance(msg, dict) and msg.get("role") == "user":
            target_msg = msg
            break

    if target_msg is None:
        return False

    capsule = "<wbc_dynamic_context>\n" + "\n".join(extracted) + "\n</wbc_dynamic_context>"
    content = target_msg.get("content")
    if isinstance(content, str):
        messages.append({"role": "user", "content": capsule})
        return True
    if isinstance(content, list):
        messages.append({"role": "user", "content": [{"type": "text", "text": capsule}]})
        return True
    return False


def _tool_sort_key(tool: Any) -> str:
    if not isinstance(tool, dict):
        return ""
    if isinstance(tool.get("name"), str):
        return tool["name"]
    fn = tool.get("function")
    if isinstance(fn, dict) and isinstance(fn.get("name"), str):
        return fn["name"]
    return ""


def _sort_tools_deterministically(working: dict[str, Any]) -> bool:
    """Sort `tools` by tool name for deterministic prefix hashing.

    If only the trailing tool (`tools[-1]`) carries `cache_control` (the standard
    "cache entire tools array" pattern), preserve that breakpoint on the new
    `tools[-1]` after sorting. Interior breakpoints are left untouched.
    """
    tools = working.get("tools")
    if not isinstance(tools, list) or len(tools) < 2:
        return False

    cc_indices = [i for i, t in enumerate(tools) if isinstance(t, dict) and "cache_control" in t]
    trailing_cc: Any = None
    has_trailing_cc = False
    if cc_indices:
        if cc_indices != [len(tools) - 1]:
            # Caller pinned an interior breakpoint; preserve exact order.
            return False
        trailing_cc = copy.deepcopy(tools[-1]["cache_control"])
        has_trailing_cc = True
        stripped_tools = [
            {k: v for k, v in t.items() if k != "cache_control"} if (isinstance(t, dict) and i == len(tools) - 1) else t
            for i, t in enumerate(tools)
        ]
    else:
        stripped_tools = tools

    sorted_tools = sorted(stripped_tools, key=_tool_sort_key)
    if has_trailing_cc:
        last_tool = dict(sorted_tools[-1]) if isinstance(sorted_tools[-1], dict) else sorted_tools[-1]
        if isinstance(last_tool, dict):
            last_tool["cache_control"] = trailing_cc
        sorted_tools[-1] = last_tool

    if sorted_tools == tools:
        return False
    working["tools"] = sorted_tools
    return True


def _enforce_system_messages_first(messages: list[dict[str, Any]]) -> bool:
    """Ensure `system`/`developer` messages precede conversation messages."""
    if len(messages) < 2:
        return False
    sys_msgs = [m for m in messages if isinstance(m, dict) and m.get("role") in ("system", "developer")]
    other_msgs = [m for m in messages if not (isinstance(m, dict) and m.get("role") in ("system", "developer"))]
    if not sys_msgs:
        return False
    reordered = sys_msgs + other_msgs
    if reordered == messages:
        return False
    messages[:] = reordered
    return True


def stabilize_prompt_prefix(
    body: dict[str, Any],
    *,
    enabled: bool = True,
) -> tuple[dict[str, Any], PrefixStabilizationStats]:
    """
    Stabilize prompt prefixes across Anthropic, OpenAI, and Gemini-compatible payloads
    without mutating the caller's dict.

    1. Sorts `tools` deterministically by name (when no tool breakpoint exists).
    2. For Anthropic `system` (str or block list) and OpenAI/Gemini `system`/`developer`
       messages, strips volatile timestamps, UUIDs, and per-turn state capsules and
       relocates them into the tail `user` message.
    3. Enforces `system`/`developer` messages first in `messages[]`.
    """
    if not enabled or not isinstance(body, dict):
        return body, PrefixStabilizationStats()

    working = copy.deepcopy(body)
    reordered_tools = _sort_tools_deterministically(working)
    extracted_all: list[str] = []

    # 1. Anthropic top-level `system`
    system = working.get("system")
    if isinstance(system, str):
        stab_text, extracted = _strip_volatile_from_text(system)
        if extracted:
            extracted_all.extend(extracted)
            if stab_text:
                working["system"] = stab_text
            else:
                working.pop("system", None)
    elif isinstance(system, list):
        new_blocks: list[Any] = []
        for blk in system:
            if isinstance(blk, dict) and blk.get("type") == "text" and isinstance(blk.get("text"), str):
                stab_text, extracted = _strip_volatile_from_text(blk["text"])
                if extracted:
                    extracted_all.extend(extracted)
                    if not stab_text:
                        continue
                    blk_copy = dict(blk)
                    blk_copy["text"] = stab_text
                    new_blocks.append(blk_copy)
                else:
                    new_blocks.append(blk)
            else:
                new_blocks.append(blk)
        if new_blocks:
            working["system"] = new_blocks
        else:
            working.pop("system", None)

    # 2. OpenAI / Gemini-compat `system` / `developer` messages
    messages = working.get("messages")
    reordered_sys = False
    if isinstance(messages, list):
        reordered_sys = _enforce_system_messages_first(messages)
        for msg in messages:
            if not isinstance(msg, dict) or msg.get("role") not in ("system", "developer"):
                continue
            content = msg.get("content")
            if isinstance(content, str):
                stab_text, extracted = _strip_volatile_from_text(content)
                if extracted:
                    extracted_all.extend(extracted)
                    msg["content"] = stab_text
            elif isinstance(content, list):
                new_c: list[Any] = []
                for blk in content:
                    if isinstance(blk, dict) and blk.get("type") == "text" and isinstance(blk.get("text"), str):
                        stab_text, extracted = _strip_volatile_from_text(blk["text"])
                        if extracted:
                            extracted_all.extend(extracted)
                            if not stab_text:
                                continue
                            blk_copy = dict(blk)
                            blk_copy["text"] = stab_text
                            new_c.append(blk_copy)
                        else:
                            new_c.append(blk)
                    else:
                        new_c.append(blk)
                msg["content"] = new_c

        if extracted_all:
            _append_relocated_to_tail_user(messages, extracted_all)

    stats = PrefixStabilizationStats(
        relocated_items=len(extracted_all),
        reordered_tools=reordered_tools,
        reordered_system_messages=reordered_sys,
    )
    return working, stats


def _find_last_message_breakpoint_index(messages: list[dict[str, Any]]) -> int:
    """Return the highest index in `messages` containing a `cache_control` marker, or -1."""
    last_idx = -1
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            continue
        if "cache_control" in msg:
            last_idx = idx
            continue
        content = msg.get("content")
        if isinstance(content, list):
            for blk in content:
                if isinstance(blk, dict) and "cache_control" in blk:
                    last_idx = idx
                    break
    return last_idx


def _compact_tool_text(text: str, turn_age: int) -> tuple[str, int]:
    """Compact a raw tool output string into a byte-stable receipt. Returns `(new_text, chars_saved)`."""
    del turn_age  # Keep replacement invariant across turns so rolling prefix caching stays intact.
    if not text or text.startswith(_AGED_PREFIX) or len(text) <= _MIN_TOOL_COMPACT_CHARS:
        return text, 0
    preview = " ".join(text[:_TOOL_PREVIEW_CHARS].split())
    compacted = f"{_AGED_PREFIX} ({len(text)} chars)]: {preview}..."
    if len(compacted) >= len(text):
        return text, 0
    return compacted, len(text) - len(compacted)


def compact_aged_tool_outputs(
    body: dict[str, Any],
    *,
    max_turn_age: int = _DEFAULT_MAX_TOOL_AGE_TURNS,
    enabled: bool = True,
) -> tuple[dict[str, Any], int, int]:
    """
    Compact raw tool outputs (`tool_result` blocks for Anthropic, `role == "tool"`
    for OpenAI) that are `> max_turn_age` turns old, **strictly after** the last
    pinned `cache_control` breakpoint in `messages` so prefix caching is never
    invalidated.

    Returns `(body_copy, aged_count, compacted_chars)`.
    """
    if not enabled or not isinstance(body, dict) or max_turn_age < 1:
        return body, 0, 0

    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        return body, 0, 0

    working = copy.deepcopy(body)
    w_msgs: list[dict[str, Any]] = working["messages"]
    last_bp_idx = _find_last_message_breakpoint_index(w_msgs)

    # Count assistant turns from the end so each message has a deterministic turn_age
    assistant_turns_after: list[int] = [0] * len(w_msgs)
    running_turns = 0
    for idx in range(len(w_msgs) - 1, -1, -1):
        assistant_turns_after[idx] = running_turns
        msg = w_msgs[idx]
        if isinstance(msg, dict) and msg.get("role") == "assistant":
            running_turns += 1

    aged_count = 0
    compacted_chars = 0

    for idx, msg in enumerate(w_msgs):
        # CRITICAL: Never mutate anything at or before a pinned cache breakpoint
        if idx <= last_bp_idx:
            continue
        if not isinstance(msg, dict):
            continue
        turn_age = assistant_turns_after[idx]
        if turn_age <= max_turn_age:
            continue

        role = msg.get("role")
        # OpenAI tool message
        if role == "tool" and isinstance(msg.get("content"), str):
            new_txt, saved = _compact_tool_text(msg["content"], turn_age)
            if saved > 0:
                msg["content"] = new_txt
                aged_count += 1
                compacted_chars += saved
            continue

        # Anthropic tool_result blocks inside user messages
        content = msg.get("content")
        if role == "user" and isinstance(content, list):
            for blk in content:
                if not isinstance(blk, dict) or blk.get("type") != "tool_result":
                    continue
                if "cache_control" in blk:
                    continue
                blk_content = blk.get("content")
                if isinstance(blk_content, str):
                    new_txt, saved = _compact_tool_text(blk_content, turn_age)
                    if saved > 0:
                        blk["content"] = new_txt
                        aged_count += 1
                        compacted_chars += saved
                elif isinstance(blk_content, list):
                    for sub in blk_content:
                        if (
                            isinstance(sub, dict)
                            and sub.get("type") == "text"
                            and isinstance(sub.get("text"), str)
                        ):
                            new_txt, saved = _compact_tool_text(sub["text"], turn_age)
                            if saved > 0:
                                sub["text"] = new_txt
                                aged_count += 1
                                compacted_chars += saved

    return working, aged_count, compacted_chars
