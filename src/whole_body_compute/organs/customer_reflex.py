"""
Whole Body Compute - Zero-Token Customer / Entity Lookup Reflex (`PreInvocation`).

Discovers canonical per-customer `CARD.md` files from:
  1. `<workspace>/.agents/customers/<slug>/CARD.md` (workspace-local, higher priority)
  2. `~/.whole_body_compute/customers/<slug>/CARD.md` (global cross-workspace fallback)
  (or `WBC_CUSTOMERS_DIR` when explicitly set)

Supports two trigger modes in `<3ms` pure Python (`0` token overhead on non-matching turns):
  - **Explicit trigger:** `customer <name>`, `client <name>`, `@customer:<name>` (always fires,
    even if previously injected in the same conversation).
  - **Smart auto-match:** word-boundary match against a known customer's full name, slug, or
    curated `aliases` in `CARD.md` (fires once per `(conversation_id, slug)` via atomic marker).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from whole_body_compute._lazy_regex import lazy_compile
from whole_body_compute.core.env import wbc_bool_env, wbc_data_dir, wbc_path_env

_EXPLICIT_TRIGGER_RE = lazy_compile(
    r"(?:@customer:|(?<!\w)(?:customer|client)\s*[:#]?\s+)"
    r"([A-Za-z][A-Za-z0-9_'-]{1,32}(?:\s+[A-Za-z][A-Za-z0-9_'-]{1,24})?)",
    re.IGNORECASE,
)

# Max prompt length scanned for customer mentions (allows pasted Slack/email threads)
_MAX_PROMPT_SCAN_CHARS = 8000
# Max cards injected in a single PreInvocation turn
_MAX_CARDS_PER_TURN = 2
# Max body characters included per card to keep Turn-0 context tight (~200-400 tokens)
_MAX_CARD_CHARS = 1800


@dataclass
class CustomerCard:
    slug: str
    name: str
    card_path: Path
    aliases: list[str] = field(default_factory=list)
    tier: str = ""
    contact: str = ""
    monitor: str = ""
    updated: str = ""
    handles: dict[str, str] = field(default_factory=dict)
    body: str = ""
    note_paths: list[Path] = field(default_factory=list)
    onboarding_stage: str = ""
    onboarding_completed: list[str] = field(default_factory=list)
    onboarding_last_touch: str = ""
    onboarding_channel: str = ""
    onboarding_cooldown_days: int = 3


def _get_wbc_data_dir() -> Path:
    return wbc_data_dir(legacy_fallback=True)


def _get_wbc_run_dir() -> Path:
    run_dir = _get_wbc_data_dir() / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _strip_quotes(val: str) -> str:
    s = val.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        return s[1:-1].strip()
    return s


def _parse_inline_list(val: str) -> list[str]:
    inner = val.strip()
    if inner.startswith("[") and inner.endswith("]"):
        inner = inner[1:-1]
    out: list[str] = []
    for part in inner.split(","):
        item = _strip_quotes(part)
        if item:
            out.append(item)
    return out


def _parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Lightweight stdlib YAML-subset frontmatter parser (strings, lists, 1-level dicts)."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text.strip()

    end_idx = -1
    for i in range(1, min(len(lines), 120)):
        if lines[i].strip() == "---":
            end_idx = i
            break
    if end_idx == -1:
        return {}, text.strip()

    fm_lines = lines[1:end_idx]
    body = "\n".join(lines[end_idx + 1 :]).strip()

    meta: dict[str, Any] = {}
    current_key: str | None = None
    current_kind: str | None = None  # "list" | "dict"

    for raw_line in fm_lines:
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue

        indent = len(raw_line) - len(raw_line.lstrip(" "))
        stripped = raw_line.strip()

        if indent > 0 and current_key:
            if stripped.startswith("- "):
                if current_kind != "list":
                    meta[current_key] = []
                    current_kind = "list"
                item = _strip_quotes(stripped[2:])
                if item:
                    meta[current_key].append(item)
            elif ":" in stripped:
                if current_kind != "dict":
                    meta[current_key] = {}
                    current_kind = "dict"
                sub_k, sub_v = stripped.split(":", 1)
                sub_k = sub_k.strip()
                sub_v = _strip_quotes(sub_v)
                if sub_k and sub_v:
                    meta[current_key][sub_k] = sub_v
            continue

        current_key = None
        current_kind = None
        if ":" not in stripped:
            continue

        key, raw_val = stripped.split(":", 1)
        key = key.strip().lower()
        val = raw_val.strip()
        if not key:
            continue

        if not val:
            current_key = key
            current_kind = None
        elif val.startswith("[") and val.endswith("]"):
            meta[key] = _parse_inline_list(val)
        else:
            meta[key] = _strip_quotes(val)

    return meta, body


def _load_card_file(card_path: Path, slug_fallback: str) -> CustomerCard | None:
    try:
        raw = card_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None

    meta, body = _parse_frontmatter(raw)
    slug = str(meta.get("slug") or slug_fallback).strip().lower()
    if not slug:
        return None
    name = str(meta.get("name") or slug.replace("-", " ").title()).strip()

    raw_aliases = meta.get("aliases")
    aliases: list[str] = []
    if isinstance(raw_aliases, list):
        aliases = [str(a).strip() for a in raw_aliases if str(a).strip()]
    elif isinstance(raw_aliases, str) and raw_aliases.strip():
        aliases = _parse_inline_list(raw_aliases)

    raw_handles = meta.get("handles")
    handles: dict[str, str] = {}
    if isinstance(raw_handles, dict):
        handles = {str(k).strip(): str(v).strip() for k, v in raw_handles.items() if str(v).strip()}

    # Auto-discover sibling markdown notes in the customer's folder (newest first)
    note_paths: list[Path] = []
    if card_path.name.upper() == "CARD.MD":
        try:
            siblings = [
                p
                for p in card_path.parent.iterdir()
                if p.is_file() and p.suffix.lower() == ".md" and p.name.upper() != "CARD.MD"
            ]
            siblings.sort(key=lambda p: p.name, reverse=True)
            note_paths = siblings[:5]
        except OSError:
            note_paths = []

    raw_completed = meta.get("onboarding_completed")
    onboarding_completed: list[str] = []
    if isinstance(raw_completed, list):
        onboarding_completed = [str(s).strip() for s in raw_completed if str(s).strip()]
    elif isinstance(raw_completed, str) and raw_completed.strip():
        onboarding_completed = _parse_inline_list(raw_completed)

    raw_cooldown = str(meta.get("onboarding_cooldown_days") or "").strip()
    try:
        onboarding_cooldown_days = int(raw_cooldown) if raw_cooldown else 3
    except ValueError:
        onboarding_cooldown_days = 3

    return CustomerCard(
        slug=slug,
        name=name,
        card_path=card_path,
        aliases=aliases,
        tier=str(meta.get("tier") or "").strip(),
        contact=str(meta.get("contact") or "").strip(),
        monitor=str(meta.get("monitor") or "").strip(),
        updated=str(meta.get("updated") or "").strip(),
        handles=handles,
        body=body,
        note_paths=note_paths,
        onboarding_stage=str(meta.get("onboarding_stage") or "").strip(),
        onboarding_completed=onboarding_completed,
        onboarding_last_touch=str(meta.get("onboarding_last_touch") or "").strip(),
        onboarding_channel=str(meta.get("onboarding_channel") or "").strip(),
        onboarding_cooldown_days=onboarding_cooldown_days,
    )


def discover_customer_cards(repo_cwd: Path | None = None) -> list[CustomerCard]:
    """
    Load all `CARD.md` files from workspace `.agents/customers/` and global
    `~/.whole_body_compute/customers/` (workspace overrides global on duplicate slug).
    """
    roots: list[Path] = []
    env_dir = wbc_path_env("WBC_CUSTOMERS_DIR")
    if env_dir is not None:
        roots.append(env_dir)
    else:
        if repo_cwd is not None:
            roots.append(repo_cwd / ".agents" / "customers")
        # In unit tests without WBC_CUSTOMERS_DIR, avoid leaking the host user's
        # real global ~/.whole_body_compute/customers/ into unrelated tests.
        if not os.environ.get("PYTEST_CURRENT_TEST"):
            roots.append(_get_wbc_data_dir() / "customers")

    cards_by_slug: dict[str, CustomerCard] = {}
    for root in roots:
        if not root.is_dir():
            continue
        try:
            entries = sorted(root.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            continue
        for entry in entries:
            card_path: Path | None = None
            slug_fallback = ""
            if entry.is_dir():
                cand = entry / "CARD.md"
                if cand.is_file():
                    card_path = cand
                    slug_fallback = entry.name
            elif entry.is_file() and entry.suffix.lower() == ".md" and entry.name.upper() != "README.MD":
                card_path = entry
                slug_fallback = entry.stem
            if card_path is None:
                continue
            card = _load_card_file(card_path, slug_fallback)
            if card and card.slug not in cards_by_slug:
                cards_by_slug[card.slug] = card

    return list(cards_by_slug.values())


def _card_match_terms(card: CustomerCard) -> list[str]:
    """Return deduplicated lowercase match terms ordered longest-first."""
    terms: list[str] = []
    seen: set[str] = set()
    for raw in [card.name, card.slug, *card.aliases]:
        t = raw.strip().lower()
        if len(t) < 2 or t in seen:
            continue
        seen.add(t)
        terms.append(t)
    terms.sort(key=len, reverse=True)
    return terms


def _match_explicit_query(query: str, cards: list[CustomerCard]) -> CustomerCard | None:
    """Match an explicit `customer <query>` token against known cards."""
    q = query.strip().lower().rstrip("'s").strip()
    if not q or len(q) < 2:
        return None

    # 1. Exact match on slug, full name, or alias
    for card in cards:
        if q in _card_match_terms(card):
            return card

    # 2. First-word match (e.g. `customer alex foo` -> `alex` matches alias/first name)
    first_word = q.split()[0]
    if len(first_word) >= 2:
        for card in cards:
            terms = _card_match_terms(card)
            if first_word in terms:
                return card
            name_parts = card.name.lower().split()
            if name_parts and first_word == name_parts[0]:
                return card

    # 3. Prefix match on slug or name (min 3 chars to avoid stray hits)
    if len(first_word) >= 3:
        for card in cards:
            if card.slug.startswith(first_word) or card.name.lower().startswith(first_word):
                return card

    return None


def _term_in_text(term: str, text_lower: str) -> bool:
    """Case-insensitive word-boundary match (also matches possessives like `alex's`)."""
    escaped = re.escape(term)
    pattern = rf"(?<![a-z0-9_]){escaped}(?:'s|'s)?(?![a-z0-9_])"
    return bool(re.search(pattern, text_lower))


def match_customers_in_prompt(
    user_text: str,
    cards: list[CustomerCard],
) -> list[tuple[CustomerCard, str]]:
    """
    Match customer cards referenced in `user_text`.
    Returns list of `(card, trigger_mode)` where `trigger_mode` is `'explicit'` or `'auto'`.
    """
    if not user_text or not cards:
        return []

    scan_text = user_text[:_MAX_PROMPT_SCAN_CHARS]
    scan_lower = scan_text.lower()

    matched: dict[str, tuple[CustomerCard, str]] = {}

    # 1. Explicit triggers: `customer <name>`, `client <name>`, `@customer:<name>`
    for m in _EXPLICIT_TRIGGER_RE.finditer(scan_text):
        raw_q = m.group(1)
        card = _match_explicit_query(raw_q, cards)
        if card is not None:
            matched[card.slug] = (card, "explicit")
            if len(matched) >= _MAX_CARDS_PER_TURN:
                return list(matched.values())

    # 2. Smart auto-match on full name, slug, or curated aliases (>=3 chars)
    for card in cards:
        if card.slug in matched:
            continue
        for term in _card_match_terms(card):
            if len(term) < 3:
                continue
            if _term_in_text(term, scan_lower):
                matched[card.slug] = (card, "auto")
                break
        if len(matched) >= _MAX_CARDS_PER_TURN:
            break

    return list(matched.values())


def _claim_customer_conv_slot(conv_id: str, slug: str) -> bool:
    """Atomically claim once-per-conversation auto-injection slot for `(conv_id, slug)`."""
    safe_conv = hashlib.sha256((conv_id or "local").encode("utf-8")).hexdigest()[:16]
    safe_slug = re.sub(r"[^a-z0-9_-]+", "_", slug.lower())[:40]
    marker = _get_wbc_run_dir() / f"wbc_cust_reflex_{safe_conv}_{safe_slug}"
    try:
        fd = os.open(str(marker), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.close(fd)
        return True
    except FileExistsError:
        return False
    except OSError:
        return True


def _extract_conv_id(payload: dict[str, Any] | None) -> str:
    p = payload if isinstance(payload, dict) else {}
    return str(
        p.get("conversationId")
        or p.get("conversation_id")
        or p.get("session_id")
        or p.get("sessionId")
        or p.get("composerId")
        or p.get("cascadeId")
        or p.get("cascade_id")
        or "local"
    )


_CUSTOMER_CARD_PATH_RE = lazy_compile(
    r"(?:^|[\\/])(?:\.agents|\.whole_body_compute|\.voicefi)[\\/]customers[\\/]"
    r"([A-Za-z0-9][A-Za-z0-9_-]{1,63})[\\/]CARD\.md$",
    re.IGNORECASE,
)


def mark_customer_card_read(conv_id: str, file_path: str) -> str | None:
    """
    Record that a customer's `CARD.md` was already read directly in `conv_id`
    (e.g. via `read_file` / `view_file` / `Read`) so `PreInvocation` auto-match
    won't redundantly inject the same Customer Brief later in the thread.
    """
    if not file_path:
        return None
    m = _CUSTOMER_CARD_PATH_RE.search(str(file_path).strip())
    if not m:
        return None
    slug = m.group(1).strip().lower()
    use_dedup = (
        not os.environ.get("PYTEST_CURRENT_TEST")
        or wbc_bool_env("WBC_TEST_CUSTOMER_DEDUP")
    )
    if use_dedup:
        _claim_customer_conv_slot(conv_id, slug)
    return slug


def _transcript_already_has_customer_card(transcript_path_str: str, slug: str) -> bool:
    """Fast bounded check whether `CARD.md` or the brief for `slug` is already in transcript."""
    if not transcript_path_str or not slug:
        return False
    tp = Path(transcript_path_str)
    if not tp.is_file():
        return False
    try:
        # Read up to 512 KB (compact transcript.jsonl is small; caps worst-case latency <2ms)
        with tp.open("rb") as fh:
            raw = fh.read(524_288).decode("utf-8", errors="ignore").lower()
    except OSError:
        return False
    slug_l = slug.lower()
    return (
        f"customers/{slug_l}/card.md" in raw
        or f"customers\\{slug_l}\\card.md" in raw
        or f"[`{slug_l}`]):" in raw
    )


def _claim_customer_turn_slot(payload: dict[str, Any] | None, user_text: str, slugs: list[str]) -> bool:
    """Prevent double-firing when global + workspace hooks both invoke body-immune-hook."""
    p = payload if isinstance(payload, dict) else {}
    conv_id = _extract_conv_id(p)
    step_id = str(p.get("initialNumSteps", p.get("stepIdx", "")))
    sig_src = f"{conv_id}|{step_id}|{','.join(sorted(slugs))}|{user_text[:200]}"
    sig = hashlib.sha256(sig_src.encode("utf-8")).hexdigest()[:16]
    marker = _get_wbc_run_dir() / f"wbc_cust_turn_{sig}"
    try:
        fd = os.open(str(marker), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.close(fd)
        return True
    except FileExistsError:
        return False
    except OSError:
        return True


def _display_path(path: Path, repo_cwd: Path | None) -> str:
    if repo_cwd is not None:
        try:
            return str(path.resolve().relative_to(repo_cwd.resolve()))
        except ValueError:
            pass
    return str(path)


def _load_onboarding_cache_entry(slug: str) -> dict[str, Any] | None:
    """Fail-open `<1ms` read of cached onboarding telemetry for `slug`."""
    if not slug:
        return None
    env_cache = wbc_path_env("WBC_ONBOARDING_CACHE")
    if env_cache is not None:
        cache_path = env_cache
    elif os.environ.get("PYTEST_CURRENT_TEST"):
        return None
    else:
        cache_path = _get_wbc_run_dir() / "onboarding_cache.json"

    if not cache_path.is_file():
        return None
    try:
        if cache_path.stat().st_size > 262_144:
            return None
        payload = json.loads(cache_path.read_text(encoding="utf-8", errors="ignore"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    users = payload.get("users")
    if not isinstance(users, dict):
        return None
    entry = users.get(slug.lower())
    return entry if isinstance(entry, dict) else None


def _format_onboarding_line(card: CustomerCard) -> str:
    """Build a compact 1-line Onboarding Status badge from CARD.md + local cache."""
    cached = _load_onboarding_cache_entry(card.slug)
    bits: list[str] = []

    if cached:
        st_label = str(cached.get("stage_label") or "").strip()
        st_num = cached.get("stage")
        status = str(cached.get("status") or "").strip()
        if st_num is not None and st_label:
            bits.append(f"Stage {st_num} ({st_label})")
        elif card.onboarding_stage:
            bits.append(card.onboarding_stage)
        if status:
            bits.append(f"**{status}**")
        last_touch = str(cached.get("last_touch_at") or card.onboarding_last_touch or "").strip()
        if last_touch:
            bits.append(f"Last touch: {last_touch}")
        live_summary = str(cached.get("live_summary") or "").strip()
        if live_summary:
            bits.append(f"Live: {live_summary}")
    elif card.onboarding_stage or card.onboarding_last_touch:
        if card.onboarding_stage:
            bits.append(card.onboarding_stage)
        if card.onboarding_last_touch:
            bits.append(f"Last touch: {card.onboarding_last_touch}")
        if card.onboarding_channel:
            bits.append(f"Channel: {card.onboarding_channel}")

    if not bits:
        return ""
    return "- Onboarding: " + " | ".join(bits)


def format_customer_brief(card: CustomerCard, repo_cwd: Path | None = None) -> str:
    """Format a compact, high-signal Turn-0 Customer Brief (<= ~1,400 chars)."""
    lines: list[str] = [
        f"📇 WBC Customer Brief (1 Source of Truth - {card.name} [`{card.slug}`]):"
    ]

    meta_bits: list[str] = []
    if card.tier:
        meta_bits.append(f"Tier: {card.tier}")
    if card.monitor:
        meta_bits.append(f"Monitor: {card.monitor}")
    if card.updated:
        meta_bits.append(f"Updated: {card.updated}")
    if meta_bits:
        lines.append("- " + " | ".join(meta_bits))

    if card.contact:
        lines.append(f"- Contact: {card.contact}")

    onboard_line = _format_onboarding_line(card)
    if onboard_line:
        lines.append(onboard_line)

    for hk, hv in card.handles.items():
        lines.append(f"- {hk}: {hv}")

    lines.append(f"- Source Card: `{_display_path(card.card_path, repo_cwd)}`")
    if card.note_paths:
        note_list = ", ".join(f"`{_display_path(p, repo_cwd)}`" for p in card.note_paths)
        lines.append(f"- Deep Notes: {note_list}")

    if card.body:
        header_len = sum(len(ln) + 1 for ln in lines)
        budget = max(200, _MAX_CARD_CHARS - header_len - 20)
        body_clean = card.body.strip()
        if len(body_clean) > budget:
            body_clean = body_clean[: budget - 3].rstrip() + "..."
        lines.append("")
        lines.append(body_clean)

    return "\n".join(lines)


def evaluate_preinvocation_customer_reflex(
    payload: dict[str, Any] | None,
    transcript_path_str: str = "",
) -> dict[str, Any]:
    """
    Evaluate `PreInvocation` / `UserPromptSubmit` user prompt for customer lookup matches.

    Returns dict:
      {
        "matched": bool,
        "slugs": list[str],
        "trigger_modes": list[str],
        "system_message": str,
        "latency_ms": float,
        "tokens_saved": int,
      }
    """
    t0 = time.perf_counter()
    empty_res: dict[str, Any] = {
        "matched": False,
        "slugs": [],
        "trigger_modes": [],
        "system_message": "",
        "latency_ms": 0.0,
        "tokens_saved": 0,
    }

    if not wbc_bool_env("WBC_CUSTOMER_REFLEX", default=True):
        return empty_res

    from whole_body_compute.organs.command_reflex import (
        _resolve_repo_cwd,
        extract_clean_user_prompt,
    )

    user_text, is_fresh = extract_clean_user_prompt(payload, transcript_path_str=transcript_path_str)
    if not is_fresh or not user_text:
        return empty_res

    p = payload if isinstance(payload, dict) else {}
    # In unit tests, only resolve repo_cwd when payload explicitly provides cwd/workspace_root
    # (or WBC_CUSTOMERS_DIR is set) so unrelated pytest runs don't load the repo's real cards.
    if os.environ.get("PYTEST_CURRENT_TEST") and wbc_path_env("WBC_CUSTOMERS_DIR") is None:
        raw_cwd = p.get("cwd") or p.get("workspace_root") or p.get("workspaceRoot")
        if not raw_cwd:
            return empty_res
        repo_cwd = Path(os.path.expanduser(str(raw_cwd)))
    else:
        repo_cwd = _resolve_repo_cwd(payload)

    cards = discover_customer_cards(repo_cwd=repo_cwd)
    if not cards:
        return empty_res

    hits = match_customers_in_prompt(user_text, cards)
    if not hits:
        return empty_res

    conv_id = _extract_conv_id(p)
    use_dedup = (
        not os.environ.get("PYTEST_CURRENT_TEST")
        or wbc_bool_env("WBC_TEST_CUSTOMER_DEDUP")
    )

    tp_effective = (
        transcript_path_str
        or str(p.get("transcriptPath") or p.get("transcript_path") or "").strip()
    )

    selected: list[tuple[CustomerCard, str]] = []
    for card, mode in hits:
        if mode == "auto" and use_dedup:
            if _transcript_already_has_customer_card(tp_effective, card.slug):
                _claim_customer_conv_slot(conv_id, card.slug)
                continue
            if not _claim_customer_conv_slot(conv_id, card.slug):
                continue
        selected.append((card, mode))

    if not selected:
        return empty_res

    slugs = [c.slug for c, _ in selected]
    if use_dedup and not _claim_customer_turn_slot(payload, user_text, slugs):
        return empty_res

    briefs = [format_customer_brief(c, repo_cwd=repo_cwd) for c, _ in selected]
    system_msg = "\n\n---\n\n".join(briefs)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "matched": True,
        "slugs": slugs,
        "trigger_modes": [m for _, m in selected],
        "system_message": system_msg,
        "latency_ms": latency_ms,
        "tokens_saved": 1200 * len(selected),
    }
