"""
Opt-in Cloud Usage & Spend Audit helpers for `body audit` / `body audit-spend`.

Supports three 100% opt-in cloud data sources without compromising local-first privacy:
  1. Offline file import (`--import <path>` or `--import auto`):
     - Claude.ai Data Export (`conversations.json` or `.zip` containing `conversations.json`)
       with per-thread Context Saturation Index (CSI), bloat triggers, and quota-stretch math
     - Anthropic Console billing / usage `.csv` with cache-hit & savable spend attribution
  2. Auto-Downloads sweep (`--auto-downloads`):
     - Opt-in scan of recent (`<= 14d`) Claude `.zip` / `conversations.json` & Console `.csv`
       exports in `~/Downloads` so users don't have to locate or unzip files manually
  3. Anthropic Organization Admin API (`--cloud` / `--anthropic-admin-key`):
     - `/v1/organizations/usage_report/messages`
     - `/v1/organizations/cost_report`
"""
from __future__ import annotations

import csv
import datetime as dt
import io
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from whole_body_compute.finops.finops_audit import (
    calculate_csi,
    resolve_flush_step_interval,
)
from whole_body_compute.proxy.pricing import lookup_proxy_model_pricing
from whole_body_compute.redaction import redact_secrets

DEFAULT_MAX_CLOUD_EXPORT_BYTES = 256 * 1024 * 1024  # 256 MiB safety cap against zip/JSON bombs
MAX_ADMIN_API_RESPONSE_BYTES = 16 * 1024 * 1024  # 16 MiB cap per API response
MAX_ADMIN_API_PAGES = 20  # Bounded pagination guard per Admin API endpoint
MAX_CONTEXT_WINDOW_TOKENS = 200_000
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]+")
_RAW_KEY_LIKE_RE = re.compile(
    r"(?i)\b(?:sk-[a-z0-9_.\-]*|rk-[a-z0-9_.\-]*|pk_(?:live|test)_[a-z0-9_.\-]*|"
    r"sk_(?:live|test)_[a-z0-9_.\-]*|gh[pousr]_[a-z0-9_.\-]*|aiza[a-z0-9_.\-]{12,}|akia[0-9a-z]{12,})"
)
_HIGH_ENTROPY_KEY_RE = re.compile(r"^(?=.*[a-z])(?=.*[A-Z])(?=.*\d)[A-Za-z0-9+/=_.\-]{24,}$")


def _get_max_export_bytes() -> int:
    raw = os.environ.get("WBC_MAX_CLOUD_EXPORT_BYTES", "").strip()
    if raw.isdigit() and int(raw) > 0:
        return int(raw)
    return DEFAULT_MAX_CLOUD_EXPORT_BYTES


def _sanitize_terminal_text(val: Any) -> str:
    """Strip terminal escape/control sequences and scrub accidental API keys from status strings."""
    cleaned = _CONTROL_CHARS_RE.sub(" ", str(val or "")).strip()
    redacted = redact_secrets(cleaned)
    return _RAW_KEY_LIKE_RE.sub("[redacted]", redacted)


def _sanitize_api_key_label(val: Any) -> str:
    """Sanitize API key labels/names from CSV exports without ever leaking raw `sk-...` credentials."""
    raw = _CONTROL_CHARS_RE.sub(" ", str(val or "")).strip()
    if not raw:
        return ""
    if raw.lower().startswith("apikey_") and len(raw) > 16:
        return raw[:13] + "..."
    scrubbed = _sanitize_terminal_text(raw)
    scrubbed = _RAW_KEY_LIKE_RE.sub("[redacted]", scrubbed)
    if _HIGH_ENTROPY_KEY_RE.fullmatch(scrubbed):
        return "[redacted]"
    if len(scrubbed) > 36:
        return scrubbed[:33] + "..."
    return scrubbed


def _parse_iso_datetime(raw: Any) -> dt.datetime | None:
    if not raw:
        return None
    s = str(raw).strip()
    if not s:
        return None
    if re.fullmatch(r"\d{9,11}(?:\.\d+)?", s):
        try:
            return dt.datetime.fromtimestamp(float(s), tz=dt.timezone.utc)
        except Exception:  # noqa: BLE001, S110
            pass
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    elif s.upper().endswith(" UTC"):
        s = s[:-4].strip() + "+00:00"
    try:
        parsed = dt.datetime.fromisoformat(s)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=dt.timezone.utc)
        return parsed
    except Exception:  # noqa: BLE001, S110
        pass
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%m/%d/%Y"):
        try:
            return dt.datetime.strptime(s[:10], fmt).replace(tzinfo=dt.timezone.utc)
        except Exception:  # noqa: BLE001, S112
            continue
    return None


def _classify_billing_csv_header(header_line: str, low_name: str) -> str | None:
    """Return `'csv_usage'`, `'csv_cost'`, or `None` for a candidate `.csv` header."""
    cleaned_hdr = header_line.lstrip("\ufeff").strip()
    if not cleaned_hdr:
        return None
    try:
        raw_cols = next(csv.reader([cleaned_hdr]), [])
    except Exception:  # noqa: BLE001
        raw_cols = cleaned_hdr.split(",")
    cols = {c.strip().strip('"').lower() for c in raw_cols if c and c.strip()}
    if not cols:
        return None

    unambiguous_tok_cols = {
        "input_tokens_no_cache",
        "uncached_input_tokens",
        "input_tokens_cache_read",
        "cache_read_input_tokens",
        "input_tokens_cache_create",
        "input_tokens_cache_create_5m",
        "input_tokens_cache_create_1h",
        "cache_creation_input_tokens",
        "n_context_tokens_total",
    }
    tok_in_cols = unambiguous_tok_cols | {"input_tokens", "prompt_tokens", "cached_input_tokens"}
    explicit_cost_cols = {
        "cost_usd",
        "total_cost_usd",
        "amount_usd",
        "spend_usd",
        "cost_cents",
        "amount_cents",
    }
    generic_cost_cols = explicit_cost_cols | {"cost", "amount", "usd", "line_item_amount"}
    tok_out_cols = {"output_tokens", "completion_tokens", "n_generated_tokens_total"}
    llm_attr_cols = {
        "usage_date_utc",
        "model",
        "model_version",
        "model_id",
        "model_name",
        "snapshot_id",
        "workspace",
        "workspace_id",
        "api_key",
        "api_key_name",
        "api_key_id",
        "token_type",
        "cost_type",
        "service_tier",
        "context_window",
        "organization_id",
        "project_id",
        "line_item",
        "time_bucket",
        "bucket_start",
    }
    date_cols = {
        "date",
        "usage_date",
        "usage_date_utc",
        "timestamp",
        "created_at",
        "bucket_start",
        "start_time",
        "time_bucket",
        "start_date",
        "day",
    }
    has_vendor_name = any(
        k in low_name
        for k in ("anthropic", "claude", "openai", "api_cost", "api_usage", "cost_report", "usage_report")
    )

    has_tok = bool(cols & unambiguous_tok_cols) or (
        bool(cols & tok_in_cols) and bool(cols & (tok_out_cols | generic_cost_cols))
    )
    has_cost_col = bool(cols & generic_cost_cols)
    has_console_cost = has_cost_col and (
        bool(cols & llm_attr_cols)
        or (bool(cols & explicit_cost_cols) and bool(cols & date_cols))
        or (has_vendor_name and bool(cols & date_cols))
    )

    if not (has_tok or has_console_cost):
        return None
    if has_tok and not has_cost_col:
        return "csv_usage"
    if has_console_cost and not has_tok:
        return "csv_cost"
    if "cost" in low_name and "usage" not in low_name:
        return "csv_cost"
    return "csv_usage"


def discover_recent_cloud_exports(
    downloads_dir: Path | None = None,
    max_age_days: int = 14,
) -> list[Path]:
    """
    Opt-in helper (`--auto-downloads` / `--import auto`): locate recent Claude.ai data
    exports (`.zip` containing `conversations.json`, or `conversations.json`) and Anthropic
    Console / OpenAI billing & usage `.csv` files in `~/Downloads`.
    """
    env_dl = os.environ.get("WBC_DOWNLOADS_DIR", "").strip()
    dl_root = Path(downloads_dir or env_dl or (Path.home() / "Downloads")).expanduser()
    if not dl_root.is_dir():
        return []

    now = time.time()
    max_age_sec = max(1, int(max_age_days)) * 86400.0
    max_bytes = _get_max_export_bytes()
    candidates: list[tuple[float, str, Path]] = []

    try:
        entries = list(dl_root.iterdir())
    except OSError:
        return []

    for entry in entries:
        try:
            if not entry.is_file() or entry.name.startswith("."):
                continue
            st = entry.stat()
            if st.st_size <= 0 or st.st_size > max_bytes:
                continue
            if (now - st.st_mtime) > max_age_sec:
                continue

            low_name = entry.name.lower()
            suf = entry.suffix.lower()
            if low_name == "conversations.json":
                candidates.append((st.st_mtime, "claude_chat", entry))
            elif suf == ".zip":
                try:
                    with zipfile.ZipFile(entry, "r") as zf:
                        has_convs = any(
                            (n == "conversations.json" or n.endswith("/conversations.json"))
                            and ".." not in Path(n).parts
                            for n in zf.namelist()[:200]
                        )
                    if has_convs:
                        candidates.append((st.st_mtime, "claude_chat", entry))
                except Exception:  # noqa: BLE001, S112
                    continue
            elif suf == ".csv" and st.st_size <= 32 * 1024 * 1024:
                with open(entry, "r", encoding="utf-8", errors="ignore") as fh:
                    header_line = fh.readline(4096)
                csv_kind = _classify_billing_csv_header(header_line, low_name)
                if csv_kind is not None:
                    candidates.append((st.st_mtime, csv_kind, entry))
        except OSError:
            continue

    candidates.sort(key=lambda item: (item[0], item[2].name), reverse=True)
    # Keep newest Claude chat export plus newest Usage CSV and newest Cost CSV when distinct
    picked: list[Path] = []
    seen_kinds: set[str] = set()
    for _mtime, kind, path in candidates:
        if kind not in seen_kinds:
            seen_kinds.add(kind)
            picked.append(path)
    return picked


def _extract_claude_chat_message_parts(msg: dict[str, Any]) -> tuple[str, int, bool]:
    """Return `(combined_text, extra_attachment_bytes, used_tools_or_attachments)` for a Claude.ai message."""
    chunks: list[str] = []
    used_tools = False
    base_txt = str(msg.get("text") or "")
    if base_txt:
        chunks.append(base_txt)

    content_list = msg.get("content")
    if isinstance(content_list, list):
        for blk in content_list:
            if not isinstance(blk, dict):
                continue
            btype = str(blk.get("type") or "").lower()
            if btype in ("tool_use", "tool_result", "mcp_tool_use", "mcp_tool_result"):
                used_tools = True
            b_txt = str(blk.get("text") or blk.get("content") or "")
            if b_txt and b_txt != base_txt:
                chunks.append(b_txt)
            elif btype in ("tool_use", "tool_result") and blk.get("input"):
                chunks.append(json.dumps(blk.get("input")))

    extra_bytes = 0
    for att_key in ("attachments", "files", "files_v2"):
        atts = msg.get(att_key)
        if isinstance(atts, list) and atts:
            used_tools = True
            for att in atts:
                if isinstance(att, dict):
                    ext_c = str(att.get("extracted_content") or att.get("content") or "")
                    if ext_c:
                        extra_bytes += len(ext_c.encode("utf-8"))
                    elif att.get("file_size"):
                        try:
                            extra_bytes += min(200_000, int(att["file_size"]))
                        except (TypeError, ValueError):
                            pass

    joined = " ".join(c for c in chunks if c)
    return joined, extra_bytes, used_tools


def _parse_claude_conversations_payload(
    payload: Any,
    source_label: str,
    days: int = 30,
    price_per_m: float = 5.0,
) -> dict[str, Any]:
    cutoff = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=max(1, int(days)))
    convs = payload if isinstance(payload, list) else (payload.get("conversations", []) if isinstance(payload, dict) else [])
    flush_steps = resolve_flush_step_interval()
    output_price_per_m = price_per_m * 5.0

    conversations_in_window = 0
    messages_in_window = 0
    est_input_tokens = 0
    est_output_tokens = 0
    wasted_bloat_tokens = 0
    bbb_optimized_tokens = 0
    csi_red_threads = 0
    csi_yellow_threads = 0
    marathon_threads = 0
    thread_summaries: list[dict[str, Any]] = []

    for conv in convs:
        if not isinstance(conv, dict):
            continue
        ts = _parse_iso_datetime(conv.get("updated_at") or conv.get("created_at"))
        if ts is not None and ts < cutoff:
            continue
        msgs = conv.get("chat_messages") or conv.get("messages") or []
        if not isinstance(msgs, list) or not msgs:
            continue

        valid_msgs = [m for m in msgs if isinstance(m, dict)]
        if not valid_msgs:
            continue

        conversations_in_window += 1
        running_context_chars = 0
        running_unshielded_tok = 0
        running_flushed_sliced_tok = 0
        conv_in_tok = 0
        conv_out_tok = 0
        conv_opt_in_tok = 0
        conv_bytes = 0
        conv_trunc_steps = 0
        conv_used_tools = False
        assistant_turns = 0

        for step_idx, msg in enumerate(valid_msgs, start=1):
            messages_in_window += 1
            text, att_bytes, msg_tools = _extract_claude_chat_message_parts(msg)
            if msg_tools:
                conv_used_tools = True
            sender = str(msg.get("sender") or msg.get("role") or "").lower()
            text_bytes = len(text.encode("utf-8"))
            eff_bytes = text_bytes + att_bytes
            conv_bytes += eff_bytes
            if eff_bytes > 16_000:
                conv_trunc_steps += 1

            char_len = len(text) + att_bytes
            running_context_chars += char_len
            step_tok = max(1, eff_bytes // 4) if eff_bytes > 0 else 0
            if eff_bytes > 2000:
                base_cap = min(step_tok, 500)
                compressed_tok = base_cap + int(round(max(0, step_tok - base_cap) * 0.10))  # noqa: RUF046
            else:
                compressed_tok = step_tok

            running_unshielded_tok = min(MAX_CONTEXT_WINDOW_TOKENS, running_unshielded_tok + step_tok)
            if (step_idx > flush_steps and (step_idx - 1) % flush_steps == 0) or (
                conv_bytes >= 120_000 and step_idx > 25 and (step_idx - 1) % 25 == 0
            ):
                running_flushed_sliced_tok = 450 + compressed_tok
            else:
                running_flushed_sliced_tok = min(
                    MAX_CONTEXT_WINDOW_TOKENS, running_flushed_sliced_tok + compressed_tok
                )

            if sender in ("assistant", "model"):
                assistant_turns += 1
                out_t = max(1, len(text) // 4) if text else 0
                in_t = min(MAX_CONTEXT_WINDOW_TOKENS, max(1, running_context_chars // 4)) if running_context_chars else 0
                est_output_tokens += out_t
                est_input_tokens += in_t
                conv_out_tok += out_t
                conv_in_tok += in_t
                conv_opt_in_tok += min(in_t, max(1, running_flushed_sliced_tok))

        if assistant_turns == 0 and conv_bytes > 0:
            conv_in_tok = max(1, conv_bytes // 4)
            conv_opt_in_tok = conv_in_tok

        conv_wasted_tok = max(0, conv_in_tok - conv_opt_in_tok)
        wasted_bloat_tokens += conv_wasted_tok
        bbb_optimized_tokens += conv_opt_in_tok

        full_kb = round(conv_bytes / 1024.0, 1)
        csi, tier = calculate_csi(
            steps=len(valid_msgs),
            full_size_kb=full_kb,
            truncated_steps=conv_trunc_steps,
        )
        if tier == "RED":
            csi_red_threads += 1
        elif tier == "YELLOW":
            csi_yellow_threads += 1
        if assistant_turns >= 25:
            marathon_threads += 1

        if conv_trunc_steps > 0:
            trigger = "TRUNCATION_CASCADE"
        elif len(valid_msgs) > 25:
            trigger = "QUADRATIC_TURN_TAX"
        elif conv_used_tools and conv_wasted_tok > 0:
            trigger = "UNBOUNDED_TOOL_DUMP"
        else:
            trigger = "NOMINAL"

        conv_spend_usd = round(
            (conv_in_tok / 1_000_000.0) * price_per_m
            + (conv_out_tok / 1_000_000.0) * output_price_per_m,
            2,
        )
        conv_savable_usd = round((conv_wasted_tok / 1_000_000.0) * price_per_m, 2)
        cid = _sanitize_terminal_text(conv.get("uuid") or conv.get("id") or f"chat-{conversations_in_window}")
        raw_name = _sanitize_terminal_text(conv.get("name") or conv.get("title") or "")[:40]
        thread_summaries.append(
            {
                "conv_id": cid,
                "short_id": cid[:8],
                "title": raw_name,
                "steps": len(valid_msgs),
                "turns": assistant_turns,
                "transcript_kb": full_kb,
                "csi": csi,
                "health_tier": tier,
                "bloat_trigger": trigger,
                "input_tokens": conv_in_tok,
                "wasted_bloat_tokens": conv_wasted_tok,
                "estimated_spend_usd": conv_spend_usd,
                "savable_usd": conv_savable_usd,
            }
        )

    thread_summaries.sort(key=lambda r: (r["estimated_spend_usd"], r["wasted_bloat_tokens"]), reverse=True)
    est_spend_usd = round(
        (est_input_tokens / 1_000_000.0) * price_per_m
        + (est_output_tokens / 1_000_000.0) * output_price_per_m,
        2,
    )
    savable_usd = round((wasted_bloat_tokens / 1_000_000.0) * price_per_m, 2)
    bloat_pct = round((wasted_bloat_tokens / float(max(1, est_input_tokens))) * 100.0, 1) if est_input_tokens > 0 else 0.0
    quota_stretch = (
        round(float(est_input_tokens) / float(max(1, bbb_optimized_tokens)), 2)
        if est_input_tokens > 0 and bbb_optimized_tokens > 0
        else 1.0
    )

    return {
        "ok": True,
        "source": "claude_export_json",
        "label": source_label,
        "window_days": days,
        "conversations": conversations_in_window,
        "messages": messages_in_window,
        "input_tokens": est_input_tokens,
        "output_tokens": est_output_tokens,
        "total_tokens": est_input_tokens + est_output_tokens,
        "wasted_bloat_tokens": wasted_bloat_tokens,
        "bbb_optimized_tokens": bbb_optimized_tokens,
        "avoidable_bloat_pct": bloat_pct,
        "quota_stretch_multiple": quota_stretch,
        "csi_red_threads": csi_red_threads,
        "csi_yellow_threads": csi_yellow_threads,
        "marathon_threads": marathon_threads,
        "estimated_spend_usd": est_spend_usd,
        "estimated_wbc_savable_usd": savable_usd,
        "top_bloated_conversations": thread_summaries[:5],
    }


def _parse_billing_csv(
    csv_text: str,
    source_label: str,
    days: int = 30,
    price_per_m: float = 5.0,
) -> dict[str, Any]:
    cutoff = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=max(1, int(days)))
    reader = csv.DictReader(io.StringIO(csv_text.lstrip("\ufeff")))
    rows_matched = 0
    input_tokens = 0
    output_tokens = 0
    cache_read_tokens = 0
    cache_create_tokens = 0
    cache_create_5m_tokens = 0
    cache_create_1h_tokens = 0
    explicit_cost_usd = 0.0
    has_explicit_cost = False
    model_buckets: dict[str, dict[str, Any]] = {}
    key_buckets: dict[str, dict[str, Any]] = {}
    workspace_buckets: dict[str, dict[str, Any]] = {}

    def _str_val(row: dict[str, Any], keys: tuple[str, ...]) -> str:
        for k in keys:
            for rk, rv in row.items():
                if rk and rk.strip().lower() == k and rv not in (None, ""):
                    s = str(rv).strip()
                    if s:
                        return s
        return ""

    def _num(row: dict[str, Any], keys: tuple[str, ...]) -> float:
        for k in keys:
            for rk, rv in row.items():
                if rk and rk.strip().lower() == k and rv not in (None, ""):
                    cleaned = re.sub(r"(?i)\b(?:usd|cents?)\b", "", str(rv)).strip()
                    cleaned = cleaned.replace("$", "").replace(",", "").strip()
                    try:
                        return float(cleaned)
                    except ValueError:
                        return 0.0
        return 0.0

    def _cost_val(row: dict[str, Any]) -> tuple[float, bool]:
        cents_v = _num(row, ("cost_cents", "amount_cents"))
        if cents_v != 0.0:
            return cents_v / 100.0, True
        unit_hint = _str_val(row, ("unit", "currency_unit", "amount_unit")).lower()
        usd_cols = ("cost_usd", "total_cost_usd", "amount_usd", "spend_usd")
        for k in usd_cols:
            for rk, rv in row.items():
                if rk and rk.strip().lower() == k and rv not in (None, ""):
                    v = _num(row, (k,))
                    return v, True
        generic_cols = ("cost", "amount", "usd", "line_item_amount")
        for k in generic_cols:
            for rk, rv in row.items():
                if rk and rk.strip().lower() == k and rv not in (None, ""):
                    v = _num(row, (k,))
                    if unit_hint in ("cents", "cent", "usd_cents"):
                        v = v / 100.0
                    return v, True
        return 0.0, False

    def _date_val(row: dict[str, Any]) -> dt.datetime | None:
        date_keys = (
            "usage_date_utc",
            "date",
            "usage_date",
            "start_time",
            "time_bucket",
            "timestamp",
            "created_at",
            "bucket_start",
            "start_date",
            "day",
        )
        for k in date_keys:
            for rk, rv in row.items():
                if rk and rk.strip().lower() == k and rv:
                    parsed = _parse_iso_datetime(rv)
                    if parsed is not None:
                        return parsed
        return None

    output_price_per_m = price_per_m * 5.0

    def _accum_bucket(
        store: dict[str, dict[str, Any]],
        name: str,
        in_tok: int,
        cr_tok: int,
        cc_tok: int,
        out_tok: int,
        row_usd: float,
    ) -> None:
        if not name:
            return
        b = store.setdefault(
            name,
            {
                "spend_usd": 0.0,
                "input_tokens": 0,
                "cache_read_tokens": 0,
                "cache_create_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
            },
        )
        b["spend_usd"] += row_usd
        b["input_tokens"] += in_tok
        b["cache_read_tokens"] += cr_tok
        b["cache_create_tokens"] += cc_tok
        b["output_tokens"] += out_tok
        b["total_tokens"] += in_tok + cr_tok + cc_tok + out_tok

    for row in reader:
        if not isinstance(row, dict):
            continue
        row_dt = _date_val(row)
        if row_dt is not None and row_dt < cutoff:
            continue
        rows_matched += 1
        in_t = int(
            _num(
                row,
                (
                    "input_tokens_no_cache",
                    "uncached_input_tokens",
                    "input_tokens",
                    "prompt_tokens",
                    "n_context_tokens_total",
                ),
            )
        )
        out_t = int(_num(row, ("output_tokens", "completion_tokens", "n_generated_tokens_total")))
        cr_t = int(
            _num(
                row,
                (
                    "input_tokens_cache_read",
                    "cache_read_input_tokens",
                    "cached_input_tokens",
                    "cache_read_tokens",
                ),
            )
        )
        cc_total = _num(
            row,
            (
                "input_tokens_cache_create",
                "cache_creation_input_tokens",
                "cache_write_input_tokens",
                "cache_create_tokens",
            ),
        )
        cc_5m = int(
            _num(
                row,
                (
                    "input_tokens_cache_create_5m",
                    "cache_creation_5m_input_tokens",
                    "ephemeral_5m_input_tokens",
                ),
            )
        )
        cc_1h = int(
            _num(
                row,
                (
                    "input_tokens_cache_create_1h",
                    "cache_creation_1h_input_tokens",
                    "ephemeral_1h_input_tokens",
                ),
            )
        )
        cc_t = int(max(cc_total, float(cc_5m + cc_1h)))
        cost_v, row_has_cost = _cost_val(row)

        input_tokens += in_t
        output_tokens += out_t
        cache_read_tokens += cr_t
        cache_create_tokens += cc_t
        cache_create_5m_tokens += cc_5m
        cache_create_1h_tokens += cc_1h
        if row_has_cost and cost_v > 0:
            explicit_cost_usd += cost_v
            has_explicit_cost = True

        row_modeled_usd = (
            (in_t / 1_000_000.0) * price_per_m
            + (cc_t / 1_000_000.0) * (price_per_m * 1.25)
            + (cr_t / 1_000_000.0) * (price_per_m * 0.1)
            + (out_t / 1_000_000.0) * output_price_per_m
        )
        row_eff_usd = cost_v if (row_has_cost and cost_v > 0) else row_modeled_usd

        raw_model = _str_val(row, ("model_version", "model", "model_id", "model_name", "snapshot_id"))
        model_lbl = _sanitize_terminal_text(raw_model)[:48] if raw_model else ""
        raw_key = _str_val(row, ("api_key_name", "api_key", "key_name", "api_key_id"))
        key_lbl = _sanitize_api_key_label(raw_key) if raw_key else ""
        raw_ws = _str_val(row, ("workspace", "workspace_name", "workspace_id", "project", "project_name", "project_id"))
        ws_lbl = _sanitize_terminal_text(raw_ws)[:36] if raw_ws else ""

        _accum_bucket(model_buckets, model_lbl, in_t, cr_t, cc_t, out_t, row_eff_usd)
        _accum_bucket(key_buckets, key_lbl, in_t, cr_t, cc_t, out_t, row_eff_usd)
        _accum_bucket(workspace_buckets, ws_lbl, in_t, cr_t, cc_t, out_t, row_eff_usd)

    modeled_in_usd = (
        (input_tokens / 1_000_000.0) * price_per_m
        + (cache_create_tokens / 1_000_000.0) * (price_per_m * 1.25)
        + (cache_read_tokens / 1_000_000.0) * (price_per_m * 0.1)
    )
    modeled_out_usd = (output_tokens / 1_000_000.0) * output_price_per_m
    if has_explicit_cost:
        spend_usd = round(explicit_cost_usd, 4 if 0 < explicit_cost_usd < 0.01 else 2)
    else:
        spend_usd = round(modeled_in_usd + modeled_out_usd, 2)

    total_tokens = input_tokens + cache_create_tokens + cache_read_tokens + output_tokens
    tot_in_pool = input_tokens + cache_create_tokens + cache_read_tokens
    cache_hit_pct = round((cache_read_tokens / float(max(1, tot_in_pool))) * 100.0, 1) if tot_in_pool > 0 else 0.0
    uncached_in_pct = round((input_tokens / float(max(1, tot_in_pool))) * 100.0, 1) if tot_in_pool > 0 else 0.0
    # Estimate WBC savings on Console API traffic: auto-ephemeral prompt caching on uncached input + BBB slicing
    if tot_in_pool > 0:
        in_share = modeled_in_usd / max(0.01, modeled_in_usd + modeled_out_usd)
        eff_in_spend = spend_usd * in_share
        save_ratio = 0.62 if cache_hit_pct < 35.0 else 0.42
        est_savable_usd = round(eff_in_spend * save_ratio, 2)
    else:
        est_savable_usd = round(spend_usd * 0.35, 2) if spend_usd > 0 else 0.0

    def _finalize_buckets(store: dict[str, dict[str, Any]], id_field: str) -> list[dict[str, Any]]:
        ranked = sorted(
            store.items(),
            key=lambda kv: (kv[1]["spend_usd"], kv[1]["total_tokens"], kv[0]),
            reverse=True,
        )[:5]
        denom_usd = sum(v["spend_usd"] for v in store.values())
        out_items: list[dict[str, Any]] = []
        for name, b in ranked:
            b_in_pool = b["input_tokens"] + b["cache_read_tokens"] + b["cache_create_tokens"]
            if denom_usd > 0:
                share = round((b["spend_usd"] / denom_usd) * 100.0, 1)
            elif total_tokens > 0:
                share = round((b["total_tokens"] / float(total_tokens)) * 100.0, 1)
            else:
                share = 0.0
            out_items.append(
                {
                    id_field: name,
                    "spend_usd": round(b["spend_usd"], 4 if 0 < b["spend_usd"] < 0.01 else 2),
                    "share_pct": share,
                    "input_tokens": b["input_tokens"],
                    "cache_read_tokens": b["cache_read_tokens"],
                    "cache_create_tokens": b["cache_create_tokens"],
                    "output_tokens": b["output_tokens"],
                    "total_tokens": b["total_tokens"],
                    "uncached_input_pct": round((b["input_tokens"] / float(max(1, b_in_pool))) * 100.0, 1)
                    if b_in_pool > 0
                    else 0.0,
                }
            )
        return out_items

    if total_tokens > 0 and has_explicit_cost:
        csv_kind = "combined"
    elif total_tokens > 0:
        csv_kind = "usage"
    elif has_explicit_cost:
        csv_kind = "cost"
    else:
        csv_kind = "empty"

    return {
        "ok": True,
        "source": "billing_csv",
        "csv_kind": csv_kind,
        "label": source_label,
        "window_days": days,
        "rows": rows_matched,
        "input_tokens": input_tokens,
        "cache_create_tokens": cache_create_tokens,
        "cache_create_5m_tokens": cache_create_5m_tokens,
        "cache_create_1h_tokens": cache_create_1h_tokens,
        "cache_read_tokens": cache_read_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "cache_hit_rate_pct": cache_hit_pct,
        "uncached_input_pct": uncached_in_pct,
        "estimated_spend_usd": spend_usd,
        "estimated_wbc_savable_usd": est_savable_usd,
        "exact_cost_reported": has_explicit_cost,
        "top_models": _finalize_buckets(model_buckets, "model"),
        "top_keys": _finalize_buckets(key_buckets, "api_key"),
        "top_workspaces": _finalize_buckets(workspace_buckets, "workspace"),
    }


def parse_cloud_export(
    file_path: str | Path,
    days: int = 30,
    price_per_m: float = 5.0,
) -> dict[str, Any]:
    """Parse an offline Claude.ai export (`conversations.json` / `.zip`) or Console billing `.csv`."""
    p = Path(file_path).expanduser().resolve()
    safe_label = _sanitize_terminal_text(p.name or str(file_path))
    if not p.is_file():
        return {"ok": False, "source": "import", "label": safe_label, "error": f"File not found: {safe_label}"}

    max_bytes = _get_max_export_bytes()
    try:
        file_sz = p.stat().st_size
    except OSError as exc:
        return {"ok": False, "source": "import", "label": safe_label, "error": _sanitize_terminal_text(exc)}

    if file_sz > max_bytes:
        return {
            "ok": False,
            "source": "import",
            "label": safe_label,
            "error": f"Export file exceeds safety limit ({file_sz} > {max_bytes} bytes)",
        }

    suffix = p.suffix.lower()
    try:
        if suffix == ".zip":
            with zipfile.ZipFile(p, "r") as zf:
                conv_member = next(
                    (
                        name
                        for name in zf.namelist()
                        if (name == "conversations.json" or name.endswith("/conversations.json"))
                        and ".." not in Path(name).parts
                    ),
                    None,
                )
                if not conv_member:
                    return {
                        "ok": False,
                        "source": "import",
                        "label": safe_label,
                        "error": "No conversations.json found inside zip archive",
                    }
                zinfo = zf.getinfo(conv_member)
                if zinfo.file_size > max_bytes:
                    return {
                        "ok": False,
                        "source": "import",
                        "label": safe_label,
                        "error": f"Compressed member exceeds safety limit ({zinfo.file_size} > {max_bytes} bytes)",
                    }
                with zf.open(conv_member, "r") as member_fp:
                    raw_bytes = member_fp.read(max_bytes + 1)
                if len(raw_bytes) > max_bytes:
                    return {
                        "ok": False,
                        "source": "import",
                        "label": safe_label,
                        "error": f"Decompressed stream exceeds safety limit ({max_bytes} bytes)",
                    }
                payload = json.loads(raw_bytes.decode("utf-8", errors="ignore"))
            return _parse_claude_conversations_payload(payload, safe_label, days=days, price_per_m=price_per_m)

        if suffix == ".csv":
            txt = p.read_text(encoding="utf-8", errors="ignore")
            return _parse_billing_csv(txt, safe_label, days=days, price_per_m=price_per_m)

        # Default: JSON (Claude conversations.json)
        payload = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
        return _parse_claude_conversations_payload(payload, safe_label, days=days, price_per_m=price_per_m)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "source": "import", "label": safe_label, "error": _sanitize_terminal_text(exc)}


def _read_macos_keychain_admin_key(*, allow_under_test: bool = False) -> str | None:
    """
    Read-only lookup of `ANTHROPIC_ADMIN_API_KEY` from the local macOS login Keychain.

    Strictly local, read-only, bounded (`<= 1.5s`), and skipped when `WBC_TESTING=1`
    (unless `allow_under_test=True` in isolated mocked unit tests) so automated test
    runs never trigger a macOS Keychain dialog.
    """
    if sys.platform != "darwin":
        return None
    if not allow_under_test and os.environ.get("WBC_TESTING", "").strip().lower() in ("1", "true", "yes", "on"):
        return None
    try:
        proc = subprocess.run(
            ["security", "find-generic-password", "-s", "ANTHROPIC_ADMIN_API_KEY", "-w"],
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=1.5,
            check=False,
        )
        if proc.returncode == 0:
            secret_val = (proc.stdout or "").strip()
            if secret_val:
                return secret_val
    except Exception:  # noqa: BLE001
        return None
    return None


def resolve_anthropic_admin_key(
    explicit_key: str | None = None,
    *,
    allow_keychain: bool = True,
    allow_under_test: bool = False,
) -> str | None:
    """
    Resolve an Anthropic Organization Admin API key strictly locally without persisting it:
      1. Explicit `--anthropic-admin-key` flag
      2. `ANTHROPIC_ADMIN_API_KEY` environment variable
      3. Optional read-only macOS Keychain (`security find-generic-password -s ANTHROPIC_ADMIN_API_KEY -w`)
    """
    direct = (explicit_key or "").strip()
    if direct:
        return direct
    env_val = os.environ.get("ANTHROPIC_ADMIN_API_KEY", "").strip()
    if env_val:
        return env_val
    if allow_keychain:
        return _read_macos_keychain_admin_key(allow_under_test=allow_under_test)
    return None


def _parse_cost_report_item_usd(res: dict[str, Any]) -> float:
    """
    Normalize a single `/v1/organizations/cost_report` result object into USD dollars.

    Currency / unit conventions:
      1. Explicit USD fields (`cost_usd`, `amount_usd`, `total_cost_usd`, `spend_usd`), `$`-prefixed
         strings (`"$4.75"`), or explicit `unit="usd"` are treated directly as decimal USD dollars.
      2. Explicit cents fields (`cost_cents`, `amount_cents`), `"cents"` strings, or `unit="cents"`
         are divided by `100.0`.
      3. Real Anthropic Cost API responses (`/v1/organizations/cost_report`, OpenAPI `2023-06-01`)
         emit `{"currency": "USD", "amount": "123.45"}` where `amount` is denominated in the
         lowest currency unit (USD cents, so `"123.45"` = `$1.2345` USD) -> divided by `100.0`.
      4. Legacy / minimal untyped payloads without `"currency"` (e.g. `{"amount": "4.75"}` in
         unit mocks) are treated directly as decimal USD dollars (`$4.75`).
    """
    def _to_float(val: Any) -> float | None:
        if val in (None, ""):
            return None
        try:
            cleaned = re.sub(r"(?i)\b(?:usd|cents?)\b", "", str(val)).strip()
            cleaned = cleaned.replace("$", "").replace(",", "").strip()
            return float(cleaned) if cleaned else None
        except (TypeError, ValueError):
            return None

    for usd_key in ("cost_usd", "amount_usd", "total_cost_usd", "spend_usd"):
        if usd_key in res and res.get(usd_key) not in (None, ""):
            fv = _to_float(res.get(usd_key))
            return fv if fv is not None else 0.0

    for cents_key in ("cost_cents", "amount_cents"):
        if cents_key in res and res.get(cents_key) not in (None, ""):
            fv = _to_float(res.get(cents_key))
            return (fv / 100.0) if fv is not None else 0.0

    raw_amt = res.get("amount") if res.get("amount") not in (None, "") else res.get("cost")
    fv = _to_float(raw_amt)
    if fv is None:
        return 0.0

    raw_str = str(raw_amt).strip()
    low_str = raw_str.lower()
    if "$" in raw_str or re.search(r"\busd\b", low_str):
        return fv
    if "cent" in low_str:
        return fv / 100.0

    unit = str(res.get("unit") or res.get("amount_unit") or res.get("currency_unit") or "").strip().lower()
    if unit in ("cents", "cent", "usd_cents", "minor"):
        return fv / 100.0
    if unit in ("usd", "dollar", "dollars", "major"):
        return fv

    currency = str(res.get("currency") or "").strip().lower()
    if currency in ("cents", "cent", "usd_cents"):
        return fv / 100.0
    if currency == "usd":
        return fv / 100.0

    return fv


def _extract_cost_model_label(res: dict[str, Any], known_models: Iterable[str]) -> str:
    """Resolve a canonical model label from a `cost_report` item (`model` or `description`)."""
    known_list = [m for m in known_models if m]

    def _merge_with_known(candidate: str) -> str:
        c_low = candidate.lower()
        for km in known_list:
            if km.lower() == c_low:
                return km
        prefix_hits = [km for km in known_list if km.lower().startswith(c_low) or c_low.startswith(km.lower())]
        if len(prefix_hits) == 1:
            return prefix_hits[0]
        return candidate

    raw_m = str(
        res.get("model") or res.get("model_version") or res.get("model_id") or res.get("model_name") or ""
    ).strip()
    if raw_m:
        return _merge_with_known(_sanitize_terminal_text(raw_m)[:48])

    desc = str(res.get("description") or "").strip()
    if not desc:
        return ""

    slug_m = re.search(r"\b(claude-[a-z0-9.\-]+)\b", desc.lower())
    if slug_m:
        return _merge_with_known(_sanitize_terminal_text(slug_m.group(1))[:48])

    norm_desc = re.sub(r"[^a-z0-9]+", " ", desc.lower()).strip()
    desc_tokens = set(norm_desc.split())
    for km in known_list:
        base_km = re.sub(r"-\d{8}$", "", km.lower())
        km_tokens = [t for t in re.sub(r"[^a-z0-9]+", " ", base_km).split() if t]
        if km_tokens and all(t in desc_tokens for t in km_tokens):
            return km

    fam_m = re.search(
        r"\bclaude\s+(?:(\d+(?:\s+\d+)?)\s+)?(opus|sonnet|haiku)(?:\s+(\d+(?:\s+\d+)?))?\b",
        norm_desc,
    )
    if fam_m:
        pre_ver, fam, post_ver = fam_m.group(1), fam_m.group(2), fam_m.group(3)
        if pre_ver:
            slug = f"claude-{pre_ver.replace(' ', '-')}-{fam}"
        elif post_ver:
            slug = f"claude-{fam}-{post_ver.replace(' ', '-')}"
        else:
            slug = f"claude-{fam}"
        return _merge_with_known(slug[:48])

    return ""


def fetch_anthropic_cloud_usage(
    admin_api_key: str,
    days: int = 30,
    timeout: float = 15.0,
    *,
    max_pages: int = MAX_ADMIN_API_PAGES,
) -> dict[str, Any]:
    """
    Fetch organization-level cloud token usage & USD cost from Anthropic's Admin API:
      - GET /v1/organizations/usage_report/messages (paginated, `group_by[]=model`)
      - GET /v1/organizations/cost_report (paginated, `group_by[]=description`)
    """
    key = (admin_api_key or "").strip()
    if not key:
        return {
            "ok": False,
            "source": "anthropic_admin_api",
            "label": "Anthropic Admin API",
            "error": "Missing ANTHROPIC_ADMIN_API_KEY",
        }

    page_cap = min(MAX_ADMIN_API_PAGES, max(1, int(max_pages)))
    now = dt.datetime.now(dt.timezone.utc)
    start = now - dt.timedelta(days=max(1, int(days)))
    base_qs = urllib.parse.urlencode(
        {
            "starting_at": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "ending_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "bucket_width": "1d",
        }
    )
    headers = {
        "x-api-key": key,
        "anthropic-version": "2023-06-01",
        "accept": "application/json",
    }

    def _scrub_err(exc: BaseException) -> str:
        raw_msg = str(exc or "")
        if len(key) >= 4:
            raw_msg = raw_msg.replace(key, "[redacted]")
        return _sanitize_terminal_text(raw_msg)

    def _get_json(url: str) -> dict[str, Any]:
        parsed_u = urllib.parse.urlparse(url)
        if parsed_u.scheme != "https" or parsed_u.hostname != "api.anthropic.com":
            raise ValueError("Untrusted Anthropic Admin API URL")
        req = urllib.request.Request(url, headers=headers, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read(MAX_ADMIN_API_RESPONSE_BYTES + 1)
        if len(raw) > MAX_ADMIN_API_RESPONSE_BYTES:
            raise ValueError("Anthropic Admin API response exceeded safety limit")
        return json.loads(raw.decode("utf-8", errors="ignore"))

    def _fetch_paginated_buckets(
        endpoint_path: str,
        group_by_field: str,
        label_prefix: str,
    ) -> tuple[list[dict[str, Any]], int, bool]:
        buckets: list[dict[str, Any]] = []
        pages_fetched = 0
        seen_cursors: set[str] = set()
        page_token: str | None = None
        endpoint_ok = False
        while pages_fetched < page_cap:
            qs = f"{base_qs}&group_by[]={group_by_field}"
            if page_token:
                qs = f"{qs}&{urllib.parse.urlencode({'page': page_token})}"
            try:
                payload = _get_json(f"https://api.anthropic.com/v1/organizations/{endpoint_path}?{qs}")
            except (urllib.error.URLError, urllib.error.HTTPError, Exception) as exc:  # noqa: BLE001
                errors.append(f"{label_prefix}: {_scrub_err(exc)}")
                break
            endpoint_ok = True
            pages_fetched += 1
            data_items = payload.get("data", []) or []
            if isinstance(data_items, list):
                buckets.extend(b for b in data_items if isinstance(b, dict))
            has_more = bool(payload.get("has_more"))
            raw_next = payload.get("next_page")
            next_cursor = str(raw_next).strip() if raw_next is not None else ""
            if not has_more or not next_cursor:
                break
            if next_cursor in seen_cursors:
                errors.append(f"{label_prefix}: duplicate pagination cursor halted")
                break
            if pages_fetched >= page_cap:
                errors.append(f"{label_prefix}: capped at {page_cap} pages")
                break
            seen_cursors.add(next_cursor)
            page_token = next_cursor
        return buckets, pages_fetched, endpoint_ok

    input_tokens = 0
    cache_read_tokens = 0
    cache_create_tokens = 0
    cache_create_5m_tokens = 0
    cache_create_1h_tokens = 0
    output_tokens = 0
    modeled_in_usd = 0.0
    modeled_out_usd = 0.0
    cost_usd = 0.0
    unattributed_cost_usd = 0.0
    has_explicit_cost = False
    errors: list[str] = []
    model_buckets: dict[str, dict[str, Any]] = {}

    def _ensure_model_bucket(name: str) -> dict[str, Any]:
        return model_buckets.setdefault(
            name,
            {
                "input_tokens": 0,
                "cache_read_tokens": 0,
                "cache_create_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "modeled_usd": 0.0,
                "exact_usd": 0.0,
            },
        )

    usage_buckets, usage_pages, usage_ok = _fetch_paginated_buckets(
        "usage_report/messages", "model", "usage_report"
    )
    for bucket in usage_buckets:
        for res in bucket.get("results", [bucket]) or []:
            if not isinstance(res, dict):
                continue
            if "uncached_input_tokens" in res and res.get("uncached_input_tokens") is not None:
                r_in = max(0, int(res.get("uncached_input_tokens") or 0))
            else:
                r_in = max(0, int(res.get("input_tokens") or 0))
            r_cr = max(0, int(res.get("cache_read_input_tokens") or 0))
            cc_nested = res.get("cache_creation") if isinstance(res.get("cache_creation"), dict) else {}
            r_cc_5m = max(
                0,
                int(
                    cc_nested.get("ephemeral_5m_input_tokens")
                    or res.get("ephemeral_5m_input_tokens")
                    or res.get("cache_creation_5m_input_tokens")
                    or 0
                ),
            )
            r_cc_1h = max(
                0,
                int(
                    cc_nested.get("ephemeral_1h_input_tokens")
                    or res.get("ephemeral_1h_input_tokens")
                    or res.get("cache_creation_1h_input_tokens")
                    or 0
                ),
            )
            r_cc_flat = max(
                0,
                int(
                    res.get("cache_creation_input_tokens")
                    or res.get("cache_write_input_tokens")
                    or cc_nested.get("cache_creation_input_tokens")
                    or 0
                ),
            )
            r_cc = max(r_cc_flat, r_cc_5m + r_cc_1h)
            r_out = max(0, int(res.get("output_tokens") or 0))

            input_tokens += r_in
            cache_read_tokens += r_cr
            cache_create_tokens += r_cc
            cache_create_5m_tokens += r_cc_5m
            cache_create_1h_tokens += r_cc_1h
            output_tokens += r_out

            raw_model = str(
                res.get("model") or res.get("model_version") or res.get("model_id") or ""
            ).strip()
            model_lbl = _sanitize_terminal_text(raw_model)[:48] if raw_model else ""
            m_in_rate, m_cw_rate, m_cr_rate, m_out_rate = lookup_proxy_model_pricing(model_lbl)
            r_in_usd = (
                (r_in / 1_000_000.0) * m_in_rate
                + (r_cc / 1_000_000.0) * m_cw_rate
                + (r_cr / 1_000_000.0) * m_cr_rate
            )
            r_out_usd = (r_out / 1_000_000.0) * m_out_rate
            modeled_in_usd += r_in_usd
            modeled_out_usd += r_out_usd

            if model_lbl:
                mb = _ensure_model_bucket(model_lbl)
                mb["input_tokens"] += r_in
                mb["cache_read_tokens"] += r_cr
                mb["cache_create_tokens"] += r_cc
                mb["output_tokens"] += r_out
                mb["total_tokens"] += r_in + r_cr + r_cc + r_out
                mb["modeled_usd"] += r_in_usd + r_out_usd

    cost_buckets, cost_pages, cost_ok = _fetch_paginated_buckets(
        "cost_report", "description", "cost_report"
    )
    for bucket in cost_buckets:
        for res in bucket.get("results", [bucket]) or []:
            if not isinstance(res, dict):
                continue
            item_usd = _parse_cost_report_item_usd(res)
            if item_usd <= 0.0:
                continue
            cost_usd += item_usd
            has_explicit_cost = True
            cost_model = _extract_cost_model_label(res, model_buckets.keys())
            if cost_model:
                mb = _ensure_model_bucket(cost_model)
                mb["exact_usd"] += item_usd
            else:
                unattributed_cost_usd += item_usd

    if not usage_ok and not cost_ok:
        return {
            "ok": False,
            "source": "anthropic_admin_api",
            "label": "Anthropic Admin API",
            "window_days": days,
            "error": "; ".join(errors),
        }

    total_tokens = input_tokens + cache_create_tokens + cache_read_tokens + output_tokens
    tot_in_pool = input_tokens + cache_create_tokens + cache_read_tokens
    cache_hit_pct = round((cache_read_tokens / float(max(1, tot_in_pool))) * 100.0, 1) if tot_in_pool > 0 else 0.0
    uncached_in_pct = round((input_tokens / float(max(1, tot_in_pool))) * 100.0, 1) if tot_in_pool > 0 else 0.0

    if has_explicit_cost:
        spend_usd = round(cost_usd, 4 if 0 < cost_usd < 0.01 else 2)
    elif total_tokens > 0:
        spend_usd = round(modeled_in_usd + modeled_out_usd, 2)
    else:
        spend_usd = 0.0

    if tot_in_pool > 0:
        in_share = modeled_in_usd / max(0.01, modeled_in_usd + modeled_out_usd)
        eff_in_spend = spend_usd * in_share
        save_ratio = 0.62 if cache_hit_pct < 35.0 else 0.42
        est_savable_usd = round(eff_in_spend * save_ratio, 2)
    else:
        est_savable_usd = round(spend_usd * 0.35, 2) if spend_usd > 0 else 0.0

    # Resolve per-model USD attribution (`exact_usd` when available, otherwise proportional/modeled)
    unmatched_models = [b for b in model_buckets.values() if b["exact_usd"] == 0.0 and b["modeled_usd"] > 0.0]
    unmatched_modeled_total = sum(b["modeled_usd"] for b in unmatched_models)
    resolved_models: list[tuple[str, dict[str, Any], float]] = []
    for name, b in model_buckets.items():
        if b["exact_usd"] > 0.0:
            eff_usd = b["exact_usd"]
        elif has_explicit_cost and unattributed_cost_usd > 0.0 and unmatched_modeled_total > 0.0:
            eff_usd = unattributed_cost_usd * (b["modeled_usd"] / unmatched_modeled_total)
        else:
            eff_usd = b["modeled_usd"]
        resolved_models.append((name, b, eff_usd))

    resolved_models.sort(key=lambda item: (item[2], item[1]["total_tokens"], item[0]), reverse=True)
    denom_model_usd = sum(item[2] for item in resolved_models)
    top_models: list[dict[str, Any]] = []
    for name, b, eff_usd in resolved_models[:5]:
        b_in_pool = b["input_tokens"] + b["cache_read_tokens"] + b["cache_create_tokens"]
        if denom_model_usd > 0.0:
            share = round((eff_usd / denom_model_usd) * 100.0, 1)
        elif total_tokens > 0:
            share = round((b["total_tokens"] / float(total_tokens)) * 100.0, 1)
        else:
            share = 0.0
        top_models.append(
            {
                "model": name,
                "spend_usd": round(eff_usd, 4 if 0 < eff_usd < 0.01 else 2),
                "share_pct": share,
                "input_tokens": b["input_tokens"],
                "cache_read_tokens": b["cache_read_tokens"],
                "cache_create_tokens": b["cache_create_tokens"],
                "output_tokens": b["output_tokens"],
                "total_tokens": b["total_tokens"],
                "uncached_input_pct": round((b["input_tokens"] / float(max(1, b_in_pool))) * 100.0, 1)
                if b_in_pool > 0
                else 0.0,
            }
        )

    return {
        "ok": True,
        "source": "anthropic_admin_api",
        "label": "Anthropic Admin API",
        "window_days": days,
        "usage_pages_fetched": usage_pages,
        "cost_pages_fetched": cost_pages,
        "input_tokens": input_tokens,
        "cache_create_tokens": cache_create_tokens,
        "cache_creation_input_tokens": cache_create_tokens,
        "cache_create_5m_tokens": cache_create_5m_tokens,
        "cache_create_1h_tokens": cache_create_1h_tokens,
        "cache_read_tokens": cache_read_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "cache_hit_rate_pct": cache_hit_pct,
        "uncached_input_pct": uncached_in_pct,
        "estimated_spend_usd": spend_usd,
        "estimated_wbc_savable_usd": est_savable_usd,
        "exact_cost_reported": has_explicit_cost,
        "top_models": top_models,
        "warnings": errors,
    }


def reconcile_cloud_csv_sources(cloud_sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Prevent double-counting USD when both an Anthropic Console Cost CSV (`exact_cost_reported=True`)
    and a token-only Usage CSV (`exact_cost_reported=False`, `total_tokens > 0`) are imported together.
    """
    exact_csvs = [
        s
        for s in cloud_sources
        if s.get("ok") and s.get("source") == "billing_csv" and s.get("exact_cost_reported")
    ]
    if not exact_csvs:
        return [dict(s) for s in cloud_sources]

    cost_label = _sanitize_terminal_text(exact_csvs[0].get("label", "cost CSV"))
    reconciled: list[dict[str, Any]] = []
    for s in cloud_sources:
        item = dict(s)
        if (
            item.get("ok")
            and item.get("source") == "billing_csv"
            and not item.get("exact_cost_reported")
            and int(item.get("total_tokens", 0)) > 0
        ):
            item["modeled_spend_usd"] = float(item.get("estimated_spend_usd", 0.0))
            item["estimated_spend_usd"] = 0.0
            item["estimated_wbc_savable_usd"] = 0.0
            item["cost_covered_by"] = cost_label
        reconciled.append(item)
    return reconciled


def format_cloud_audit_section(cloud_sources: list[dict[str, Any]]) -> str:
    """Render opt-in cloud usage, CSI saturation & spend lines for `body audit` terminal output."""
    if not cloud_sources:
        return ""
    normalized_sources = reconcile_cloud_csv_sources(cloud_sources)
    lines = [
        "",
        "☁️  Cloud & Anthropic Console Audit (Opt-In):",
    ]
    for src in normalized_sources:
        lbl = _sanitize_terminal_text(src.get("label", src.get("source", "cloud")))
        if not src.get("ok"):
            err_clean = _sanitize_terminal_text(src.get("error", "unknown error"))
            lines.append(f"  • {lbl}: [SKIPPED] {err_clean}")
            continue
        tot_tok = int(src.get("total_tokens", 0))
        usd = float(src.get("estimated_spend_usd", 0.0))
        sav_usd = float(src.get("estimated_wbc_savable_usd", 0.0))
        extra = ""
        if "conversations" in src:
            extra = f" | {int(src['conversations']):,} convs, {int(src.get('messages', 0)):,} msgs"
        elif "rows" in src:
            extra = f" | {int(src['rows']):,} rows"
        cost_tag = "exact" if src.get("exact_cost_reported") else "est."
        if src.get("cost_covered_by"):
            lines.append(
                f"  • {lbl}: {tot_tok:,} tokens (USD counted in {src['cost_covered_by']}){extra}"
            )
        elif tot_tok == 0 and src.get("exact_cost_reported"):
            lines.append(f"  • {lbl}: exact ${usd:,.2f} billed{extra}")
        else:
            lines.append(f"  • {lbl}: {tot_tok:,} tokens ({cost_tag} ${usd:,.2f}){extra}")
        if src.get("source") == "claude_export_json" and int(src.get("conversations", 0)) > 0:
            bloat_pct = float(src.get("avoidable_bloat_pct", 0.0))
            q_mult = float(src.get("quota_stretch_multiple", 1.0))
            red_n = int(src.get("csi_red_threads", 0))
            yel_n = int(src.get("csi_yellow_threads", 0))
            mar_n = int(src.get("marathon_threads", 0))
            lines.append(
                f"    ├─ Context Bloat & Quota: {bloat_pct:.1f}% avoidable re-reads • ~{q_mult:.2f}x Pro quota stretch (est. save ${sav_usd:,.2f})"
            )
            lines.append(
                f"    └─ CSI Health Breakdown:  {red_n} RED (CSI >= 1.0) • {yel_n} YELLOW (CSI >= 0.7) • {mar_n} marathons (25+ turns)"
            )
            for idx, tc in enumerate(src.get("top_bloated_conversations", [])[:3], start=1):
                t_lbl = f' "{tc["title"]}"' if tc.get("title") else ""
                lines.append(
                    f"       {idx}. [{tc['short_id']}] CSI {tc['csi']:.2f} ({tc['health_tier']}) • {tc['steps']} msgs • {tc['bloat_trigger']}{t_lbl}"
                )
        elif src.get("source") in ("billing_csv", "anthropic_admin_api"):
            sub_lines: list[str] = []
            sav_note = f" • est. WBC save ~${sav_usd:,.2f}" if sav_usd > 0 else ""
            if tot_tok > 0 and "cache_hit_rate_pct" in src:
                ch_pct = float(src.get("cache_hit_rate_pct", 0.0))
                unc_pct = float(src.get("uncached_input_pct", max(0.0, 100.0 - ch_pct)))
                unc_note = f" ({unc_pct:.1f}% uncached input)" if "uncached_input_pct" in src else ""
                sub_lines.append(
                    f"Console Cache Efficiency: {ch_pct:.1f}% cached input hit rate{unc_note}{sav_note}"
                )
            elif sav_usd > 0:
                sub_lines.append(f"Console Spend Opportunity: est. WBC save ~${sav_usd:,.2f}")

            top_models = src.get("top_models") or []
            if top_models:
                m_parts = []
                for tm in top_models[:3]:
                    m_name = _sanitize_terminal_text(tm.get("model", "unknown"))
                    m_usd = float(tm.get("spend_usd", 0.0))
                    m_sh = float(tm.get("share_pct", 0.0))
                    if src.get("cost_covered_by"):
                        m_parts.append(f"{m_name} ({m_sh:.1f}% tok, {float(tm.get('uncached_input_pct', 0.0)):.0f}% uncached)")
                    else:
                        m_parts.append(f"{m_name} (${m_usd:,.2f}, {m_sh:.1f}%)")
                sub_lines.append(f"Top Models: {' • '.join(m_parts)}")

            top_keys = src.get("top_keys") or []
            top_ws = src.get("top_workspaces") or []
            if top_keys:
                k_parts = []
                for tk in top_keys[:3]:
                    k_name = _sanitize_api_key_label(tk.get("api_key", "key"))
                    k_usd = float(tk.get("spend_usd", 0.0))
                    k_sh = float(tk.get("share_pct", 0.0))
                    if src.get("cost_covered_by"):
                        k_parts.append(f"{k_name} ({k_sh:.1f}% tok)")
                    else:
                        k_parts.append(f"{k_name} (${k_usd:,.2f}, {k_sh:.1f}%)")
                sub_lines.append(f"Top API Keys: {' • '.join(k_parts)}")
            elif top_ws:
                w_parts = [
                    f"{_sanitize_terminal_text(tw.get('workspace', 'default'))} (${float(tw.get('spend_usd', 0.0)):,.2f}, {float(tw.get('share_pct', 0.0)):.1f}%)"
                    for tw in top_ws[:3]
                ]
                sub_lines.append(f"Top Workspaces: {' • '.join(w_parts)}")

            for s_idx, s_txt in enumerate(sub_lines):
                prefix = "    └─ " if s_idx == len(sub_lines) - 1 else "    ├─ "
                lines.append(f"{prefix}{s_txt}")
    return "\n".join(lines)


def _parse_edge_receipt_timestamp(raw_ts: Any) -> float | None:
    """Parse an edge receipt `ts` (ISO-8601 string, epoch seconds, or epoch ms) into epoch seconds."""
    if raw_ts is None or isinstance(raw_ts, bool):
        return None
    if isinstance(raw_ts, (int, float)):
        val = float(raw_ts)
        return val / 1000.0 if val > 1e12 else val
    if isinstance(raw_ts, str):
        s = raw_ts.strip()
        if not s:
            return None
        try:
            val = float(s)
            return val / 1000.0 if val > 1e12 else val
        except ValueError:
            pass
        try:
            parsed = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=dt.timezone.utc)
            return parsed.timestamp()
        except ValueError:
            return None
    return None


def sync_edge_proxy_receipts(
    license_key: str,
    *,
    edge_base_url: str = "https://gateway.wholebodycompute.com",
    db_path: Path | str | None = None,
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """
    Pull numeric usage receipts from `gateway.wholebodycompute.com/v1/receipts/pull`,
    record them into local `proxy_finops_ledger`, and acknowledge deletion via `/v1/receipts/ack`.
    """
    key = (license_key or "").strip()
    if not key:
        return {"ok": False, "error": "missing_license_key", "synced": 0}

    base = edge_base_url.rstrip("/")
    pull_req = urllib.request.Request(
        f"{base}/v1/receipts/pull",
        headers={"x-wbc-license": key, "Accept": "application/json"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(pull_req, timeout=timeout_s) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"pull_failed: {exc}", "synced": 0}

    receipts = payload.get("receipts") or []
    if not isinstance(receipts, list) or not receipts:
        return {"ok": True, "synced": 0, "deleted": 0}

    from whole_body_compute.finops.shield import record_proxy_call
    from whole_body_compute.proxy.pricing import compute_proxy_call_cost

    synced_ids: list[str] = []
    for rec in receipts:
        if not isinstance(rec, dict):
            continue
        model = str(rec.get("model") or "claude-sonnet-4-5")
        u_in = int(rec.get("uncached_in") or 0)
        cw = int(rec.get("cache_write") or 0)
        cr = int(rec.get("cache_read") or 0)
        out = int(rec.get("out_tok") or 0)
        cost = compute_proxy_call_cost(
            model,
            uncached_input_tokens=u_in,
            cache_write_tokens=cw,
            cache_read_tokens=cr,
            output_tokens=out,
        )
        ok = record_proxy_call(
            db_path=db_path,
            client_slug=str(rec.get("client_slug") or "untagged"),
            provider="edge",
            requested_model=model,
            routed_model=model,
            route_mode="edge_cache",
            cache_breakpoints_injected=1 if (cw > 0 or cr > 0) else 0,
            uncached_input_tokens=u_in,
            cache_write_tokens=cw,
            cache_read_tokens=cr,
            output_tokens=out,
            baseline_usd=cost.baseline_uncached_usd,
            actual_usd=cost.actual_billed_usd,
            net_usd_saved=float(rec.get("saved_usd") if rec.get("saved_usd") is not None else cost.net_usd_saved),
            equivalent_input_tokens_saved=cost.equivalent_input_tokens_saved,
            timestamp=_parse_edge_receipt_timestamp(rec.get("ts")),
        )
        if ok and rec.get("id"):
            synced_ids.append(str(rec["id"]))

    deleted = 0
    if synced_ids:
        ack_req = urllib.request.Request(
            f"{base}/v1/receipts/ack",
            data=json.dumps({"receipt_ids": synced_ids}).encode("utf-8"),
            headers={
                "x-wbc-license": key,
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(ack_req, timeout=timeout_s) as ack_resp:
                ack_data = json.loads(ack_resp.read().decode("utf-8", errors="replace"))
                deleted = int(ack_data.get("deleted") or len(synced_ids))
        except Exception:  # noqa: BLE001, S110
            pass

    return {"ok": True, "synced": len(synced_ids), "deleted": deleted}


def format_proxy_client_receipt(
    summary: dict[str, Any],
    *,
    clients_cfg: dict[str, dict[str, Any]] | None = None,
    markdown: bool = False,
) -> str:
    """Render per-client FinOps Proxy cost, savings, and retainer margin breakdown."""
    clients = summary.get("clients") or []
    cfg_map = clients_cfg or {}
    if markdown:
        lines = [
            f"### FinOps API Proxy - Per-Client Receipt (`{summary.get('window', 'all')}`)",
            "",
            "| Client | Calls | Baseline USD | Actual USD | Net Saved | Retainer Margin |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for c in clients:
            slug = str(c.get("client_slug", "untagged"))
            retainer = float((cfg_map.get(slug) or {}).get("monthly_retainer_usd") or 0.0)
            margin_s = (
                f"{((retainer - float(c.get('actual_usd', 0.0))) / retainer) * 100.0:.1f}%"
                if retainer > 0.0
                else " - "
            )
            lines.append(
                f"| `{slug}` | {int(c.get('calls', 0)):,} | ${float(c.get('baseline_usd', 0.0)):,.4f} | "
                f"${float(c.get('actual_usd', 0.0)):,.4f} | ${float(c.get('net_usd_saved', 0.0)):,.4f} | {margin_s} |"
            )
        return "\n".join(lines)

    lines = [
        "",
        f"💸 FinOps API Proxy - Per-Client Receipt ({summary.get('window', 'all')}):",
        f"   Calls: {int(summary.get('total_calls', 0)):,} ({int(summary.get('cached_calls', 0)):,} cached) • "  # noqa: ISC004
        f"Actual: ${float(summary.get('actual_usd', 0.0)):,.4f} • Saved: ${float(summary.get('net_usd_saved', 0.0)):,.4f}",
    ]
    for c in clients:
        slug = str(c.get("client_slug", "untagged"))
        retainer = float((cfg_map.get(slug) or {}).get("monthly_retainer_usd") or 0.0)
        margin_note = (
            f" • Margin {((retainer - float(c.get('actual_usd', 0.0))) / retainer) * 100.0:.1f}%"
            if retainer > 0.0
            else ""
        )
        lines.append(
            f"   • {slug:<18} {int(c.get('calls', 0)):>4} calls | "
            f"${float(c.get('actual_usd', 0.0)):>7.4f} billed | "
            f"${float(c.get('net_usd_saved', 0.0)):>7.4f} saved{margin_note}"
        )
    if float(summary.get("missed_usd_community_cap", 0.0)) > 0.0:
        lines.append(
            f"   ⚠️ Community cap missed savings: ${float(summary['missed_usd_community_cap']):,.4f} (upgrade to Pro for unlimited caching)"
        )
    return "\n".join(lines)
