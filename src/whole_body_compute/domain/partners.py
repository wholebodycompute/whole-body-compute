"""Whole Body Compute (`body partners`) - Partner Share Card & Monthly Payout CLI.

100% Python-stdlib, clean-room Open-Core module supporting:
1. Everyday users sharing WBC referral links (`--set-slug`, `--open`, share card).
2. Founder 1-command monthly batch payout exports (`--payouts --format [table|json|paypal|wise]`)
   and settlement (`--mark-paid --batch-id ... --set-w9 ...`).
"""

from __future__ import annotations

import csv
import http.client
import io
import json
import os
import re
import secrets
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from whole_body_compute.core.env import (
    wbc_data_dir,
    wbc_is_headless,
    wbc_is_testing,
    wbc_path_env,
    wbc_str_env,
)

DEFAULT_PARTNERS_API_URL = "https://wholebodycompute.com/api/partners"
PARTNER_SITE_URL = "https://wholebodycompute.com/partners"
OFFER_HEADLINE = "Give 1 Month Pro Free + 20% Off Year 1 • Earn 25% on Pro & Team for 12 Months"

PAYPAL_CSV_HEADER = ["Recipient Email", "Amount", "Currency", "Customer ID", "Note"]
WISE_CSV_HEADER = [
    "recipientEmail",
    "amount",
    "sourceCurrency",
    "targetCurrency",
    "paymentReference",
    "name",
]

_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,31}$")

RESERVED_SLUGS: frozenset[str] = frozenset(
    {
        "admin",
        "api",
        "audit",
        "begin",
        "blog",
        "buy",
        "calculator",
        "checkout",
        "dashboard",
        "dmg",
        "docs",
        "download",
        "enterprise",
        "feedback",
        "gimme",
        "guide",
        "hal",
        "hub",
        "hud",
        "install",
        "license",
        "login",
        "open-core",
        "org",
        "partners",
        "patents",
        "polar",
        "pricing",
        "pro",
        "register",
        "repo",
        "roi",
        "security",
        "sh",
        "signup",
        "support",
        "team",
        "telemetry",
        "tips",
        "v1",
        "voicefi",
        "webhooks",
        "welcome",
        "www",
    }
)


def _is_headless_or_testing() -> bool:
    return wbc_is_headless() or wbc_is_testing(include_pytest=True)


def get_partner_profile_path() -> Path:
    """Return path to `~/.whole_body_compute/partner_profile.json` (respecting overrides)."""
    explicit = wbc_path_env("WBC_PARTNER_PROFILE_PATH")
    if explicit is not None:
        return explicit
    return wbc_data_dir() / "partner_profile.json"


def normalize_slug(slug: str) -> str:
    """Normalize and validate a partner handle slug."""
    cleaned = (slug or "").strip().lower().lstrip("@/")
    if not cleaned or not _SLUG_RE.match(cleaned):
        raise ValueError(
            "Invalid partner slug. Use 2-32 lowercase alphanumeric, '-' or '_' characters "
            "(starting with a letter or digit)."
        )
    if cleaned in RESERVED_SLUGS:
        raise ValueError(f"Reserved partner slug: '{cleaned}'. Choose a different handle.")
    return cleaned


def build_partner_links(slug: str) -> dict[str, str]:
    """Construct canonical referral, live-audit, and DMG links for a partner slug."""
    clean = normalize_slug(slug)
    return {
        "slug": clean,
        "referral_url": f"https://wholebodycompute.com/r/{clean}",
        "audit_url": f"https://wholebodycompute.com/audit/{clean}",
        "audit_command": f"curl -sSL https://wholebodycompute.com/audit/{clean} | python3",
        "dmg_url": f"https://wholebodycompute.com/dmg/{clean}",
        "partners_url": PARTNER_SITE_URL,
    }


def load_partner_profile(path: Path | None = None) -> dict[str, Any]:
    """Load saved partner handle/links from `~/.whole_body_compute/partner_profile.json`."""
    target = path or get_partner_profile_path()
    if not target.is_file():
        return {}
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    slug_raw = raw.get("slug")
    if isinstance(slug_raw, str) and slug_raw.strip():
        try:
            links = build_partner_links(slug_raw)
            merged = dict(raw)
            merged.update(links)
            return merged
        except ValueError:
            pass
    return raw


def _atomic_write_private(path: Path, content: str) -> None:
    """Atomically write text to `path` with `0600` permissions via a sibling temp file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.parent / f".{target.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(tmp_path, flags, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, target)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def save_partner_profile(slug: str, path: Path | None = None) -> dict[str, Any]:
    """Validate and save partner slug/links with `0600` file permissions."""
    links = build_partner_links(slug)
    target = path or get_partner_profile_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(target.parent, 0o700)
    except OSError:
        pass

    existing = load_partner_profile(target)
    payload: dict[str, Any] = {
        **existing,
        **links,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_write_private(target, json.dumps(payload, indent=2) + "\n")
    return payload


def open_partner_portal(slug: str | None = None) -> dict[str, Any]:
    """Open the WBC Partners portal (or referral link) unless headless/testing guards are active."""
    url = PARTNER_SITE_URL
    if slug:
        try:
            clean = normalize_slug(slug)
            url = f"{PARTNER_SITE_URL}?slug={urllib.parse.quote(clean)}"
        except ValueError:
            url = PARTNER_SITE_URL
    if _is_headless_or_testing():
        return {"opened": False, "url": url, "reason": "headless_or_testing"}
    opened = bool(webbrowser.open(url))
    return {"opened": opened, "url": url}


def format_partner_share_card(
    slug: str | None = None,
    profile: dict[str, Any] | None = None,
) -> str:
    """Format a crisp terminal share card for everyday users and creators."""
    resolved_profile = profile if profile is not None else load_partner_profile()
    active_slug: str | None = None
    if slug:
        active_slug = normalize_slug(slug)
    elif isinstance(resolved_profile.get("slug"), str) and resolved_profile.get("slug", "").strip():
        try:
            active_slug = normalize_slug(str(resolved_profile["slug"]))
        except ValueError:
            active_slug = None

    border = "-" * 78
    lines: list[str] = [
        border,
        "Whole Body Compute Partner Program",
        OFFER_HEADLINE,
        border,
        "  Audience Offer : 30-day Pro/Team free trial + 20% off Year 1",
        "                   ($23.20/mo Pro vs $29/mo | $63.20/seat/mo Team vs $79/seat/mo)",
        "  Your Rev-Share : 25% of net collected Pro & Team payments for 12 months",
        "                   ($5.80/mo Pro = $69.60/yr | $15.80/seat/mo Team = $948/yr for 5 seats)",
        "  Payout Rules   : 60-day cookie | 30-day refund hold | $25 min Wise/PayPal",
        "",
    ]

    if active_slug:
        links = build_partner_links(active_slug)
        lines.extend(
            [
                f"  Partner Handle : @{links['slug']}",
                f"  Share URL      : {links['referral_url']}",
                f"  1-Sec Audit    : {links['audit_command']}",
                f"  Direct DMG     : {links['dmg_url']}",
                "",
                "  Update handle  : body partners --set-slug <handle>",
            ]
        )
    else:
        lines.extend(
            [
                "  No local partner handle saved yet.",
                f"  Claim in 10s   : {PARTNER_SITE_URL}  (or run `body partners --open`)",
                "  Save locally   : body partners --set-slug <your-handle>",
            ]
        )

    lines.append(border)
    return "\n".join(lines)


def _to_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _sanitize_csv_cell(value: Any) -> str:
    text = "" if value is None else str(value)
    if text and text[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + text
    return text


def _normalize_payout_row(item: dict[str, Any]) -> dict[str, Any]:
    slug = str(item.get("slug") or item.get("handle") or item.get("partner_slug") or "").strip()
    name = str(item.get("name") or item.get("display_name") or slug).strip()
    email = str(
        item.get("payout_email") or item.get("recipient_email") or item.get("email") or ""
    ).strip()
    stats = item.get("stats") if isinstance(item.get("stats"), dict) else {}

    amount_usd = _to_float(item.get("amount_usd"), default=-1.0)
    if amount_usd < 0:
        amount_usd = _to_float(item.get("payable_usd"), default=-1.0)
    if amount_usd < 0:
        amount_usd = _to_float(item.get("amount"), default=-1.0)
    for cents_val in (
        item.get("amount_cents"),
        item.get("cleared_payable_cents"),
        stats.get("cleared_payable_cents"),
    ):
        if amount_usd < 0 and cents_val is not None:
            amount_usd = round(_to_float(cents_val, 0.0) / 100.0, 2)
    if amount_usd < 0:
        amount_usd = 0.0

    currency = str(item.get("currency") or "USD").strip().upper() or "USD"
    payout_method = str(
        item.get("payout_method") or item.get("payout_mode") or item.get("method") or "wise"
    ).strip().lower()
    customer_id = str(item.get("customer_id") or slug or email).strip()
    ytd_raw = item.get("ytd_paid_usd")
    if ytd_raw is None:
        ytd_raw = item.get("ytd_usd")
    if ytd_raw is not None:
        ytd_paid_usd = _to_float(ytd_raw, 0.0)
    elif item.get("ytd_cash_cents") is not None:
        ytd_paid_usd = round(_to_float(item.get("ytd_cash_cents"), 0.0) / 100.0, 2)
    else:
        ytd_paid_usd = 0.0

    normalized = dict(item)
    normalized.update(
        {
            "slug": slug,
            "name": name,
            "email": email,
            "payout_email": email,
            "amount_usd": round(amount_usd, 2),
            "currency": currency,
            "payout_method": payout_method,
            "customer_id": customer_id,
            "ytd_paid_usd": round(ytd_paid_usd, 2),
        }
    )
    return normalized


def _normalize_payouts_payload(raw: Any) -> dict[str, Any]:
    if isinstance(raw, list):
        raw_dict: dict[str, Any] = {"payouts": raw}
    elif isinstance(raw, dict):
        raw_dict = dict(raw)
    else:
        raise TypeError("Invalid payouts payload: expected JSON object or list.")

    has_buckets = any(
        isinstance(raw_dict.get(key), list) for key in ("cash_payable", "w9_held")
    )

    if has_buckets:
        cash_payable = [
            _normalize_payout_row(r)
            for r in (raw_dict.get("cash_payable") or [])
            if isinstance(r, dict)
        ]
        w9_held = [
            _normalize_payout_row(r)
            for r in (raw_dict.get("w9_held") or [])
            if isinstance(r, dict)
        ]
        pending_hold = [
            _normalize_payout_row(r)
            for r in (raw_dict.get("pending_hold") or [])
            if isinstance(r, dict)
        ]
    else:
        cash_payable = []
        w9_held = []
        pending_hold = []
        source_items = (
            raw_dict.get("payouts")
            or raw_dict.get("partners")
            or raw_dict.get("items")
            or raw_dict.get("rows")
            or []
        )
        for entry in source_items:
            if not isinstance(entry, dict):
                continue
            row = _normalize_payout_row(entry)
            bucket = str(entry.get("bucket") or entry.get("status") or "").strip().lower()
            w9_needed = bool(entry.get("w9_required")) and not bool(entry.get("w9_on_file"))
            if bucket in ("w9_held", "w9_hold") or w9_needed:
                w9_held.append(row)
            elif bucket in ("pending_hold", "hold", "below_minimum"):
                pending_hold.append(row)
            elif bucket in ("cash_payable", "payable", "ready", "") and row["amount_usd"] >= 25.0:
                cash_payable.append(row)
            else:
                pending_hold.append(row)

    batch_id = str(raw_dict.get("batch_id") or datetime.now(timezone.utc).strftime("%Y-%m")).strip()
    summary = raw_dict.get("summary")
    if not isinstance(summary, dict):
        summary = {}
    computed_totals = {
        "cash_payable_count": len(cash_payable),
        "cash_payable_usd": round(sum(r["amount_usd"] for r in cash_payable), 2),
        "w9_held_count": len(w9_held),
        "w9_held_usd": round(sum(r["amount_usd"] for r in w9_held), 2),
        "pending_hold_count": len(pending_hold),
    }
    summary = {
        **summary,
        **computed_totals,
    }

    return {
        "status": "ok",
        "batch_id": batch_id,
        "generated_at": raw_dict.get("generated_at") or datetime.now(timezone.utc).isoformat(),
        "cash_payable": cash_payable,
        "w9_held": w9_held,
        "pending_hold": pending_hold,
        "summary": summary,
    }


def _validate_api_url(url: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    scheme = parsed.scheme.lower()
    hostname = (parsed.hostname or "").lower()
    if scheme == "https":
        if not parsed.netloc:
            raise ValueError(f"Invalid Partners API URL (missing host): {url!r}")
        return url
    if scheme == "http" and hostname in ("localhost", "127.0.0.1", "::1"):
        return url
    raise ValueError(
        f"Unsupported or insecure Partners API URL ({url!r}). "
        "Use https:// (or http:// only for localhost, 127.0.0.1, or [::1])."
    )


def _resolve_api_url(api_url: str | None) -> str:
    resolved = (api_url or wbc_str_env("WBC_PARTNERS_API_URL", DEFAULT_PARTNERS_API_URL)).strip()
    return _validate_api_url(resolved)


def _resolve_admin_token(admin_token: str | None) -> str:
    token = (admin_token or wbc_str_env("WBC_PARTNERS_ADMIN_TOKEN")).strip()
    if not token:
        raise ValueError(
            "Missing partners admin token. Set WBC_PARTNERS_ADMIN_TOKEN or pass --admin-token."
        )
    return token


def fetch_admin_payouts(
    api_url: str | None = None,
    admin_token: str | None = None,
    from_json: str | Path | None = None,
    timeout: float = 20.0,
) -> dict[str, Any]:
    """Fetch monthly partner payout buckets from `/api/partners` or a local JSON snapshot."""
    if from_json is not None:
        snap_path = Path(from_json).expanduser()
        if not snap_path.is_file():
            raise FileNotFoundError(f"Payout snapshot JSON not found: {snap_path}")
        raw = json.loads(snap_path.read_text(encoding="utf-8"))
        return _normalize_payouts_payload(raw)

    base_url = _resolve_api_url(api_url)
    token = _resolve_admin_token(admin_token)

    parsed = urllib.parse.urlsplit(base_url)
    query = dict(urllib.parse.parse_qsl(parsed.query, keep_blank_values=True))
    query.update({"action": "admin_payouts", "format": "json"})
    url = urllib.parse.urlunsplit(
        (parsed.scheme, parsed.netloc, parsed.path, urllib.parse.urlencode(query), parsed.fragment)
    )

    req = urllib.request.Request(
        url,
        method="GET",
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
            "User-Agent": "whole-body-compute-cli/1.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500] if exc.fp else str(exc)[:500]
        raise RuntimeError(f"Partners API HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Failed to reach Partners API ({url}): {exc.reason}") from exc
    except (TimeoutError, http.client.HTTPException) as exc:
        raise RuntimeError(f"Partners API request failed ({url}): {exc}") from exc

    try:
        raw = json.loads(body)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid JSON response from Partners API ({url}): {exc}") from exc
    return _normalize_payouts_payload(raw)


def render_paypal_mass_payout_csv(
    payouts_data: dict[str, Any],
    batch_id: str | None = None,
) -> str:
    """Render PayPal Mass Payouts CSV (`Recipient Email,Amount,Currency,Customer ID,Note`)."""
    normalized = _normalize_payouts_payload(payouts_data)
    effective_batch = batch_id or normalized.get("batch_id") or ""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(PAYPAL_CSV_HEADER)

    for row in normalized["cash_payable"]:
        if row.get("payout_method") != "paypal":
            continue
        slug = row["slug"] or row["customer_id"]
        note = row.get("note") or (
            f"Whole Body Compute Partner Rev-Share ({slug})"
            + (f" [{effective_batch}]" if effective_batch else "")
        )
        writer.writerow(
            [
                _sanitize_csv_cell(row["email"]),
                f"{row['amount_usd']:.2f}",
                _sanitize_csv_cell(row["currency"] or "USD"),
                _sanitize_csv_cell(row["customer_id"] or slug),
                _sanitize_csv_cell(note),
            ]
        )
    return buf.getvalue()


def render_wise_batch_csv(
    payouts_data: dict[str, Any],
    batch_id: str | None = None,
) -> str:
    """Render Wise Business Batch CSV (`recipientEmail,amount,sourceCurrency,targetCurrency,paymentReference,name`)."""
    normalized = _normalize_payouts_payload(payouts_data)
    effective_batch = batch_id or normalized.get("batch_id") or ""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(WISE_CSV_HEADER)

    for row in normalized["cash_payable"]:
        if row.get("payout_method") != "wise":
            continue
        slug = row["slug"] or row["customer_id"]
        ref = row.get("payment_reference") or (
            f"WBC-{effective_batch}-{slug}" if effective_batch else f"WBC-{slug}"
        )
        writer.writerow(
            [
                _sanitize_csv_cell(row["email"]),
                f"{row['amount_usd']:.2f}",
                "USD",
                _sanitize_csv_cell(row["currency"] or "USD"),
                _sanitize_csv_cell(ref),
                _sanitize_csv_cell(row["name"] or slug),
            ]
        )
    return buf.getvalue()


def format_admin_payouts_table(payouts_data: dict[str, Any]) -> str:
    """Format a terminal summary table for `cash_payable` and `w9_held`."""
    normalized = _normalize_payouts_payload(payouts_data)
    summary = normalized["summary"]
    batch_id = normalized["batch_id"]
    cash_rows = normalized["cash_payable"]
    w9_rows = normalized["w9_held"]

    border = "-" * 78
    lines: list[str] = [
        border,
        f"WBC Partner Payouts Batch: {batch_id}",
        border,
        (
            f"  cash_payable (>= $25, 30d cleared) : {len(cash_rows)} partner(s) | "
            f"${summary['cash_payable_usd']:,.2f}"
        ),
        (
            f"  w9_held      (>= $600/yr US W-9)   : {len(w9_rows)} partner(s) | "
            f"${summary['w9_held_usd']:,.2f}"
        ),
    ]

    if cash_rows:
        lines.extend(["", "  [cash_payable]"])
        for row in cash_rows:
            lines.append(
                f"    - {row['slug']:<18} ${row['amount_usd']:>8.2f} {row['currency']:<3} "
                f"({row['payout_method']:<6}) -> {row['email']}"
            )

    if w9_rows:
        lines.extend(["", "  [w9_held - collect W-9 before releasing cash]"])
        for row in w9_rows:
            lines.append(
                f"    - {row['slug']:<18} ${row['amount_usd']:>8.2f} held (YTD ${row['ytd_paid_usd']:,.2f}) "
                f"-> {row['email']}"
            )

    lines.extend(
        [
            "",
            f"  Next: body partners --payouts --format wise --out payouts-{batch_id}.csv",
            f"        body partners --mark-paid --batch-id {batch_id}",
            border,
        ]
    )
    return "\n".join(lines)


def mark_admin_payouts_paid(
    slugs: list[str] | None = None,
    batch_id: str | None = None,
    set_w9: str | None = None,
    api_url: str | None = None,
    admin_token: str | None = None,
    timeout: float = 20.0,
    settle: bool | None = None,
) -> dict[str, Any]:
    """Settle a monthly payout batch via `POST /api/partners` (`action: admin_mark_paid`)."""
    base_url = _resolve_api_url(api_url)
    token = _resolve_admin_token(admin_token)

    payload: dict[str, Any] = {"action": "admin_mark_paid"}
    if slugs:
        payload["slugs"] = [normalize_slug(s) for s in slugs]
    if batch_id:
        payload["batch_id"] = batch_id.strip()
    if set_w9:
        payload["set_w9_slug"] = normalize_slug(set_w9)
    if settle is not None:
        payload["settle"] = bool(settle)

    data_bytes = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        base_url,
        data=data_bytes,
        method="POST",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "whole-body-compute-cli/1.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500] if exc.fp else str(exc)[:500]
        raise RuntimeError(f"Partners API HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Failed to reach Partners API ({base_url}): {exc.reason}") from exc
    except (TimeoutError, http.client.HTTPException) as exc:
        raise RuntimeError(f"Partners API request failed ({base_url}): {exc}") from exc

    try:
        parsed = json.loads(body) if body.strip() else {"status": "ok"}
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid JSON response from Partners API ({base_url}): {exc}") from exc
    if isinstance(parsed, dict):
        return parsed
    return {"status": "ok", "response": parsed}
