"""Deterministic <5ms zero-LLM Registry Sync & Auto-Archive for `.agents/` docs."""

from __future__ import annotations

import os
import re
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

_H2_RE = re.compile(r"^##[ \t]+(.+)$", re.MULTILINE)
_H3_RE = re.compile(r"^###[ \t]+(.+?)[ \t]*$", re.MULTILINE)
_H4_RE = re.compile(r"^####[ \t]+(.+)$", re.MULTILINE)
_STATUS_RE = re.compile(r"^-[ \t]+\*\*Current Status\*\*[ \t]*:[ \t]*(.+)$", re.MULTILINE)
_COMPLETE_STATUS_RE = re.compile(r"^(?:COMPLETED\b|COMPLETE(?:\s*$|\s*[(:&•—–-]))")
_PIPELINE_STATE_BLOCK_RE = re.compile(
    r"(?:<!--[^>]*pipeline-state[^>]*-->\s*)?```yaml[ \t]+pipeline-state[ \t]*\n.*?```",
    re.DOTALL,
)
_DOC_STATE_RE = re.compile(r"```yaml[ \t]+doc-state[ \t]*\n(.*?)```", re.DOTALL)
_ROADMAP_ID_RE = re.compile(r"^###[ \t]+`?([A-Za-z0-9._-]+)`?\.[ \t]", re.MULTILINE)
_DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")
_REF_RE = re.compile(r"\b(main@[0-9a-f]{7,12}|v\d+\.\d+\.\d+)\b")
_RM_RES = (re.compile(r"\[roadmap:[ \t]*([^\]]+)\]", re.IGNORECASE), re.compile(r"^(?:-[ \t]+\*\*)?roadmap_ids(?:\*\*)?[ \t]*:[ \t]*\[([^\]]*)\]", re.MULTILINE))
_LR_RES = (re.compile(r"\[launch:[ \t]*([^\]]+)\]", re.IGNORECASE), re.compile(r"^(?:-[ \t]+\*\*)?launch_ids(?:\*\*)?[ \t]*:[ \t]*\[([^\]]*)\]", re.MULTILINE))
_COUNT_RE = re.compile(r"^(completed_milestones_count:[ \t]*)(\d+)", re.MULTILINE)
_CHECKBOX_RE = re.compile(r"(?m)^([ \t]*(?:[-*]|\d+\.))[ \t]+\[[ xX]\][ \t]+")
_SHIPPED_CMDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("body connect", ("integrations/pilot_agents_connect.py", "cli/commands/connect_hygiene.py")),
    ("body skills vault", ("skills_vault.py", "domain/skills_vault.py")),
    ("body proxy", ("proxy/server.py",)),
    ("body lower", ("lower.py", "domain/lower.py")),
    ("body doctor --export", ("onboarding/doctor.py", "cli/commands/connect_hygiene.py")),
    ("body hygiene --fix", ("finops/hygiene_audit.py",)),
)


def _atomic_write_text(path: Path, content: str) -> None:
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError(f"Refusing to write through symlink: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = (path.stat().st_mode & 0o777) if path.exists() else 0o644
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        os.chmod(fd, mode)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
        if path.is_symlink():
            raise ValueError(f"Refusing to replace symlink target: {path}")
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _extract_ids(text: str, patterns: tuple[re.Pattern[str], ...]) -> list[str]:
    return list(dict.fromkeys(
        tok for rx in patterns for m in rx.finditer(text)
        for tok in (p.strip().strip("\"'`") for p in m.group(1).split(",")) if tok
    ))


def parse_pipeline_sections(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Split ACTIVE_PIPELINES.md into `(preamble, parsed_sections)`."""
    matches = list(_H3_RE.finditer(text or ""))
    if not matches:
        return text or "", []
    preamble, sections = text[: matches[0].start()].rstrip(), []
    for i, m in enumerate(matches):
        block = re.sub(r"\n+---[ \t]*\n*$", "", text[m.start() : (matches[i + 1].start() if i + 1 < len(matches) else len(text))].strip())
        heading, st_m = m.group(1).strip(), _STATUS_RE.search(block)
        status = st_m.group(1).strip().strip("`") if st_m else ""
        date_m, ref_m = _DATE_RE.search(heading) or _DATE_RE.search(status), _REF_RE.search(heading) or _REF_RE.search(status)
        sections.append({"heading": heading, "raw": block, "status": status, "is_completed": bool(_COMPLETE_STATUS_RE.match(status.upper())), "date": date_m.group(1) if date_m else "", "ref": ref_m.group(1) if ref_m else "", "roadmap_ids": _extract_ids(block, _RM_RES), "launch_ids": _extract_ids(block, _LR_RES)})
    return preamble, sections


def _split_h2(text: str) -> list[tuple[str, str]]:
    h2s = list(_H2_RE.finditer(text))
    if not h2s:
        return [("", text)]
    return [("", text[: h2s[0].start()])] + [
        (m.group(1).strip(), text[m.start() : (h2s[i + 1].start() if i + 1 < len(h2s) else len(text))])
        for i, m in enumerate(h2s)
    ]


def _stamp_roadmap(text: str, links: dict[str, tuple[str, str]]) -> tuple[str, list[str], list[str]]:
    if not links:
        return text, [], []
    stamped, moved, shipped, updated = [], [], [], []
    for h2_t, h2_b in _split_h2(text):
        is_hi, h3s = ("High Priority" in h2_t or "Next Up" in h2_t), list(_H3_RE.finditer(h2_b))
        if not h3s:
            updated.append((h2_t, h2_b))
            continue
        out = [h2_b[: h3s[0].start()]]
        for i, m in enumerate(h3s):
            card = h2_b[m.start() : (h3s[i + 1].start() if i + 1 < len(h3s) else len(h2_b))]
            id_m = re.match(r"^([A-Za-z0-9._-]+)\.[ \t]", m.group(1).strip())
            rid = id_m.group(1) if id_m else ""
            if rid in links:
                ref, date_s = links[rid]
                hline, sep, rest = card.partition("\n")
                if "[OK] Shipped" not in hline:
                    hline = f"{hline.rstrip()} *([OK] Shipped {ref} · {date_s})*" if ref else f"{hline.rstrip()} *([OK] Shipped · {date_s})*"
                    stamped.append(rid)
                card = hline + sep + _CHECKBOX_RE.sub(r"\1 ", rest)
                if is_hi:
                    shipped.append(card.strip())
                    moved.append(rid)
                    continue
            out.append(card)
        updated.append((h2_t, "".join(out)))
    if shipped:
        idx_s, joined = next((i for i, (t, _) in enumerate(updated) if "Recently Shipped" in t), None), "\n\n".join(shipped) + "\n\n"
        if idx_s is not None:
            updated[idx_s] = (updated[idx_s][0], updated[idx_s][1].rstrip() + "\n\n" + joined)
        else:
            updated.insert(next((i + 1 for i, (t, _) in enumerate(updated) if "High Priority" in t), len(updated)), ("[OK] Recently Shipped", "## [OK] Recently Shipped\n\n" + joined + "---\n\n"))
    return "".join(b for _, b in updated), stamped, moved


def _stamp_launch_roadmap(text: str, links: dict[str, str]) -> tuple[str, list[str]]:
    h4s = list(_H4_RE.finditer(text))
    if not links or not h4s:
        return text, []
    stamped, parts = [], [text[: h4s[0].start()]]
    for i, m in enumerate(h4s):
        card = text[m.start() : (h4s[i + 1].start() if i + 1 < len(h4s) else len(text))]
        id_m = re.search(r"\*\*ID:\*\*[ \t]*`?([A-Za-z0-9._-]+)`?", card)
        if id_m and id_m.group(1) in links and "Shipped / Benchmarked" not in card:
            lid, dec = id_m.group(1), f"- **Decision:** `[x] Shipped / Benchmarked ({links[id_m.group(1)]})`"
            card = re.sub(r"^- \*\*Decision:\*\*.*$", dec, card, count=1, flags=re.MULTILINE) if re.search(r"^- \*\*Decision:\*\*.*$", card, re.MULTILINE) else (card.rstrip() + "\n" + dec + "\n\n")
            stamped.append(lid)
        parts.append(card)
    return "".join(parts), stamped


def _should_archive(sec: dict[str, Any], cutoff: datetime, lines: int, max_l: int, idx: int, max_r: int) -> bool:
    if not sec["is_completed"]:
        return False
    try:
        if not sec["date"] or datetime.strptime(sec["date"], "%Y-%m-%d").replace(tzinfo=timezone.utc) <= cutoff:
            return True
    except ValueError:
        return True
    return lines > max_l or idx >= max_r


def _hoist_pipeline_state(pre: str, secs: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    """Ensure any fenced `yaml pipeline-state` block stays in preamble and is never archived."""
    has_pre = bool(_PIPELINE_STATE_BLOCK_RE.search(pre))
    hoisted: list[str] = []
    cleaned: list[dict[str, Any]] = []
    for sec in secs:
        raw = sec["raw"]
        m = _PIPELINE_STATE_BLOCK_RE.search(raw)
        if m:
            if not has_pre and not hoisted:
                hoisted.append(m.group(0).strip())
            raw = _PIPELINE_STATE_BLOCK_RE.sub("", raw).rstrip()
            sec = {**sec, "raw": raw}
        cleaned.append(sec)
    if hoisted:
        pre = pre.rstrip() + "\n\n" + "\n\n".join(hoisted) + "\n"
    return pre, cleaned


def _audit_roadmap_and_docs(ad: Path, rm_t: str) -> list[str]:
    """Check ROADMAP.md size/line caps, duplicate IDs, and completed standalone docs."""
    issues: list[str] = []
    if rm_t:
        rm_lines = rm_t.splitlines()
        rm_bytes = len(rm_t.encode("utf-8"))
        if len(rm_lines) > 180 or rm_bytes > 16384:
            issues.append(f"ROADMAP.md exceeds budget ({len(rm_lines)}L, {rm_bytes // 1024} KB; cap 180L / 16 KB)")
        long_lines = sum(1 for ln in rm_lines if len(ln) > 500)
        if long_lines:
            issues.append(f"ROADMAP.md has {long_lines} line(s) >500 chars")
        seen: set[str] = set()
        dups: list[str] = []
        for m in _ROADMAP_ID_RE.finditer(rm_t):
            rid = m.group(1)
            if rid in seen and rid not in dups:
                dups.append(rid)
            seen.add(rid)
        if dups:
            issues.append(f"Duplicate ROADMAP.md IDs: {', '.join(dups)}")
    unarchived_docs: list[str] = []
    for p in sorted(ad.glob("*.md")):
        if p.name in {"ROADMAP.md", "ACTIVE_PIPELINES.md", "PIPELINES_ARCHIVE.md"}:
            continue
        if not ("ROADMAP" in p.name or "PLAN" in p.name):
            continue
        head = p.read_text(encoding="utf-8", errors="ignore")[:1000]
        m = _DOC_STATE_RE.search(head)
        if m and re.search(r"(?m)^status:[ \t]*['\"]?complete['\"]?[ \t]*$", m.group(1), re.IGNORECASE):
            unarchived_docs.append(p.name)
    if unarchived_docs:
        issues.append(f"Completed doc(s) outside .agents/archive/: {', '.join(unarchived_docs)}")
    return issues


def _shard_archive_if_oversized(
    ad: Path, ar_p: Path, *, max_archive_bytes: int = 20_480, dry_run: bool = False
) -> list[str]:
    """Roll PIPELINES_ARCHIVE.md into monthly `.agents/archive/pipelines-YYYY-MM.md` shards."""
    if not ar_p.is_file() or ar_p.stat().st_size <= max_archive_bytes:
        return []
    ar_text = ar_p.read_text(encoding="utf-8")
    _, secs = parse_pipeline_sections(ar_text)
    if not secs:
        return []
    arch_dir = ad / "archive"
    buckets: dict[str, list[dict[str, Any]]] = {}
    for s in secs:
        s_date = s["date"] or ""
        if re.match(r"20\d{2}-\d{2}", s_date):
            ym = s_date[:7]
        else:
            dm = re.search(r"(20\d{2}-\d{2})-\d{2}", s["raw"])
            ym = dm.group(1) if dm else "undated"
        buckets.setdefault(ym, []).append(s)
    written: list[str] = []
    if not dry_run:
        arch_dir.mkdir(parents=True, exist_ok=True)
    # Merge into existing monthly shards
    shard_meta: list[tuple[str, int, float]] = []
    all_yms = sorted(
        set(buckets) | {p.stem.removeprefix("pipelines-") for p in arch_dir.glob("pipelines-*.md")}
        if arch_dir.is_dir() else set(buckets),
        reverse=True,
    )
    for ym in all_yms:
        sp = arch_dir / f"pipelines-{ym}.md"
        existing_secs = parse_pipeline_sections(sp.read_text(encoding="utf-8"))[1] if sp.is_file() else []
        seen_h = {x["heading"].strip().lower() for x in existing_secs}
        new_items = [x for x in buckets.get(ym, []) if x["heading"].strip().lower() not in seen_h]
        merged = new_items + existing_secs
        body = f"# Archived Pipelines - {ym}\n\n" + "\n\n---\n\n".join(x["raw"] for x in merged) + "\n"
        if new_items:
            if not dry_run:
                _atomic_write_text(sp, body)
            written.append(str(sp))
        shard_meta.append((ym, len(merged), round(len(body.encode("utf-8")) / 1024, 1)))
    idx_lines = [
        "# Archived Workspace Pipelines (Index)",
        "",
        "> Sharded by month in `.agents/archive/pipelines-YYYY-MM.md` to keep `.agents/` lean.",
        "> New auto-archived entries from `registry_sync.py` append below until the next roll.",
        "",
        "| Shard | Pipelines | Size |",
        "| --- | ---: | ---: |",
    ] + [f"| [`archive/pipelines-{ym}.md`](./archive/pipelines-{ym}.md) | {cnt} | {kb} KB |" for ym, cnt, kb in shard_meta] + ["", "---", ""]
    idx_text = "\n".join(idx_lines)
    if not dry_run:
        _atomic_write_text(ar_p, idx_text)
    written.append(str(ar_p))
    return written


def _uses_sqlite_work_state(ad: Path) -> bool:
    from whole_body_compute.onboarding.work_state_store import (
        is_generated_view,
        state_db_path,
    )

    return (
        state_db_path(ad.parent).is_file()
        or is_generated_view(ad / "ACTIVE_PIPELINES.md")
        or is_generated_view(ad / "ROADMAP.md")
    )


def audit_registry_hygiene(repo_dir: Path | str | None = None, *, now: datetime | None = None) -> dict[str, Any]:
    """Read-only stale-roadmap & registry hygiene audit (<5ms, 0 LLM calls)."""
    root = Path(repo_dir).expanduser() if repo_dir is not None else Path.cwd()
    ad = root / ".agents"
    ap_p, rm_p, lr_p = ad / "ACTIVE_PIPELINES.md", ad / "ROADMAP.md", ad / "LAUNCH_ROADMAP.md"
    if not ad.is_dir() or (not _uses_sqlite_work_state(ad) and not any(p.is_file() for p in (ap_p, rm_p, lr_p))):
        return {"checked": False, "flagged": False, "issues": [], "active_pipelines_lines": 0, "oversized_active_pipelines": False, "unarchived_completed": [], "unstamped_roadmap_ids": [], "unstamped_launch_ids": [], "stale_next_up_items": []}
    if _uses_sqlite_work_state(ad):
        from whole_body_compute.onboarding.work_state_store import audit_state_health

        health = audit_state_health(root, now=now)
        ap_lines = len(ap_p.read_text(encoding="utf-8", errors="ignore").splitlines()) if ap_p.is_file() else 0
        rm_t = rm_p.read_text(encoding="utf-8", errors="ignore") if rm_p.is_file() else ""
        issues = list(health["issues"]) + _audit_roadmap_and_docs(ad, rm_t)
        return {"checked": True, "flagged": bool(issues), "active_pipelines_lines": ap_lines, "oversized_active_pipelines": ap_lines > 180, "unarchived_completed": [], "unstamped_roadmap_ids": [], "unstamped_launch_ids": [], "stale_next_up_items": [], "issues": issues, "work_state_health": health}
    cutoff = (now or datetime.now(timezone.utc)) - timedelta(hours=48)
    ap_t, rm_t, lr_t = (p.read_text(encoding="utf-8", errors="ignore") if p.is_file() else "" for p in (ap_p, rm_p, lr_p))
    ap_lines, (_, secs) = len(ap_t.splitlines()), parse_pipeline_sections(ap_t)
    unarch = [s["heading"] for i, s in enumerate(secs) if _should_archive(s, cutoff, ap_lines, 120, i, 3)]
    un_rm, un_lr, stale = [], [], []
    for s in (x for x in secs if x["is_completed"]):
        for rid in s["roadmap_ids"]:
            m = re.search(rf"^###[ \t]+{re.escape(rid)}\.[ \t].*$", rm_t, re.MULTILINE)
            if m and "[OK] Shipped" not in m.group(0) and rid not in un_rm:
                un_rm.append(rid)
        for lid in s["launch_ids"]:
            m = re.search(rf"####[^\n]*\n(?:(?!^####).)*?\*\*ID:\*\*[ \t]*`?{re.escape(lid)}`?(?:(?!^####).)*", lr_t, re.MULTILINE | re.DOTALL)
            if m and "Shipped / Benchmarked" not in m.group(0) and lid not in un_lr:
                un_lr.append(lid)
    src_pkg = root / "src" / "whole_body_compute"
    if src_pkg.is_dir() and rm_t:
        for h2_t, h2_b in _split_h2(rm_t):
            if "High Priority" in h2_t or "Next Up" in h2_t:
                h3s = list(_H3_RE.finditer(h2_b))
                for i, m in enumerate(h3s):
                    card = h2_b[m.start() : (h3s[i + 1].start() if i + 1 < len(h3s) else len(h2_b))]
                    if "[OK] Shipped" not in m.group(1):
                        for cmd, rps in _SHIPPED_CMDS:
                            if cmd in card and any((src_pkg / rp).is_file() for rp in rps):
                                stale.append({"heading": m.group(1).strip(), "command": cmd})
                                break
    issues = [x for x in (
        f"ACTIVE_PIPELINES.md is {ap_lines}L (>180L cap)" if ap_lines > 180 else "",
        f"{len(unarch)} unarchived COMPLETED pipeline(s)" if unarch else "",
        f"Unstamped ROADMAP.md IDs: {', '.join(un_rm)}" if un_rm else "",
        f"Unstamped LAUNCH_ROADMAP.md IDs: {', '.join(un_lr)}" if un_lr else "",
        f"{len(stale)} Next Up item(s) reference shipped CLI commands" if stale else "",
    ) if x] + _audit_roadmap_and_docs(ad, rm_t)
    return {"checked": True, "flagged": bool(issues), "active_pipelines_lines": ap_lines, "oversized_active_pipelines": ap_lines > 180, "unarchived_completed": unarch, "unstamped_roadmap_ids": un_rm, "unstamped_launch_ids": un_lr, "stale_next_up_items": stale, "issues": issues}


def reconcile_workspace_registries(
    repo_dir: Path | str | None = None, *, dry_run: bool = False, now: datetime | None = None,
    max_active_lines: int = 120, archive_after_hours: int = 48, max_recent_pipelines: int = 3,
) -> dict[str, Any]:
    """Atomically sync ACTIVE_PIPELINES -> ROADMAP / LAUNCH_ROADMAP & roll archive."""
    t0, root = time.perf_counter(), Path(repo_dir).expanduser() if repo_dir is not None else Path.cwd()
    ad = root / ".agents"
    ap_p, rm_p, lr_p, ar_p = ad / "ACTIVE_PIPELINES.md", ad / "ROADMAP.md", ad / "LAUNCH_ROADMAP.md", ad / "PIPELINES_ARCHIVE.md"
    if _uses_sqlite_work_state(ad):
        from whole_body_compute.onboarding.work_state_store import (
            audit_state_health,
            ensure_bootstrapped,
            reconcile_from_git_and_clock,
            render_generated_views,
        )

        ap_before = len(ap_p.read_text(encoding="utf-8", errors="ignore").splitlines()) if ap_p.is_file() else 0
        if dry_run:
            health = audit_state_health(root, now=now)
            has_expired = any(e["code"] == "expired" for e in health["errors"])
            return {"ok": True, "changed": has_expired, "dry_run": True, "skipped": False, "stamped_roadmap_ids": [], "moved_roadmap_ids": [], "stamped_launch_ids": [], "archived_headings": [], "active_lines_before": ap_before, "active_lines_after": ap_before, "files_written": [], "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2)}
        ensure_bootstrapped(root, now=now)
        rec = reconcile_from_git_and_clock(root, now=now)
        written = render_generated_views(root, now=now)
        written.extend(_shard_archive_if_oversized(ad, ar_p, dry_run=False))
        ap_after = len(ap_p.read_text(encoding="utf-8", errors="ignore").splitlines()) if ap_p.is_file() else 0
        return {"ok": True, "changed": bool(rec["changed"] or written), "dry_run": False, "skipped": False, "stamped_roadmap_ids": [], "moved_roadmap_ids": [], "stamped_launch_ids": rec["git_stamped_ids"], "archived_headings": [], "expired_ids": rec["expired_ids"], "active_lines_before": ap_before, "active_lines_after": ap_after, "files_written": written, "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2)}
    if not ap_p.is_file():
        return {"ok": True, "changed": False, "dry_run": dry_run, "skipped": True, "files_written": [], "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2)}
    now_dt = now or datetime.now(timezone.utc)
    today_s, cutoff, ap_t = now_dt.strftime("%Y-%m-%d"), now_dt - timedelta(hours=archive_after_hours), ap_p.read_text(encoding="utf-8")
    ap_before, (pre, secs) = len(ap_t.splitlines()), parse_pipeline_sections(ap_t)
    pre, secs = _hoist_pipeline_state(pre, secs)
    rm_links = {rid: (s["ref"], s["date"] or today_s) for s in secs if s["is_completed"] for rid in s["roadmap_ids"]}
    lr_links = {lid: (s["date"] or today_s) for s in secs if s["is_completed"] for lid in s["launch_ids"]}
    written, st_rm, mv_rm, st_lr = [], [], [], []
    if rm_p.is_file() and rm_links:
        rm_old = rm_p.read_text(encoding="utf-8")
        rm_new, st_rm, mv_rm = _stamp_roadmap(rm_old, rm_links)
        if rm_new != rm_old:
            written.append(str(rm_p))
            if not dry_run:
                _atomic_write_text(rm_p, rm_new)
    if lr_p.is_file() and lr_links:
        lr_old = lr_p.read_text(encoding="utf-8")
        lr_new, st_lr = _stamp_launch_roadmap(lr_old, lr_links)
        if lr_new != lr_old:
            written.append(str(lr_p))
            if not dry_run:
                _atomic_write_text(lr_p, lr_new)
    kept = [s for i, s in enumerate(secs) if not _should_archive(s, cutoff, ap_before, max_active_lines, i, max_recent_pipelines)]
    to_arch = [s for i, s in enumerate(secs) if _should_archive(s, cutoff, ap_before, max_active_lines, i, max_recent_pipelines)]
    arch_heads, ap_after = [], ap_before
    if to_arch:
        ar_old = ar_p.read_text(encoding="utf-8") if ar_p.is_file() else "# Archived Workspace Pipelines\n\n"
        ar_pre, ar_ex = parse_pipeline_sections(ar_old)
        seen = {s["heading"].strip().lower() for s in ar_ex}
        all_ar, arch_heads = [s for s in to_arch if s["heading"].strip().lower() not in seen] + ar_ex, [s["heading"] for s in to_arch]
        ar_new = ar_pre.rstrip() + "\n\n" + "\n\n---\n\n".join(s["raw"] for s in all_ar) + "\n"
        tot_x = len(re.findall(r"(?m)^[ \t]*(?:[-*]|\d+\.)[ \t]+\[[xX]\]", "\n".join(s["raw"] for s in kept + all_ar)))
        new_pre = _COUNT_RE.sub(lambda m: f"{m.group(1)}{max(int(m.group(2)), tot_x)}", pre, count=1)
        ap_new = new_pre.rstrip() + ("\n\n" + "\n\n---\n\n".join(s["raw"] for s in kept) if kept else "") + "\n"
        for p, old, new in ((ar_p, ar_old, ar_new), (ap_p, ap_t, ap_new)):
            if new != old:
                if not dry_run:
                    _atomic_write_text(p, new)
                written.append(str(p))
        ap_after = len(ap_new.splitlines())
    written.extend(_shard_archive_if_oversized(ad, ar_p, dry_run=dry_run))
    return {"ok": True, "changed": bool(written), "dry_run": dry_run, "skipped": False, "stamped_roadmap_ids": st_rm, "moved_roadmap_ids": mv_rm, "stamped_launch_ids": st_lr, "archived_headings": arch_heads, "active_lines_before": ap_before, "active_lines_after": ap_after, "files_written": written, "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2)}
