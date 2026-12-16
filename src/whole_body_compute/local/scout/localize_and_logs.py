# ruff: noqa: BLE001, S110
"""
SBFL localization (`scout_localize`), structured JSON/log digest (`scout_json_log`),
and JSONL transcript digest (`build_jsonl_digest`).
"""

from __future__ import annotations

import json
import os
import re
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

from .docker_and_slices import _fetch_docker_target_via_exec
from .models_and_budget import _pkg_attr, logger

_LOG_LEVEL_RE = re.compile(
    r"\b(CRITICAL|FATAL|ERROR|EXCEPTION|TRACEBACK|WARN(?:ING)?|INFO|DEBUG)\b",
    re.IGNORECASE,
)
_LOG_ERROR_LINE_RE = re.compile(
    r"(?:\b(?:CRITICAL|FATAL|ERROR|EXCEPTION|Traceback|OOM|TimeoutError|ConnectionRefusedError)\b|HTTP/\d\.\d\"\s+5\d\d|\b5\d\d\s+Internal Server Error\b)",
    re.IGNORECASE,
)


def _normalize_error_signature(line: str, max_len: int = 160) -> str:
    """Normalize timestamps, hex addresses, and long numbers for error grouping."""
    sig = re.sub(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?Z?\b", "<TS>", line)
    sig = re.sub(r"0x[0-9a-fA-F]+", "<HEX>", sig)
    sig = re.sub(r"\b\d{4,}\b", "<NUM>", sig)
    sig = " ".join(sig.split())
    return sig[:max_len]


def _truncate_sample(item: Any, max_chars: int = 240) -> Any:
    if isinstance(item, str):
        return item if len(item) <= max_chars else item[:max_chars] + "..."
    try:
        rendered = json.dumps(item, ensure_ascii=False)
        if len(rendered) <= max_chars:
            return item
        return rendered[:max_chars] + "..."
    except Exception:
        s = str(item)
        return s if len(s) <= max_chars else s[:max_chars] + "..."


def build_jsonl_digest(
    content: str,
    target_path: str,
    *,
    max_chars: int = 10_000,
) -> str:
    """Extract a deterministic structured summary from a .jsonl or transcript.jsonl file."""
    lines = content.splitlines()
    total_lines = len(lines)
    parsed_count = 0
    user_requests: list[str] = []
    assistant_replies: list[str] = []
    errors: list[str] = []
    tool_counts: dict[str, int] = {}

    def _clip(text: str, limit: int = 240) -> str:
        one_line = " ".join(str(text or "").split())
        if len(one_line) <= limit:
            return one_line
        return one_line[: max(20, limit - 3)].rstrip() + "..."

    def _extract_text(obj: Any) -> str:
        if isinstance(obj, str):
            return obj
        if isinstance(obj, list):
            parts: list[str] = []
            for item in obj:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    if isinstance(item.get("text"), str):
                        parts.append(item["text"])
                    elif isinstance(item.get("content"), str):
                        parts.append(item["content"])
            return "\n".join(p for p in parts if p)
        if isinstance(obj, dict):
            if isinstance(obj.get("text"), str):
                return obj["text"]
            if "content" in obj:
                return _extract_text(obj["content"])
            if "parts" in obj:
                return _extract_text(obj["parts"])
        return ""

    def _record_tool(name: Any) -> None:
        tname = str(name or "").strip()
        if tname:
            tool_counts[tname] = tool_counts.get(tname, 0) + 1

    for idx, raw_ln in enumerate(lines):
        stripped = raw_ln.strip()
        if not stripped:
            continue
        try:
            rec = json.loads(stripped)
        except Exception:
            low = stripped.lower()
            if "error" in low or "traceback" in low or "exception" in low:
                errors.append(f"L{idx + 1}: {_clip(stripped, 220)}")
            continue

        if not isinstance(rec, dict):
            continue
        parsed_count += 1

        for tc_key in ("tool_calls", "toolCalls", "calls"):
            tc_val = rec.get(tc_key)
            if isinstance(tc_val, list):
                for tc in tc_val:
                    if isinstance(tc, dict):
                        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                        _record_tool(tc.get("name") or tc.get("toolName") or fn.get("name"))
        if rec.get("type") in ("tool_use", "tool_call", "function_call") or rec.get("tool_name") or rec.get("toolName"):
            _record_tool(rec.get("tool_name") or rec.get("toolName") or rec.get("name"))

        msg = rec.get("message") if isinstance(rec.get("message"), dict) else rec
        parts = msg.get("parts") if isinstance(msg.get("parts"), list) else rec.get("parts")
        if isinstance(parts, list):
            for part in parts:
                if isinstance(part, dict):
                    fc = part.get("functionCall") or part.get("function_call")
                    if isinstance(fc, dict):
                        _record_tool(fc.get("name"))
        content_blocks = msg.get("content") if isinstance(msg.get("content"), list) else None
        if isinstance(content_blocks, list):
            for blk in content_blocks:
                if isinstance(blk, dict) and blk.get("type") == "tool_use":
                    _record_tool(blk.get("name"))

        role = str(
            msg.get("role")
            or rec.get("role")
            or rec.get("type")
            or rec.get("author")
            or rec.get("speaker")
            or ""
        ).strip().lower()
        text_val = _extract_text(msg) or _extract_text(rec.get("text") or rec.get("user_request") or "")
        if role in ("user", "human") or rec.get("user_request"):
            req_txt = _clip(rec.get("user_request") or text_val, 240)
            if req_txt:
                user_requests.append(f"L{idx + 1}: {req_txt}")
        elif role in ("assistant", "model"):
            rep_txt = _clip(text_val, 360)
            if rep_txt:
                assistant_replies.append(f"L{idx + 1}: {rep_txt}")

        err_val = rec.get("error") or rec.get("exception")
        is_err = (
            bool(err_val)
            or bool(rec.get("isError") or rec.get("is_error"))
            or str(rec.get("status") or "").lower() == "error"
            or str(rec.get("level") or "").upper() in ("ERROR", "CRITICAL", "FATAL")
        )
        if is_err:
            err_txt = _clip(
                err_val if isinstance(err_val, str) else (text_val or json.dumps(rec, ensure_ascii=False)),
                220,
            )
            if err_txt:
                errors.append(f"L{idx + 1}: {err_txt}")

    sections: list[str] = [
        f"### JSONL Transcript Digest: `{Path(target_path).name}` ({total_lines} lines, {parsed_count} JSON records)"
    ]
    if tool_counts:
        top_tools = sorted(tool_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:15]
        sections.append(
            "#### Tool Counts\n" + "\n".join(f"- `{name}`: {cnt}" for name, cnt in top_tools)
        )
    if user_requests:
        kept_reqs = user_requests if len(user_requests) <= 8 else (user_requests[:3] + ["..."] + user_requests[-4:])
        sections.append(
            f"#### User Requests ({len(user_requests)})\n" + "\n".join(f"- {r}" for r in kept_reqs)
        )
    if assistant_replies:
        kept_reps = assistant_replies[-3:]
        sections.append(
            f"#### Final Replies ({len(assistant_replies)} total, showing last {len(kept_reps)})\n"
            + "\n".join(f"- {r}" for r in kept_reps)
        )
    if errors:
        kept_errs = errors[-10:]
        sections.append(
            f"#### Errors ({len(errors)} total, showing last {len(kept_errs)})\n"
            + "\n".join(f"- {e}" for e in kept_errs)
        )
    if len(sections) == 1:
        tail_preview = [f"L{i + 1}: {_clip(ln, 200)}" for i, ln in enumerate(lines[-8:]) if ln.strip()]
        if tail_preview:
            sections.append("#### Recent Records\n" + "\n".join(f"- {t}" for t in tail_preview))

    digest = "\n\n".join(sections)
    if max_chars > 0 and len(digest) > max_chars:
        digest = digest[: max(0, max_chars - 24)].rstrip() + "\n... [digest truncated]"
    return digest


def scout_localize(
    localize_cmd: str,
    *,
    pass_cmd: str | list[str] | None = None,
    repo_root: str | Path | None = None,
    top_k: int = 6,
    max_passing: int = 8,
    timeout_sec: float = 15.0,
    budget: str = "auto",
    max_tokens: int | None = None,
    include_tests: bool = False,
) -> dict[str, Any]:
    """Run zero-cost SBFL localization and bundle top-K AST slices within budget."""
    if os.environ.get("WBC_SBFL_ACTIVE", "").strip().lower() in ("1", "true", "yes"):
        return {
            "status": "skipped",
            "reason": "WBC_SBFL_ACTIVE=1 recursive guard",
            "report": None,
            "formatted": "⏭️ SBFL localization skipped (WBC_SBFL_ACTIVE=1 recursive guard).",
            "slices": {},
            "raw_full_tokens": 0,
            "emitted_tokens": 0,
            "tokens_saved": 0,
            "savings_pct": 0.0,
        }

    from whole_body_compute.local.sbfl import run_sbfl
    from whole_body_compute.local.symbols import (
        extract_batch_symbol_slices,
        fence_language_for_path,
    )

    resolved_root = Path(repo_root or Path.cwd()).resolve()
    prev_sbfl_active = os.environ.get("WBC_SBFL_ACTIVE")
    os.environ["WBC_SBFL_ACTIVE"] = "1"
    try:
        report = run_sbfl(
            localize_cmd,
            pass_cmd=pass_cmd,
            repo_root=resolved_root,
            top_k=top_k,
            max_passing=max_passing,
            timeout_sec=timeout_sec,
            include_tests=include_tests,
        )
    finally:
        if prev_sbfl_active is None:
            os.environ.pop("WBC_SBFL_ACTIVE", None)
        else:
            os.environ["WBC_SBFL_ACTIVE"] = prev_sbfl_active

    batch_result = (
        extract_batch_symbol_slices(report.slice_specs, root_dir=resolved_root)
        if report.slice_specs
        else {"count": 0, "total_lines": 0, "slices": {}, "formatted": ""}
    )
    slices_map = batch_result.get("slices")
    if not isinstance(slices_map, dict):
        slices_map = {}

    budget_key = (budget or "auto").strip().lower()
    budget_map = {"compact": 1200, "standard": 2500, "deep": 4500, "auto": 2500}
    token_ceiling = (
        max(1, int(max_tokens))
        if max_tokens is not None
        else budget_map.get(budget_key, 2500)
    )
    char_ceiling = token_ceiling * 4
    footer_reserve = 96

    parts: list[str] = [report.format_header()]
    if report.error_summary:
        parts.append(f"Failure: {report.error_summary}")
    parts.append("---")
    used_chars = sum(len(p) for p in parts) + max(0, len(parts) - 1)

    if not report.suspects:
        parts.append("\n(No executed user-project suspect symbols captured.)")
    else:
        emitted_suspects = report.suspects[:2] if report.confidence == "low" else report.suspects
        for idx, suspect in enumerate(emitted_suspects):
            info = slices_map.get(suspect.slice_spec)
            fpath = (resolved_root / suspect.file_path).resolve() if suspect.file_path else None
            fence_lang = fence_language_for_path(fpath) if fpath else "python"
            fence_lang = fence_lang or "python"

            if isinstance(info, dict) and info.get("status") == "ok":
                content = str(info.get("content") or "")
                s_line = int(info.get("start_line") or suspect.start_line or 1)
                e_line = int(info.get("end_line") or suspect.end_line or s_line)
                block_header = f"#### #{suspect.rank} `{suspect.symbol_id}` (L{s_line}-L{e_line})"
            elif fpath is not None and fpath.is_file() and suspect.start_line > 0:
                try:
                    file_lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
                    s_line = max(1, suspect.start_line)
                    e_line = min(len(file_lines), max(s_line, suspect.end_line), s_line + 119)
                    content = "\n".join(file_lines[s_line - 1 : e_line])
                    block_header = f"#### #{suspect.rank} `{suspect.symbol_id}` (L{s_line}-L{e_line})"
                except OSError:
                    content = ""
                    block_header = f"#### #{suspect.rank} `{suspect.symbol_id}`"
            else:
                reason = info.get("reason", "unavailable") if isinstance(info, dict) else "unavailable"
                fence_lang = "text"
                content = f"# Slice unavailable: {reason}"
                block_header = f"#### #{suspect.rank} `{suspect.symbol_id}`"

            block = f"\n{block_header}\n```{fence_lang}\n{content}\n```"
            avail = char_ceiling - used_chars - footer_reserve
            if avail >= len(block) + 1:
                parts.append(block)
                used_chars += len(block) + 1
                continue

            overhead = len(block_header) + len(fence_lang) + 42
            if avail > overhead:
                keep_chars = avail - overhead
                clipped = content[:keep_chars]
                if "\n" in clipped:
                    clipped = clipped.rsplit("\n", 1)[0]
                parts.append(
                    f"\n{block_header}\n```{fence_lang}\n{clipped}\n... [truncated for {budget_key} budget]\n```"
                )
            else:
                omitted = len(emitted_suspects) - idx
                note = f"\n... [{omitted} lower-ranked suspect slice(s) omitted for {budget_key} budget]"
                if used_chars + len(note) + footer_reserve <= char_ceiling:
                    parts.append(note)
            break

    raw_full_tokens = 0
    seen_files: set[Path] = set()
    for suspect in report.suspects:
        if not suspect.file_path:
            continue
        fpath = (resolved_root / suspect.file_path).resolve()
        if fpath in seen_files or not fpath.is_file():
            continue
        seen_files.add(fpath)
        try:
            raw_full_tokens += len(fpath.read_text(encoding="utf-8", errors="replace")) // 4
        except OSError as exc:
            logger.debug("scout_localize raw_full_tokens read failed: %s", exc)

    body_text = "\n".join(parts)
    emitted_tokens = max(1, len(body_text) // 4)
    tokens_saved = max(0, raw_full_tokens - emitted_tokens)
    savings_pct = round((tokens_saved / raw_full_tokens) * 100.0, 1) if raw_full_tokens > 0 else 0.0
    footer = f"[Shield Savings: {emitted_tokens:,} vs {raw_full_tokens:,} full-file tokens ({savings_pct:.1f}% saved)]"
    emitted_tokens = max(1, (len(body_text) + 1 + len(footer)) // 4)
    tokens_saved = max(0, raw_full_tokens - emitted_tokens)
    savings_pct = round((tokens_saved / raw_full_tokens) * 100.0, 1) if raw_full_tokens > 0 else 0.0
    footer = f"[Shield Savings: {emitted_tokens:,} vs {raw_full_tokens:,} full-file tokens ({savings_pct:.1f}% saved)]"
    formatted = f"{body_text}\n{footer}"

    dur_ms = max(1.0, float(report.elapsed_ms))
    try:
        from whole_body_compute.local.telemetry import record_hybrid_step

        record_hybrid_step(
            stage="local_scout",
            model_name="deterministic-sbfl-spectrum",
            is_local=True,
            duration_ms=int(dur_ms),
            input_tokens=raw_full_tokens,
            output_tokens=emitted_tokens,
            tokens_saved=tokens_saved,
            savings_pct=savings_pct,
            ingress_latency_ms=dur_ms,
            success=bool(report.suspects),
            target=localize_cmd[:120],
        )
    except Exception as exc:
        logger.debug("scout_localize telemetry skipped: %s", exc)
    if report.suspects and raw_full_tokens > 0:
        try:
            from whole_body_compute.shield import record_shield_event

            record_shield_event(
                event_type="ast_slice_gate",
                target=localize_cmd[:160],
                raw_tokens_est=raw_full_tokens,
                compressed_tokens_est=emitted_tokens,
                tokens_saved=tokens_saved,
                secrets_blocked=0,
                latency_ms=dur_ms,
                action_mode="cli_sbfl_localize",
            )
        except Exception as exc:
            logger.debug("scout_localize shield ledger skipped: %s", exc)

    return {
        "status": "ok",
        "report": report.to_dict(),
        "formatted": formatted,
        "slices": batch_result.get("slices", []),
        "raw_full_tokens": raw_full_tokens,
        "emitted_tokens": emitted_tokens,
        "tokens_saved": tokens_saved,
        "savings_pct": savings_pct,
    }


def scout_json_log(
    target_path: str | Path,
    *,
    head_n: int = 3,
    tail_n: int = 3,
    max_errors: int = 10,
    max_bytes: int = 5_000_000,
) -> dict[str, Any]:
    """Deterministically summarize large JSON, JSONL, or log files without invoking an LLM."""
    if isinstance(target_path, str) and target_path.strip().startswith("docker://"):
        fetch_fn = _pkg_attr("_fetch_docker_target_via_exec", _fetch_docker_target_via_exec)
        staged_p, tmp_rt, _err_c, err_m, _is_dir = fetch_fn(target_path, max_bytes=max_bytes)
        try:
            if staged_p is None:
                return {
                    "target": str(target_path),
                    "format": "error",
                    "size_bytes": 0,
                    "truncated": False,
                    "record_count": 0,
                    "keys": [],
                    "key_counts": {},
                    "level_counts": {},
                    "error_count": 0,
                    "top_errors": [],
                    "head_sample": [],
                    "tail_sample": [],
                    "summary": f"Error: {err_m}",
                    "error": err_m or "docker_exec_failed",
                }
            res = scout_json_log(
                staged_p, head_n=head_n, tail_n=tail_n, max_errors=max_errors, max_bytes=max_bytes
            )
            res["target"] = str(target_path)
            return res
        finally:
            if tmp_rt is not None:
                shutil.rmtree(tmp_rt, ignore_errors=True)

    path = Path(target_path).expanduser()
    if not path.is_file():
        return {
            "target": str(path),
            "format": "missing",
            "size_bytes": 0,
            "truncated": False,
            "record_count": 0,
            "keys": [],
            "key_counts": {},
            "level_counts": {},
            "error_count": 0,
            "top_errors": [],
            "head_sample": [],
            "tail_sample": [],
            "summary": f"Error: File not found: {path}",
            "error": f"File not found: {path}",
        }

    size_bytes = path.stat().st_size
    truncated = size_bytes > max_bytes
    raw_bytes = path.read_bytes()[:max_bytes]
    text = raw_bytes.decode("utf-8", errors="replace")
    ext = path.suffix.lower()

    key_counts: Counter = Counter()
    level_counts: Counter = Counter()
    error_counts: Counter = Counter()
    head_sample: list[Any] = []
    tail_sample: list[Any] = []
    fmt = "text_log"
    record_count = 0
    parse_errors = 0

    def _record_dict_anomalies(obj: dict[str, Any]) -> None:
        for lvl_key in ("level", "severity", "log_level", "status"):
            val = obj.get(lvl_key)
            if isinstance(val, str) and val.strip():
                lvl = val.strip().upper()
                level_counts[lvl] += 1
                if lvl in {"ERROR", "CRITICAL", "FATAL", "EXCEPTION", "FAILED", "FAIL"}:
                    msg = (
                        obj.get("error")
                        or obj.get("message")
                        or obj.get("msg")
                        or obj.get("detail")
                        or json.dumps(obj, ensure_ascii=False)
                    )
                    error_counts[_normalize_error_signature(str(msg))] += 1
                break
        else:
            if obj.get("error") or obj.get("exception") or obj.get("traceback"):
                err_val = obj.get("error") or obj.get("exception") or obj.get("traceback")
                level_counts["ERROR"] += 1
                error_counts[_normalize_error_signature(str(err_val))] += 1

    parsed_whole: Any = None
    whole_json_ok = False
    stripped = text.lstrip()
    if ext == ".json" or (
        ext not in {".jsonl", ".ndjson", ".log", ".err", ".out", ".trace"}
        and stripped.startswith(("{", "["))
    ):
        try:
            parsed_whole = json.loads(text)
            whole_json_ok = True
        except Exception:
            whole_json_ok = False

    if whole_json_ok:
        if isinstance(parsed_whole, dict):
            fmt = "json_object"
            record_count = len(parsed_whole)
            for k, v in parsed_whole.items():
                key_counts[str(k)] += 1
                if isinstance(v, dict):
                    _record_dict_anomalies(v)
                elif isinstance(v, list):
                    for item in v:
                        if isinstance(item, dict):
                            _record_dict_anomalies(item)
            _record_dict_anomalies(parsed_whole)
            items = list(parsed_whole.items())
            head_sample = [{k: _truncate_sample(v)} for k, v in items[:head_n]]
            tail_sample = [{k: _truncate_sample(v)} for k, v in items[-tail_n:]] if tail_n > 0 else []
        elif isinstance(parsed_whole, list):
            fmt = "json_array"
            record_count = len(parsed_whole)
            for item in parsed_whole:
                if isinstance(item, dict):
                    for k in item:
                        key_counts[str(k)] += 1
                    _record_dict_anomalies(item)
                elif isinstance(item, str) and _LOG_ERROR_LINE_RE.search(item):
                    level_counts["ERROR"] += 1
                    error_counts[_normalize_error_signature(item)] += 1
            head_sample = [_truncate_sample(x) for x in parsed_whole[:head_n]]
            tail_sample = [_truncate_sample(x) for x in parsed_whole[-tail_n:]] if tail_n > 0 else []
        else:
            fmt = "json_scalar"
            record_count = 1
            head_sample = [_truncate_sample(parsed_whole)]
            tail_sample = head_sample
    else:
        lines = [ln for ln in text.splitlines() if ln.strip()]
        record_count = len(lines)
        is_jsonl = ext in {".jsonl", ".ndjson"}
        if not is_jsonl and lines:
            sample_check = lines[: min(5, len(lines))]
            json_hits = 0
            for sl in sample_check:
                if sl.lstrip().startswith("{"):
                    try:
                        json.loads(sl)
                        json_hits += 1
                    except Exception:
                        pass
            if json_hits >= max(1, len(sample_check) // 2):
                is_jsonl = True

        if is_jsonl:
            fmt = "jsonl"
            parsed_records: list[Any] = []
            for ln in lines:
                try:
                    rec = json.loads(ln)
                    parsed_records.append(rec)
                    if isinstance(rec, dict):
                        for k in rec:
                            key_counts[str(k)] += 1
                        _record_dict_anomalies(rec)
                except Exception:
                    parse_errors += 1
                    error_counts[_normalize_error_signature(f"JSONDecodeError: {ln}")] += 1
            head_sample = [_truncate_sample(r) for r in parsed_records[:head_n]]
            tail_sample = [_truncate_sample(r) for r in parsed_records[-tail_n:]] if tail_n > 0 else []
        else:
            fmt = "text_log"
            for ln in lines:
                m = _LOG_LEVEL_RE.search(ln)
                if m:
                    lvl = m.group(1).upper()
                    if lvl == "WARN":
                        lvl = "WARNING"
                    level_counts[lvl] += 1
                if _LOG_ERROR_LINE_RE.search(ln):
                    error_counts[_normalize_error_signature(ln)] += 1
            head_sample = [_truncate_sample(ln) for ln in lines[:head_n]]
            tail_sample = [_truncate_sample(ln) for ln in lines[-tail_n:]] if tail_n > 0 else []

    top_errors = [
        {"message": msg, "count": cnt}
        for msg, cnt in error_counts.most_common(max_errors)
    ]
    top_keys = [k for k, _ in key_counts.most_common(50)]
    total_errors = sum(error_counts.values())

    summary_lines = [
        f"File: {path.name} ({fmt}, {size_bytes} bytes, {record_count} records/lines"
        + (", truncated" if truncated else "")
        + ")",
    ]
    if top_keys:
        summary_lines.append(f"Keys ({len(top_keys)}): {', '.join(top_keys[:15])}")
    if level_counts:
        lvl_str = ", ".join(f"{k}={v}" for k, v in level_counts.most_common(8))
        summary_lines.append(f"Levels: {lvl_str}")
    if parse_errors:
        summary_lines.append(f"JSON parse errors: {parse_errors}")
    if top_errors:
        summary_lines.append(f"Top errors/anomalies ({total_errors} total):")
        for err in top_errors[:5]:
            summary_lines.append(f"  - [{err['count']}x] {err['message']}")
    else:
        summary_lines.append("Errors/anomalies: 0")

    return {
        "target": str(path),
        "format": fmt,
        "size_bytes": size_bytes,
        "truncated": truncated,
        "record_count": record_count,
        "parse_errors": parse_errors,
        "keys": top_keys,
        "key_counts": dict(key_counts.most_common(50)),
        "level_counts": dict(level_counts),
        "error_count": total_errors,
        "top_errors": top_errors,
        "head_sample": head_sample,
        "tail_sample": tail_sample,
        "summary": "\n".join(summary_lines),
    }
