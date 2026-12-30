# ruff: noqa: BLE001, S110, S112
"""
Target content reading, Docker exec staging, batch AST slices, and speculative prescout.
"""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

from whole_body_compute.core.env import wbc_bool_env, wbc_env
from whole_body_compute.core.sqlite_db import connect_sqlite
from whole_body_compute.local.supervisor import default_supervisor

from .models_and_budget import (
    ScoutResult,
    _build_scout_cache_key,
    _is_backend_error_response,
    _normalize_scout_query_scope,
    _pkg_attr,
    estimate_tokens,
    get_fresh_file_digest,
    resolve_scout_budget,
)

_DIR_IGNORE_DIRS = {
    ".git", ".venv", "__pycache__", "node_modules", ".gemini",
    ".pytest_cache", ".ruff_cache", ".mypy_cache", "garageband_session",
    "parody_takes", "dist", "build", ".eggs", ".tox", "site-packages",
}

_DIR_BINARY_SUFFIXES = (
    ".pyc", ".png", ".jpg", ".jpeg", ".wav", ".mp3",
    ".dmg", ".dylib", ".so", ".DS_Store",
)

_DIR_STOPWORDS = {
    "the", "and", "for", "with", "this", "that", "from", "into", "where", "what",
    "which", "when", "how", "does", "are", "was", "were", "have", "has", "not",
    "summarize", "key", "structure", "findings", "files", "code", "file", "about",
}

_DIR_TEXT_EXTS = {
    ".py", ".ts", ".tsx", ".js", ".jsx", ".md", ".json",
    ".yaml", ".yml", ".toml", ".sh", ".swift", ".rs", ".go",
}


def read_target_content_impl(
    target_path: str | Path,
    max_bytes: int = 500_000,
    query: str = "",
) -> tuple[str, int, bool]:
    """Read target file, glob, or directory content safely up to `max_bytes`."""
    expanded_str = os.path.expanduser(str(target_path))
    path = Path(expanded_str)
    if path.is_symlink():
        raise PermissionError(f"Access denied: symbolic link targets are not permitted: {path}")
    if not path.exists():
        import glob as _glob

        if _glob.has_magic(expanded_str):
            matched = sorted(
                Path(m)
                for m in _glob.glob(expanded_str)
                if Path(m).is_file() and not Path(m).is_symlink()
            )
            if matched:
                parts: list[str] = []
                total_sz = 0
                any_trunc = False
                per_file_budget = max(4096, max_bytes // len(matched))
                for mp in matched:
                    sub_txt, sub_sz, sub_tr = read_target_content_impl(mp, max_bytes=per_file_budget)
                    parts.append(f"=== {mp} ===\n{sub_txt}")
                    total_sz += sub_sz
                    any_trunc = any_trunc or sub_tr
                return "\n\n".join(parts), total_sz, any_trunc
        raise FileNotFoundError(f"Target path does not exist: {path}")

    if path.is_file():
        size = path.stat().st_size
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            if size <= max_bytes:
                return f.read(), size, False
            head_bytes = max_bytes // 2
            tail_bytes = max_bytes - head_bytes
            head = f.read(head_bytes)
            try:
                f.seek(max(0, size - tail_bytes))
                tail = f.read(tail_bytes)
                content = head + "\n... [oversized file middle skipped at byte level] ...\n" + tail
            except Exception:
                content = head
            return content, size, True

    if path.is_dir():
        content_parts = [f"Directory listing for: {path}"]
        total_size = 0
        file_count = 0
        truncated = False
        scanned_files: list[Path] = []
        for root, dirs, files in os.walk(path, followlinks=False):
            dirs[:] = sorted(
                d
                for d in dirs
                if d not in _DIR_IGNORE_DIRS
                and not d.startswith(".")
                and not (Path(root) / d).is_symlink()
            )
            for file in sorted(files):
                if file.startswith(".") or file.endswith(_DIR_BINARY_SUFFIXES):
                    continue
                fp = Path(root) / file
                if fp.is_symlink():
                    continue
                try:
                    sz = fp.stat().st_size
                    total_size += sz
                    file_count += 1
                    if file_count <= 60:
                        content_parts.append(f" - {fp.relative_to(path)} ({sz} bytes)")
                    elif not truncated:
                        truncated = True
                        content_parts.append(" ... [listing capped at 60 files for fast local context]")
                    if sz <= 512_000 and len(scanned_files) < 250:
                        scanned_files.append(fp)
                except Exception:
                    pass
            if len(scanned_files) >= 250 and file_count > 60:
                break

        q_terms = [
            t for t in re.findall(r"[a-z0-9_]{3,}", (query or "").lower())
            if t not in _DIR_STOPWORDS
        ][:8]
        if scanned_files:
            scored_hits: list[tuple[int, str, list[str]]] = []
            for fp in scanned_files:
                if fp.suffix.lower() not in _DIR_TEXT_EXTS:
                    continue
                try:
                    rel_str = str(fp.relative_to(path))
                    txt = fp.read_text(encoding="utf-8", errors="replace")
                except Exception:
                    continue
                rel_low = rel_str.lower()
                score = sum(3 for qt in q_terms if qt in rel_low) if q_terms else 0
                matched_lines: list[str] = []
                sym_lines: list[str] = []
                for lno, ln in enumerate(txt.splitlines()[:1200], 1):
                    s = ln.strip()
                    if not s:
                        continue
                    if q_terms:
                        s_low = s.lower()
                        hit_cnt = sum(1 for qt in q_terms if qt in s_low)
                        if hit_cnt > 0:
                            score += hit_cnt
                            if len(matched_lines) < 4:
                                matched_lines.append(f"    L{lno}: {s[:140]}")
                    if len(sym_lines) < 4 and re.match(
                        r"^(?:async\s+)?(?:def|class|function|export\s+(?:function|class))\s+\w+", s
                    ):
                        sym_lines.append(f"    L{lno}: {s[:100]}")
                if score > 0 or (not q_terms and sym_lines):
                    snippets = matched_lines if matched_lines else sym_lines[:3]
                    scored_hits.append((score, rel_str, snippets))
            if scored_hits:
                scored_hits.sort(key=lambda item: (-item[0], item[1]))
                content_parts.append("\n[Directory Symbol & Keyword Hits]:")
                hit_chars = 0
                for _sc, rel_str, snippets in scored_hits[:12]:
                    block = f"  * {rel_str}\n" + "\n".join(snippets)
                    if hit_chars + len(block) > 12_000:
                        break
                    content_parts.append(block)
                    hit_chars += len(block)
        return "\n".join(content_parts), total_size, truncated

    raise ValueError(f"Unsupported path type: {path}")


def find_similar_files_impl(missing_path: str | Path, max_matches: int = 5) -> list[str]:
    """Search workspace for files with similar names or stem tokens when a target file is not found."""
    p = Path(str(missing_path))
    stem_tokens = [
        t.lower()
        for t in re.split(r"[_\-\./\s]+", p.stem)
        if len(t) >= 3 and t.lower() not in {"src", "whole", "body", "compute", "test", "tests", "local"}
    ]
    target_name_lower = p.name.lower()
    scored: list[tuple[int, str]] = []
    ignore_dirs = {
        ".git", ".venv", "__pycache__", "node_modules", ".gemini",
        ".pytest_cache", ".ruff_cache", ".mypy_cache", "dist", "build",
    }
    search_root = Path.cwd()
    try:
        for root, dirs, files in os.walk(search_root):
            dirs[:] = [d for d in dirs if d not in ignore_dirs and not d.startswith(".")]
            for f in files:
                if f.endswith((".pyc", ".DS_Store")):
                    continue
                fl = f.lower()
                rel = str(Path(root, f).relative_to(search_root))
                score = 0
                if fl == target_name_lower:
                    score += 100
                elif p.stem.lower() and p.stem.lower() in fl:
                    score += 50
                for tok in stem_tokens:
                    if tok in rel.lower():
                        score += 15
                if score > 0:
                    scored.append((score, rel))
    except Exception:
        pass
    scored.sort(key=lambda item: (-item[0], len(item[1]), item[1]))
    return [rel for _, rel in scored[:max_matches]]


def _fetch_docker_target_via_exec(
    raw_uri: str,
    *,
    timeout_seconds: float = 15.0,
    max_bytes: int = 5_000_000,
) -> tuple[Path | None, Path | None, str | None, str | None, bool]:
    """Read-only `docker exec` fetcher for `docker://<container>/<abs_path>` and `docker://<container>:/<abs_path>`."""
    from whole_body_compute.local.docker_scout import parse_docker_uri

    container, container_path, err_code, err_msg = parse_docker_uri(raw_uri)
    if err_code or not container or not container_path:
        return None, None, err_code, err_msg, False
    if not container_path.startswith("/") or "\x00" in container_path:
        return None, None, "invalid_path", f"Invalid container path: {container_path!r}", False

    sub_mod = _pkg_attr("subprocess", subprocess)
    try:
        proc = sub_mod.run(
            ["docker", "exec", container, "cat", "--", container_path],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return (
            None, None, "docker_timeout",
            f"Timed out ({timeout_seconds:.0f}s) reading {container}:{container_path}.", False,
        )
    except FileNotFoundError:
        return None, None, "docker_not_found", "Docker CLI is not installed or not in PATH.", False
    except OSError as exc:
        return None, None, "docker_os_error", f"Docker exec error: {exc}", False

    is_dir_listing = False
    raw_text = proc.stdout or ""
    if proc.returncode != 0:
        err_text = (proc.stderr or proc.stdout or "").strip()
        looks_like_dir = (
            "is a directory" in err_text.lower()
            or container_path == "/"
            or raw_uri.strip().endswith("/")
        )
        if looks_like_dir:
            try:
                find_proc = sub_mod.run(
                    ["docker", "exec", container, "find", container_path, "-maxdepth", "3", "-not", "-path", "*/.*"],
                    capture_output=True,
                    text=True,
                    timeout=timeout_seconds,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return (
                    None, None, "docker_timeout",
                    f"Timed out ({timeout_seconds:.0f}s) listing {container}:{container_path}.", False,
                )
            except OSError as exc:
                return None, None, "docker_os_error", f"Docker find error: {exc}", False
            if find_proc.returncode == 0:
                dir_lines = (find_proc.stdout or "").splitlines()
                capped = dir_lines[:200]
                if len(dir_lines) > 200:
                    capped.append(f"... [{len(dir_lines) - 200} more entries truncated]")
                raw_text = "\n".join(capped) + ("\n" if capped else "")
                is_dir_listing = True
            else:
                find_err = (find_proc.stderr or find_proc.stdout or err_text)[:240]
                return (
                    None, None, "docker_exec_failed",
                    f"Failed to read {container}:{container_path} via docker exec: {find_err}", False,
                )
        else:
            return (
                None, None, "docker_exec_failed",
                f"Failed to read {container}:{container_path} via docker exec: {err_text[:240]}", False,
            )

    if len(raw_text.encode("utf-8", errors="replace")) > max_bytes:
        raw_text = raw_text[:max_bytes] + "\n... [truncated at 5 MB container scout limit]\n"

    try:
        from whole_body_compute.redaction import redact_secrets

        raw_text = redact_secrets(raw_text)
    except Exception:
        pass

    tmp_root = Path(tempfile.mkdtemp(prefix="wbc_docker_scout_"))
    basename = Path(container_path).name or "docker_target"
    if is_dir_listing and not basename.endswith(".txt"):
        basename = f"{basename}_dir_listing.txt"
    dest = tmp_root / basename
    try:
        fd = os.open(str(dest), os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(raw_text)
    except OSError as exc:
        shutil.rmtree(tmp_root, ignore_errors=True)
        return None, None, "docker_stage_error", f"Failed staging docker content: {exc}", False

    return dest, tmp_root, None, None, is_dir_listing


def scout_slices(
    slices: list[str],
    *,
    root_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Extract batch AST/line slices, supporting local files and `docker://` container URIs."""
    from whole_body_compute.local.symbols import extract_batch_symbol_slices

    if not any(isinstance(s, str) and s.strip().startswith("docker://") for s in slices):
        return extract_batch_symbol_slices(slices, root_dir=root_dir)

    docker_tmp_roots: list[Path] = []
    docker_cache: dict[str, tuple[Path | None, str | None]] = {}
    rewritten_specs: list[str] = []
    spec_to_orig: dict[str, str] = {}
    staged_to_uri: dict[str, str] = {}
    failed_slices: dict[str, dict[str, Any]] = {}
    fetch_fn = _pkg_attr("_fetch_docker_target_via_exec", _fetch_docker_target_via_exec)

    try:
        for raw_spec in slices:
            spec = str(raw_spec or "").strip()
            if not spec.startswith("docker://"):
                rewritten_specs.append(spec)
                continue
            if ":" not in spec:
                failed_slices[spec] = {
                    "status": "error",
                    "reason": f"Invalid slice spec '{spec}'. Expected 'docker://container/path:Symbol'.",
                }
                continue
            file_part, target_part = spec.rsplit(":", 1)
            if not target_part or target_part.startswith("/"):
                failed_slices[spec] = {
                    "status": "error",
                    "reason": f"Missing symbol or line range in slice spec '{spec}'.",
                }
                continue
            if file_part not in docker_cache:
                staged_p, tmp_rt, _err_c, err_m, is_dir = fetch_fn(file_part)
                if tmp_rt is not None:
                    docker_tmp_roots.append(tmp_rt)
                if err_m or staged_p is None or is_dir:
                    docker_cache[file_part] = (None, err_m or "Target is a directory, expected a file")
                else:
                    docker_cache[file_part] = (staged_p, None)
            cached_p, cached_err = docker_cache[file_part]
            if cached_p is None:
                failed_slices[spec] = {
                    "status": "error",
                    "file": file_part,
                    "symbol": target_part,
                    "reason": cached_err or "Failed to fetch container file",
                }
                continue
            staged_spec = f"{cached_p}:{target_part}"
            rewritten_specs.append(staged_spec)
            spec_to_orig[staged_spec] = spec
            staged_to_uri[str(cached_p)] = file_part
            try:
                staged_to_uri[str(cached_p.resolve())] = file_part
            except OSError:
                pass

        res = (
            extract_batch_symbol_slices(rewritten_specs, root_dir=root_dir)
            if rewritten_specs
            else {"count": 0, "total_lines": 0, "slices": {}, "formatted": ""}
        )

        raw_slices_map = res.get("slices") if isinstance(res.get("slices"), dict) else {}
        remapped_slices: dict[str, Any] = {}
        for k, info in raw_slices_map.items():
            orig_k = spec_to_orig.get(k, k)
            if isinstance(info, dict):
                info_copy = dict(info)
                f_val = str(info_copy.get("file") or "")
                if f_val in staged_to_uri:
                    info_copy["file"] = staged_to_uri[f_val]
                remapped_slices[orig_k] = info_copy
            else:
                remapped_slices[orig_k] = info
        for fk, finfo in failed_slices.items():
            remapped_slices[fk] = finfo

        formatted = str(res.get("formatted") or "")
        for staged_str, orig_uri in sorted(staged_to_uri.items(), key=lambda kv: len(kv[0]), reverse=True):
            formatted = formatted.replace(staged_str, orig_uri)
        if failed_slices:
            err_lines = [f"[Error] {fk}: {fv.get('reason', 'error')}" for fk, fv in failed_slices.items()]
            formatted = (formatted + "\n" + "\n".join(err_lines)).strip()
        try:
            from whole_body_compute.redaction import redact_secrets

            formatted = redact_secrets(formatted)
        except Exception:
            pass

        out = dict(res)
        out["slices"] = remapped_slices
        out["formatted"] = formatted
        if failed_slices and not rewritten_specs:
            out["error"] = next(iter(failed_slices.values())).get("reason", "slice_failed")
        return out
    finally:
        for tmp_rt in docker_tmp_roots:
            shutil.rmtree(tmp_rt, ignore_errors=True)


def speculative_prescout(target_path: str | Path, query: str | None = None) -> bool:
    """Speculatively pre-digest a file in the background upon ast_slice_gate denial."""
    try:
        resolved = Path(os.path.expanduser(str(target_path))).resolve()
        if not resolved.is_file():
            return False

        try:
            sup = _pkg_attr("default_supervisor", default_supervisor)
            health = sup.check_health()
            if getattr(health, "should_throttle", False) or not getattr(health, "is_safe", True):
                return False
        except Exception:
            pass

        q_str = query or "Analyze this file, identify any errors or anomalies, and extract key functions/logic."
        fresh_fn = _pkg_attr("get_fresh_file_digest", get_fresh_file_digest)
        if fresh_fn(resolved, query_scope=_normalize_scout_query_scope(q_str)) is not None:
            return True
        if _normalize_scout_query_scope(q_str) != "default" and fresh_fn(resolved, query_scope="default") is not None:
            return True

        try:
            from whole_body_compute.shield import get_default_shield_db_path

            db_p = get_default_shield_db_path()
            if db_p.exists() and db_p.stat().st_size > 0:
                resolved_budget, resolved_max_chars = resolve_scout_budget(
                    resolved, q_str, budget="auto", max_tokens=None
                )
                raw_text = resolved.read_bytes()[:500_000].decode("utf-8", errors="replace")
                q_key = _build_scout_cache_key(raw_text, q_str, resolved_budget, resolved_max_chars)
                def_key = _build_scout_cache_key(raw_text, "::default", resolved_budget, resolved_max_chars)
                with connect_sqlite(db_p, readonly=True, busy_timeout_ms=1000) as conn:
                    row = conn.execute(
                        "SELECT 1 FROM scout_digest_cache WHERE cache_key = ? OR cache_key = ? LIMIT 1;",
                        (def_key, q_key),
                    ).fetchone()
                    if row:
                        return True
        except Exception:
            pass

        is_test = "PYTEST_CURRENT_TEST" in os.environ or wbc_bool_env("WBC_DISABLE_SPECULATIVE_SUBPROCESS")
        if is_test:
            def _in_thread():
                try:
                    scout_cls = _pkg_attr("ReconScout", None)
                    if scout_cls is None:
                        from .engine import ReconScout as scout_cls
                    scout_obj = scout_cls()
                    asyncio.run(scout_obj.scout(resolved, query=q_str, record_shield=False))
                except Exception:
                    pass

            th = threading.Thread(target=_in_thread, name="speculative-prescout", daemon=True)
            th.start()
            return True
        else:
            sub_mod = _pkg_attr("subprocess", subprocess)
            bg_env = os.environ.copy()
            bg_env["WBC_SPECULATIVE_PRESCOUT"] = "1"
            sub_mod.Popen(
                [sys.executable, "-m", "whole_body_compute.local.scout", str(resolved), "-q", q_str],
                env=bg_env,
                stdout=sub_mod.DEVNULL,
                stderr=sub_mod.DEVNULL,
                stdin=sub_mod.DEVNULL,
                start_new_session=True,
            )
            return True
    except Exception:
        return False


def build_reflex_features_impl(
    *,
    is_log_or_trace: bool,
    target_path: str | Path,
    raw_content: str,
    query: str,
    fallback_lines: int = 0,
) -> tuple[Any, Any]:
    from whole_body_compute.local.reflex_gate import (
        build_structural_signals,
        embed_for_reflex_gate,
    )

    t_str = str(target_path)
    is_log_or_test = bool(
        is_log_or_trace
        or Path(t_str).name.lower().startswith("test_")
        or Path(t_str).name.lower().endswith(("_test.py", ".test.ts", ".test.tsx", ".spec.ts", ".spec.js"))
        or "/tests/" in t_str.replace("\\", "/").lower()
        or t_str.replace("\\", "/").lower().startswith("tests/")
    )
    eff_lines = (
        max(1, raw_content.count("\n") + 1)
        if raw_content
        else max(1, int(fallback_lines))
    )
    sup = _pkg_attr("default_supervisor", default_supervisor)
    signals = build_structural_signals(
        target_path=t_str,
        raw_content=raw_content,
        query_or_hint=query,
        file_lines=eff_lines,
        is_test_or_log=is_log_or_test,
        supervisor=sup,
    )
    feats = embed_for_reflex_gate(f"{Path(t_str).suffix} | {query}", signals=signals)
    return signals, feats


def finalize_scout_result_impl(
    result: ScoutResult,
    *,
    target_path: str | Path,
    query: str,
    raw_content: str,
    is_log_or_trace: bool,
    resolved_budget: str,
    resolved_max_chars: int,
    max_tokens: int | None,
    record_shield: bool,
    end_run_cb: Any,
    rg_cache: dict[str, Any],
) -> ScoutResult:
    result.budget = resolved_budget
    result.max_chars = resolved_max_chars
    if (
        result.error is None
        and result.findings
        and (resolved_budget == "compact" or max_tokens is not None)
        and len(result.findings) > resolved_max_chars
    ):
        result.findings = result.findings[:resolved_max_chars]
        result.output_tokens = estimate_tokens(result.findings)
        if result.input_tokens_est > 0:
            result.tokens_saved = max(0, result.input_tokens_est - result.output_tokens)
            result.savings_pct = round((result.tokens_saved / max(1, result.input_tokens_est)) * 100, 1)

    effective_error = result.error
    if effective_error is None and _is_backend_error_response(result.findings):
        effective_error = (result.findings or "").strip()[:300]
        result.error = effective_error
        result.tokens_saved = 0
        result.savings_pct = 0.0

    capped_raw = max(0, int(result.input_tokens_est or 0))
    comp_out = max(1, int(result.output_tokens or 0))
    capped_saved = 0
    if effective_error is None and capped_raw > 0:
        try:
            from whole_body_compute.shield import get_harness_file_token_ceiling

            capped_raw = min(get_harness_file_token_ceiling(), capped_raw)
        except Exception:
            pass
        capped_saved = max(0, capped_raw - comp_out)

    try:
        from whole_body_compute.local.telemetry import record_hybrid_step

        record_hybrid_step(
            stage="local_scout",
            model_name=result.model_name,
            is_local=result.is_local,
            duration_ms=int(result.duration_seconds * 1000),
            input_tokens=result.input_tokens_est,
            output_tokens=result.output_tokens,
            tokens_saved=capped_saved,
            savings_pct=result.savings_pct,
            ingress_latency_ms=result.read_latency_ms,
            success=(effective_error is None),
            target=str(target_path),
        )
    except Exception:
        pass

    try:
        is_speculative_bg = wbc_bool_env("WBC_SPECULATIVE_PRESCOUT")
        if record_shield and not is_speculative_bg and effective_error is None and capped_saved > 0:
            from whole_body_compute.shield import record_shield_event

            scout_action_mode = (
                "reflex_graduated_escalate"
                if result.ingress_mode == "airlock_reflex_escalate"
                else ("warm_cache" if result.ingress_mode == "warm_digest_cache" else "local_exec")
            )
            record_shield_event(
                event_type="local_metal_scout",
                target=str(target_path),
                raw_tokens_est=capped_raw,
                compressed_tokens_est=comp_out,
                tokens_saved=capped_saved,
                secrets_blocked=0,
                latency_ms=round(float(result.duration_seconds) * 1000.0, 2),
                action_mode=scout_action_mode,
            )
    except Exception:
        pass

    try:
        _pkg_attr("default_supervisor", default_supervisor).maybe_opportunistic_reap()
    except Exception:
        pass

    try:
        if (
            record_shield
            and not wbc_bool_env("WBC_SPECULATIVE_PRESCOUT")
            and effective_error is None
            and (
                not os.environ.get("PYTEST_CURRENT_TEST")
                or wbc_bool_env("WBC_ENABLE_REFLEX_GATE_IN_TESTS")
                or wbc_env("WBC_DATA_DIR", strip=True) is not None
            )
        ):
            from whole_body_compute.local.reflex_gate import (
                get_default_reflex_gate,
                resolve_repo_key,
            )

            t_str = str(target_path)
            if rg_cache.get("feats") is None:
                sigs, feats = build_reflex_features_impl(
                    is_log_or_trace=is_log_or_trace,
                    target_path=target_path,
                    raw_content=raw_content,
                    query=query,
                    fallback_lines=max(1, int(result.input_tokens_est // 8)),
                )
                rg_cache["signals"], rg_cache["feats"] = sigs, feats
            get_default_reflex_gate().record_pending_scout(
                target_path=t_str,
                features=rg_cache["feats"],
                repo_key=resolve_repo_key(t_str),
            )
    except Exception:
        pass

    if end_run_cb is not None:
        end_run_cb(
            status=("pass" if effective_error is None else "error"),
            latency_ms=round(float(result.duration_seconds) * 1000.0, 2),
            valid_guardrail=(effective_error is None),
            tokens_saved_est=capped_saved,
            model=result.model_name,
            detail_ref={
                "target": str(target_path),
                "model": result.model_name,
                "ingress_mode": result.ingress_mode,
                "findings_preview": (result.findings or "")[:4000],
                "error": effective_error or "",
            },
        )
    return result
