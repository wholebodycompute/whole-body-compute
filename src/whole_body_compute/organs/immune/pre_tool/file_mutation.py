# ruff: noqa: BLE001, PIE810, SIM102
"""Layer 4a File Mutation Pre-Analysis (Part 1): guards, tactile snapshot, and machine-mark auto-heal."""

from __future__ import annotations

import ast
import hashlib
import os
import re
import textwrap
import threading
from pathlib import Path
from typing import Any

from whole_body_compute.integrations.tactile import (
    FileTactileSnapshot,
    capture_file_tactile_snapshot,
)
from whole_body_compute.organs.immune_hygiene import (
    _trigger_walken_machine_mark_callout,
    auto_heal_machine_marks,
)
from whole_body_compute.organs.immune_slicers import _FAST_SECRET_RE

from ..state import (
    _ALL_PATH_ALIAS_KEYS,
    _CC_PATH_ALIAS_KEYS,
    _TACTILE_SNAP_CACHE,
    _facade_mod,
    _is_sensitive_credential_path,
)
from ..streak_state import (
    _fast_resolve_path_and_lstat,
    _is_fast_skip_edit_offload,
    _record_daily_immune_metric,
)
from .context import PreToolContext
from .file_mutation_gates import evaluate_file_mutation_gates
from .plan_validator import is_plan_artifact_path

_FALLBACK_TACTILE_SNAP_LOCK = threading.Lock()

_WRITE_SECRET_AIRLOCK_RE = re.compile(
    r"(?:sk-(?:ant-|proj-)?[A-Za-z0-9_\-]{16,}"
    r"|(?:sk|rk)_live_[A-Za-z0-9]{12,}"
    r"|gh[pous]_[A-Za-z0-9]{20,}"
    r"|github_pat_[A-Za-z0-9_]{20,}"
    r"|xox[baprs]-[A-Za-z0-9\-]{10,}"
    r"|\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"
    r"|\bAIza[0-9A-Za-z_\-]{35}\b"
    r"|-----BEGIN[ A-Z0-9\-]*PRIVATE KEY-----)"
)


def _extract_added_mutation_text(tool_name: str, args: dict[str, Any]) -> str:
    """Collect newly written/replacement text segments from a file-mutation tool payload."""
    parts: list[str] = []
    for key in ("Content", "content", "new_source", "Replacement", "new_string"):
        val = args.get(key)
        if isinstance(val, str) and val:
            parts.append(val)
    for list_key in ("edits", "Edits"):
        raw_list = args.get(list_key)
        if isinstance(raw_list, list):
            for item in raw_list:
                if isinstance(item, dict):
                    for r_key in ("new_string", "Replacement"):
                        r_val = item.get(r_key)
                        if isinstance(r_val, str) and r_val:
                            parts.append(r_val)
    return "\n".join(parts)


def _is_live_secret_token(tok: str) -> bool:
    """Filter out obvious documentation placeholders (`sk-proj-xxxx`, `EXAMPLE`, `000000`)."""
    if tok.startswith("-----BEGIN"):
        return True
    upper = tok.upper()
    if any(p in upper for p in ("EXAMPLE", "PLACEHOLDER", "DUMMY", "REDACTED", "YOUR_", "XXXX", "000000")):
        return False
    tail = re.sub(r"^(?:sk-(?:ant-|proj-)?|(?:sk|rk)_live_|github_pat_|gh[pous]_|xox[baprs]-|AKIA|ASIA|AIza)", "", tok)
    return len(set(tail)) >= 4


def _get_tactile_snap_lock_and_max() -> tuple[threading.Lock, int]:
    mod = _facade_mod()
    lock = getattr(mod, "_TACTILE_SNAP_CACHE_LOCK", None) or _FALLBACK_TACTILE_SNAP_LOCK
    max_items = int(getattr(mod, "_MAX_TACTILE_SNAP_CACHE", 128) or 128)
    return lock, max_items


def _collect_patch_candidates_and_check_secrets(
    ctx: PreToolContext,
    all_write_candidates: list[str],
) -> None:
    args = ctx.args
    _patch_text_parts: list[str] = []
    for _pk in (
        "patch",
        "diff",
        "patch_text",
        "content",
        "Content",
        "new_string",
        "Replacement",
        "replace",
        "old_string",
        "Target",
    ):
        _pv = args.get(_pk)
        if isinstance(_pv, str) and _pv:
            _patch_text_parts.append(_pv)
    _patch_joined = "\n".join(_patch_text_parts)
    for _pm in re.finditer(
        r"(?m)^(?:---(?:\s+a/)?|\+\+\+(?:\s+b/)?|\*\*\*\s+(?:Update|Add|Delete)\s+File:\s*)([^\s\r\n]+)",
        _patch_joined,
    ):
        _ppath = _pm.group(1).strip().strip('"').strip("'")
        if _ppath and _ppath != "/dev/null" and _ppath not in all_write_candidates:
            all_write_candidates.append(_ppath)

    raw_path = all_write_candidates[0] if all_write_candidates else ""
    ctx.target_path_str = raw_path

    _patch_secret_hit = False
    try:
        from whole_body_compute.redaction import (
            contains_secret as _patch_contains_secret,
        )
    except Exception:
        _patch_contains_secret = None  # type: ignore[assignment]
    for _pv in args.values():
        if isinstance(_pv, str) and _pv:
            if (_patch_contains_secret and _patch_contains_secret(_pv)) or _FAST_SECRET_RE.search(_pv):
                _patch_secret_hit = True
                break
    if not _patch_secret_hit:
        for _cand_wp in all_write_candidates:
            _c_res_w, _ = _fast_resolve_path_and_lstat(_cand_wp)
            if _is_sensitive_credential_path(_cand_wp, resolved_path=_c_res_w):
                _patch_secret_hit = True
                break
            _nw = _cand_wp.replace("\\", "/")
            _nrw = (_c_res_w or "").replace("\\", "/")
            if "/.git/hooks/" in _nw or _nw.startswith(".git/hooks/") or "/.git/hooks/" in _nrw:
                ctx.decision = "deny"
                ctx.stage_triggered = 3
                ctx.reason = (
                    "Blood-Brain Barrier Self-Protection: Direct or symlinked mutation of `.git/hooks/` "
                    "via `patch` is forbidden."
                )
                break
    if _patch_secret_hit and ctx.decision != "deny":
        ctx.decision = "deny"
        ctx.stage_triggered = 3
        ctx.secrets_blocked_in_airlock += 1
        ctx.reason = (
            "Blood-Brain Barrier Secret Blindfold: Secrets or sensitive credential paths "
            "in `patch` payload are forbidden."
        )


def _auto_heal_write_or_edit_marks(ctx: PreToolContext, raw_path: str) -> None:
    args = ctx.args
    tool_name = ctx.tool_name
    if (
        ctx.decision != "deny"
        and not (
            raw_path.endswith("bin/body-immune-hook")
            or raw_path.endswith("bundled/body_immune_hook.sh")
            or raw_path.endswith("bin/body-immune-watchdog")
        )
    ):  # [direct-edit]
        is_prose_file = Path(raw_path).suffix.lower() in (".md", ".txt", ".rst", ".adoc", ".prompt")
        if tool_name in ("write_file", "Write", "NotebookEdit"):
            for c_key in ("Content", "content", "new_source"):
                if c_key in args:
                    raw_content = str(args.get(c_key) or "")
                    if not is_prose_file and raw_content.isascii() and "&" not in raw_content:
                        continue
                    mm_res = auto_heal_machine_marks(raw_content, file_path=raw_path, heal_lexical=is_prose_file)
                    if mm_res["total_healed"] > 0:
                        ctx.em_dash_healed += mm_res["total_healed"]
                        ctx.overwrite_args[c_key] = mm_res["text"]
                        v_trig = mm_res["triggers"][0] if mm_res["triggers"] else "typography_dash"
                        _trigger_walken_machine_mark_callout(vector=v_trig, snippet=raw_content)
        elif tool_name in ("edit_file", "Edit"):
            for r_key in ("Replacement", "new_string"):
                if r_key in args:
                    raw_repl = str(args.get(r_key) or "")
                    if not is_prose_file and raw_repl.isascii() and "&" not in raw_repl:
                        continue
                    mm_res = auto_heal_machine_marks(raw_repl, file_path=raw_path, heal_lexical=is_prose_file)
                    if mm_res["total_healed"] > 0:
                        ctx.em_dash_healed += mm_res["total_healed"]
                        ctx.overwrite_args[r_key] = mm_res["text"]
                        v_trig = mm_res["triggers"][0] if mm_res["triggers"] else "typography_dash"
                        _trigger_walken_machine_mark_callout(vector=v_trig, snippet=raw_repl)
        elif tool_name == "MultiEdit":
            raw_edits = args.get("edits")
            if isinstance(raw_edits, list):
                healed_edits: list[Any] = []
                cnt = 0
                first_trig = "typography_dash"
                for ed_item in raw_edits:
                    if isinstance(ed_item, dict):
                        new_ed = dict(ed_item)
                        for r_key in ("new_string", "Replacement"):
                            if r_key in new_ed and isinstance(new_ed[r_key], str):
                                if not is_prose_file and new_ed[r_key].isascii() and "&" not in new_ed[r_key]:
                                    continue
                                mm_ed = auto_heal_machine_marks(
                                    new_ed[r_key],
                                    file_path=raw_path,
                                    heal_lexical=is_prose_file,
                                )
                                if mm_ed["total_healed"] > 0:
                                    new_ed[r_key] = mm_ed["text"]
                                    cnt += mm_ed["total_healed"]
                                    if cnt == mm_ed["total_healed"] and mm_ed["triggers"]:
                                        first_trig = mm_ed["triggers"][0]
                        healed_edits.append(new_ed)
                    else:
                        healed_edits.append(ed_item)
                if cnt > 0:
                    ctx.em_dash_healed += cnt
                    ctx.overwrite_args["edits"] = healed_edits
                    _trigger_walken_machine_mark_callout(vector=first_trig, snippet=str(raw_edits))

    if ctx.em_dash_healed > 0:
        _record_daily_immune_metric(
            em_dashes_healed_delta=ctx.em_dash_healed,
            audit_log_path=ctx.audit_log_path,
        )
        ctx.reason = (
            f"Blood-Brain Barrier Auto-Heal: scrubbed {ctx.em_dash_healed} em-dash(es) "
            f"via PreToolUse overwrite (+ Walken Cowbell callout) [today: {ctx.em_dashes_healed_today + ctx.em_dash_healed} healed, 100% Free Forever]"
        )  # [direct-edit] em-dash auto heal tally


def handle_file_mutation(ctx: PreToolContext) -> None:
    """Pre-analysis for `edit_file`, `write_file`, `Edit`, `MultiEdit`, `Write`, `NotebookEdit`, `patch`."""
    tool_name = ctx.tool_name
    args = ctx.args
    _write_key_order = (
        _CC_PATH_ALIAS_KEYS
        if tool_name in ("Write", "Edit", "MultiEdit", "NotebookEdit")
        else _ALL_PATH_ALIAS_KEYS
    )
    _all_write_candidates = [
        str(args.get(_wk)).strip()
        for _wk in _write_key_order
        if isinstance(args.get(_wk), str) and str(args.get(_wk)).strip()
    ]
    if tool_name == "patch":
        _collect_patch_candidates_and_check_secrets(ctx, _all_write_candidates)
    else:
        raw_path = _all_write_candidates[0] if _all_write_candidates else ""
        ctx.target_path_str = raw_path

    raw_path = ctx.target_path_str
    if not raw_path:
        return

    fpath = Path(os.path.expanduser(raw_path))
    norm_write_path = raw_path.replace("\\", "/")
    resolved_write_path, _ = _fast_resolve_path_and_lstat(raw_path)
    ctx.resolved_target_path_for_state = resolved_write_path

    # Guard 0: Block direct or symlinked writes/edits across ALL path keys to sensitive credential paths & .git/hooks # [direct-edit]
    sens_write_hit = None
    git_hook_hit = False
    for _cand_wp in _all_write_candidates:
        _c_res_w, _ = _fast_resolve_path_and_lstat(_cand_wp)
        _h_w = _is_sensitive_credential_path(_cand_wp, resolved_path=_c_res_w)
        if _h_w:
            sens_write_hit = _h_w
            break
        _nw = _cand_wp.replace("\\", "/")
        _nrw = (_c_res_w or "").replace("\\", "/")
        if "/.git/hooks/" in _nw or _nw.startswith(".git/hooks/") or "/.git/hooks/" in _nrw:
            git_hook_hit = True
            break
    if sens_write_hit:
        ctx.decision = "deny"
        ctx.stage_triggered = 3
        ctx.secrets_blocked_in_airlock += 1
        ctx.reason = (
            f"Blood-Brain Barrier Secret Blindfold: Direct or symlinked mutation of sensitive credential file "
            f"(`{sens_write_hit}`) is forbidden."
        )
    elif git_hook_hit:
        ctx.decision = "deny"
        ctx.stage_triggered = 3
        ctx.reason = "Blood-Brain Barrier Self-Protection: Direct or symlinked mutation of `.git/hooks/` is forbidden."

    # Guard 1: Block ad-hoc remediation / patch scripts in scripts/  # [direct-edit]
    if tool_name in ("write_file", "Write") and re.search(
        r"(?i)(?:^|/)scripts/(?:remediate_|solve_|fix_|rebuild_|final_pass|surgical_|execute_all_orders_recut|finish_recut|finalize_recut)[^/]*\.py$",
        norm_write_path,
    ):
        ctx.decision = "deny"
        ctx.stage_triggered = 1
        ctx.context_gate_triggered = True
        ctx.reason = (
            "Blood-Brain Barrier Canonical Pipeline Gate: Creating ad-hoc remediation scripts in scripts/ is forbidden. "
            "Fix canonical scripts/stage_order.py, utils/evidence_parser.py, or utils/institutional_workbook_engine.py and run scripts/stage_order.py."
        )

    # Guard 2: Block hardcoded order-ID exemptions in preflight_nfe_gate.py / nfe_clone_audit.py  # [direct-edit]
    if fpath.name in ("preflight_nfe_gate.py", "nfe_clone_audit.py"):
        new_text_parts = [
            str(args.get(k) or "")
            for k in ("Content", "content", "new_source", "Replacement", "new_string")
            if k in args
        ]
        if isinstance(args.get("edits"), list):
            for ed_item in args["edits"]:
                if isinstance(ed_item, dict):
                    new_text_parts.append(str(ed_item.get("new_string") or ed_item.get("Replacement") or ""))
        new_text = "\n".join(new_text_parts)
        if re.search(r"\bis_order_\d+\b", new_text):
            ctx.decision = "deny"
            ctx.stage_triggered = 1
            ctx.context_gate_triggered = True
            ctx.reason = (
                "Blood-Brain Barrier Institutional QA Gate: Hardcoded order-ID exemptions (is_order_<N>) "
                "in preflight_nfe_gate.py / nfe_clone_audit.py are forbidden."
            )

    # Guard 3: Block newly introduced hardcoded live vendor API keys / PEM private keys in non-test writes/edits
    if ctx.decision != "deny" and tool_name in (
        "write_file",
        "edit_file",
        "Write",
        "Edit",
        "MultiEdit",
        "NotebookEdit",
    ):
        low_fname = fpath.name.lower()
        norm_low = norm_write_path.lower()
        is_test_target = (
            low_fname.startswith("test_")
            or low_fname.endswith(("_test.py", ".test.ts", ".test.tsx", ".test.js", ".spec.ts", ".spec.js"))
            or "/tests/" in norm_low
            or norm_low.startswith("tests/")
        )
        if not is_test_target:
            added_text = _extract_added_mutation_text(tool_name, args)
            if added_text:
                cand_secrets = [
                    m.group(0)
                    for m in _WRITE_SECRET_AIRLOCK_RE.finditer(added_text)
                    if _is_live_secret_token(m.group(0))
                ]
                if cand_secrets:
                    existing_text = ""
                    if fpath.is_file():
                        try:
                            if fpath.stat().st_size <= 512_000:
                                existing_text = fpath.read_text(encoding="utf-8", errors="ignore")
                        except OSError:
                            existing_text = ""
                    new_secrets = [tok for tok in cand_secrets if tok not in existing_text]
                    if new_secrets:
                        ctx.decision = "deny"
                        ctx.stage_triggered = 3
                        ctx.secrets_blocked_in_airlock += len(new_secrets)
                        ctx.reason = (
                            "Blood-Brain Barrier Secret Airlock: Hardcoded live vendor credential or private key "
                            f"in `{fpath.name}` is forbidden. Load secrets from environment variables instead."
                        )

    parent_code = ""
    raw_bytes = b""
    parent_py_tree: ast.AST | None = None
    is_py_edit_target = fpath.suffix.lower() == ".py"
    _edit_st: os.stat_result | None = None
    _fast_skip_edit, _fast_skip_reason = (
        _is_fast_skip_edit_offload(tool_name, raw_path, args)
        if ctx.decision != "deny" and not sens_write_hit and not git_hook_hit
        else (False, "")
    )
    if _fast_skip_edit and is_plan_artifact_path(raw_path, args):
        _fast_skip_edit, _fast_skip_reason = False, ""
    ctx.fast_skip_edit = _fast_skip_edit

    if not _fast_skip_edit and fpath.is_file():
        try:
            _edit_st = fpath.stat()
            raw_bytes = fpath.read_bytes()
            ctx.pre_sha256 = hashlib.sha256(raw_bytes).hexdigest()[:16]
            parent_code = raw_bytes.decode("utf-8", errors="replace")
            if (
                os.environ.get("WBC_ROUTER_SHADOW") != "0"
                and len(parent_code) <= 120_000
                and not sens_write_hit
                and not git_hook_hit
            ):
                ctx.pre_edit_code_for_shadow = parent_code
        except Exception:
            parent_code = ""
    if not _fast_skip_edit and is_py_edit_target and parent_code.strip():
        try:
            parent_py_tree = ast.parse(parent_code)
        except Exception:
            parent_py_tree = None

    _norm_w_key = resolved_write_path or str(fpath)
    _snap_lock, _max_snap_cache = _get_tactile_snap_lock_and_max()
    if not _fast_skip_edit and _edit_st is not None:
        with _snap_lock:
            ctx.pre_file_snap = _TACTILE_SNAP_CACHE.get((_norm_w_key, _edit_st.st_mtime_ns, _edit_st.st_size))
        if ctx.pre_file_snap is None:
            _conv_churn = ctx.loaded_streak_state.get(ctx.conv_id or "local") or {}
            if isinstance(_conv_churn, dict):
                _t_entry = (_conv_churn.get("tactile_churn") or {}).get(_norm_w_key)
                if (
                    isinstance(_t_entry, dict)
                    and _t_entry.get("last_mtime_ns") == _edit_st.st_mtime_ns
                    and _t_entry.get("last_size_bytes") == _edit_st.st_size
                    and _t_entry.get("last_sha256") == ctx.pre_sha256
                ):
                    ctx.pre_file_snap = FileTactileSnapshot(
                        file_path=str(fpath),
                        exists=True,
                        sha256=ctx.pre_sha256,
                        size_bytes=_edit_st.st_size,
                        ast_syntax_valid=True,
                        ast_digest=str(_t_entry.get("last_ast_digest", "")),
                        topology_digest=str(_t_entry.get("last_topology_digest", "")),
                        symbol_count=int(_t_entry.get("last_symbol_count", 0)),
                        assert_count=int(_t_entry.get("last_assert_count", 0)),
                        tautological_asserts=int(_t_entry.get("last_tautological_asserts", 0)),
                        test_funcs=list(_t_entry.get("last_test_funcs") or []),
                        latency_ms=0.0,
                    )
    if not _fast_skip_edit and ctx.pre_file_snap is None:
        ctx.pre_file_snap = capture_file_tactile_snapshot(
            fpath,
            raw_text=parent_code,
            raw_bytes=raw_bytes,
            pre_parsed_tree=parent_py_tree,
        )
        if _edit_st is not None:
            with _snap_lock:
                if len(_TACTILE_SNAP_CACHE) >= _max_snap_cache:
                    _TACTILE_SNAP_CACHE.pop(next(iter(_TACTILE_SNAP_CACHE)))
                _TACTILE_SNAP_CACHE[(_norm_w_key, _edit_st.st_mtime_ns, _edit_st.st_size)] = ctx.pre_file_snap

    _auto_heal_write_or_edit_marks(ctx, raw_path)

    is_shell_hook = (
        raw_path.endswith(".sh")
        or Path(raw_path).name in ("body-immune-hook", "body-immune-watchdog")
        or "/bin/body-" in raw_path
        or raw_path.startswith("bin/body-")
    )

    cand_code = parent_code
    cand_py_tree: ast.AST | None = None
    cand_py_parse_checked = False
    if ctx.decision != "deny" and not _fast_skip_edit:  # [direct-edit]
        tactile_cand_code = parent_code
        if tool_name in ("write_file", "Write", "NotebookEdit"):
            c_key = (
                "content"
                if ("content" in args or "content" in ctx.overwrite_args)
                else ("new_source" if ("new_source" in args or "new_source" in ctx.overwrite_args) else "Content")
            )
            effective_content = str(ctx.overwrite_args.get(c_key, args.get(c_key) or ""))
            cand_code = parent_code + effective_content if args.get("Append") else effective_content
            tactile_cand_code = cand_code
        elif tool_name == "MultiEdit":
            edits_list = ctx.overwrite_args.get("edits", args.get("edits") or [])
            cand_code = parent_code
            tactile_cand_code = parent_code
            if isinstance(edits_list, list):
                for ed in edits_list:
                    if not isinstance(ed, dict):
                        continue
                    old_s = str(ed.get("old_string") or ed.get("Target") or "")
                    new_s = str(ed.get("new_string") or ed.get("Replacement") or "")
                    if old_s and old_s in cand_code:
                        cand_code = cand_code.replace(old_s, new_s)
                    elif new_s:
                        cand_code = cand_code + "\n" + textwrap.dedent(new_s)
                    if old_s and old_s in tactile_cand_code:
                        tactile_cand_code = tactile_cand_code.replace(old_s, new_s)
        else:
            r_key = (
                "new_string"
                if ("new_string" in args or "new_string" in ctx.overwrite_args)
                else "Replacement"
            )
            t_key = "old_string" if "old_string" in args else "Target"
            effective_repl = str(ctx.overwrite_args.get(r_key, args.get(r_key) or ""))
            target_str = str(args.get(t_key) or "")
            if target_str and target_str in parent_code:
                cand_code = parent_code.replace(target_str, effective_repl)
                tactile_cand_code = cand_code
            else:
                cand_code = parent_code + "\n" + textwrap.dedent(effective_repl)
                tactile_cand_code = parent_code if (target_str and parent_code) else cand_code

        if is_py_edit_target:
            cand_py_parse_checked = True
            if cand_code is parent_code or cand_code == parent_code:
                cand_py_tree = parent_py_tree
            elif cand_code.strip():
                try:
                    cand_py_tree = ast.parse(cand_code)
                except Exception:
                    cand_py_tree = None
        tactile_py_tree: ast.AST | None = None
        if is_py_edit_target:
            if tactile_cand_code is cand_code:
                tactile_py_tree = cand_py_tree
            elif tactile_cand_code is parent_code:
                tactile_py_tree = parent_py_tree
        if tactile_cand_code is parent_code and ctx.pre_file_snap is not None:
            ctx.cand_file_snap = ctx.pre_file_snap
        else:
            ctx.cand_file_snap = capture_file_tactile_snapshot(
                fpath,
                raw_text=tactile_cand_code,
                pre_parsed_tree=tactile_py_tree,
            )

    evaluate_file_mutation_gates(
        ctx=ctx,
        raw_path=raw_path,
        fpath=fpath,
        parent_code=parent_code,
        cand_code=cand_code,
        parent_py_tree=parent_py_tree,
        cand_py_tree=cand_py_tree,
        is_py_edit_target=is_py_edit_target,
        cand_py_parse_checked=cand_py_parse_checked,
        is_shell_hook=is_shell_hook,
        sens_write_hit=sens_write_hit,
        git_hook_hit=git_hook_hit,
    )
