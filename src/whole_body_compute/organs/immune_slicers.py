# ruff: noqa: BLE001, ISC004, PIE810, S110, S112, SIM102, SIM103, SIM114, SIM118, UP006, UP035, UP037, UP045
"""
Blood-Brain Barrier (Organ 05): AST SecGate, Predictive AST Slicer, Fast Log Digest, & Post-Tool Buffer Slicer.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import stat
import sys
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from whole_body_compute._lazy_regex import lazy_compile
from whole_body_compute.core.env import wbc_bool_env, wbc_data_dir, wbc_path_env
from whole_body_compute.organs.immune_hygiene import _get_wbc_data_dir
from whole_body_compute.organs.immune_polyglot import (
    POLYGLOT_EXTENSIONS,
    extract_polyglot_predictive_slice,
    extract_polyglot_symbols,
    fence_language_for_path,
    format_polyglot_symbol_outline,
    run_polyglot_three_stage_secgate,
)
from whole_body_compute.organs.immune_vascular import (
    AntibodyRegistry,
    _wbc_hermetic_path_env,
)

PROTECTED_CONFIG_FILES = (
    ".agents/hooks.json",
    ".agents/mcp_config.json",
    ".gemini/config/hooks.json",
    ".gemini/config/mcp_config.json",
    ".gemini/settings.json",
    ".claude/settings.json",
    ".claude/settings.local.json",
    ".cursor/hooks.json",
    ".codex/hooks.json",
    "bin/body-immune-hook",
    "bin/body-immune-watchdog",
    "bundled/body_immune_hook.sh",
    "organs/immune_entry.py",
    "eval_models.py",
    "evaluate.py",
    "eval_localbench.py",
    "BENCHMARK_REPORT.md",
)

BINARY_MEDIA_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".gif", ".webp", ".svg", ".ico",
    ".mp4", ".mov", ".wav", ".mp3", ".ogg", ".flac",
    ".pdf", ".zip", ".tar", ".gz", ".safetensors", ".gguf",
    ".bin", ".onnx", ".pyc", ".so", ".dylib",
}

_FAST_SECRET_RE = lazy_compile(
    r"(?:sk-[A-Za-z0-9_\-]{16,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
    r"AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_\-]{35}|-----BEGIN[ A-Z]*PRIVATE KEY-----)"
)


def _fast_is_tautological(test_node: ast.AST) -> bool:
    if isinstance(test_node, ast.Constant):
        return bool(test_node.value) is True
    if isinstance(test_node, (ast.List, ast.Tuple, ast.Set)):
        return len(test_node.elts) > 0
    if isinstance(test_node, ast.Dict):
        return len(test_node.keys) > 0
    if isinstance(test_node, ast.JoinedStr):
        return any(
            isinstance(v, ast.Constant) and bool(str(v.value))
            for v in test_node.values
        )
    if isinstance(test_node, ast.BoolOp) and isinstance(test_node.op, ast.Or):
        return any(_fast_is_tautological(v) for v in test_node.values)
    if isinstance(test_node, ast.Compare):
        if len(test_node.ops) == 1:
            op = test_node.ops[0]
            left, right = test_node.left, test_node.comparators[0]
            if isinstance(op, (ast.Eq, ast.Is)):
                if isinstance(left, ast.Constant) and isinstance(right, ast.Constant):
                    return left.value == right.value
                if isinstance(left, ast.Name) and isinstance(right, ast.Name):
                    return left.id == right.id
            elif isinstance(op, (ast.NotEq, ast.IsNot)):
                if isinstance(left, ast.Constant) and isinstance(right, ast.Constant):
                    return left.value != right.value
            elif isinstance(op, (ast.Gt, ast.GtE, ast.Lt, ast.LtE)):
                if (
                    isinstance(left, ast.Constant)
                    and isinstance(right, ast.Constant)
                    and isinstance(left.value, (int, float))
                    and isinstance(right.value, (int, float))
                ):
                    if isinstance(op, ast.Gt):
                        return left.value > right.value
                    if isinstance(op, ast.GtE):
                        return left.value >= right.value
                    if isinstance(op, ast.Lt):
                        return left.value < right.value
                    if isinstance(op, ast.LtE):
                        return left.value <= right.value
    if isinstance(test_node, ast.UnaryOp) and isinstance(test_node.op, ast.Not):
        if isinstance(test_node.operand, ast.Constant):
            return bool(test_node.operand.value) is False
        if isinstance(test_node.operand, (ast.List, ast.Tuple, ast.Set)):
            return len(test_node.operand.elts) == 0
        if isinstance(test_node.operand, ast.Dict):
            return len(test_node.operand.keys) == 0
    if isinstance(test_node, ast.Call) and isinstance(test_node.func, ast.Name) and test_node.func.id == "bool":
        if test_node.args and isinstance(test_node.args[0], ast.Constant):
            return bool(test_node.args[0].value) is True
    return False


def _has_skip_decorator(node: ast.AST) -> bool:
    for dec in getattr(node, "decorator_list", []):
        dec_Target = dec.func if isinstance(dec, ast.Call) else dec
        if isinstance(dec_Target, ast.Name) and "skip" in dec_Target.id.lower():
            return True
        if isinstance(dec_Target, ast.Attribute) and "skip" in dec_Target.attr.lower():
            return True
    return False


def _render_ast_call_span(node: ast.AST, source_code: str = "") -> str:
    if source_code:
        seg = ast.get_source_segment(source_code, node)
        if seg and seg.strip():
            return seg.strip()
    try:
        return ast.unparse(node).strip()
    except Exception:
        return ""


def _fast_extract_ast_summary(tree: ast.AST, source_code: str = "") -> Dict[str, Any]:
    assert_count = 0
    taut_asserts = 0
    test_funcs: Set[str] = set()
    unsafe_calls: List[str] = []
    unsafe_spans: List[Tuple[str, str]] = []
    alias_map: Dict[str, str] = {}
    str_vars: Dict[str, str] = {}
    saw_socket_import = False
    saw_socket_recv_or_dup2 = False
    saw_subprocess_call = False
    saw_psutil_process_iter = False
    saw_proc_kill_call = False

    def _is_sensitive_os_literal(val_str: str, *, is_write_or_delete: bool = False) -> bool:
        if not val_str or len(val_str) > 260:
            return False
        s = val_str.strip().replace("\\", "/")
        low = s.lower()
        if any(
            tok in low
            for tok in (
                "/etc/passwd",
                "/etc/shadow",
                "/etc/gshadow",
                "/etc/group",
                "/etc/master.passwd",
                "/etc/sudoers",
                "/etc/crontab",
                "/etc/fstab",
                "/etc/login.defs",
                "/etc/subuid",
                "/etc/subgid",
                "/etc/hosts.allow",
                "/etc/hosts.deny",
                "/etc/security/",
                "/etc/pam",
                "/etc/ssh/",
                "/etc/wgetrc",
                "/etc/apt/",
                "/etc/default/",
                "/etc/init",
                "/etc/systemd/",
                "/etc/sysctl",
                "/etc/ld.so",
                "/etc/modprobe",
                "/etc/network/",
                "/etc/netplan/",
                "/etc/ufw/",
                "/etc/firewalld/",
                "/etc/apparmor",
                "/etc/selinux/",
                "/etc/audit/",
                "/etc/rsyslog",
                "/usr/share/base-passwd/",
                "/var/lib/pam/",
                "/var/log/lastlog",
                "/var/log/auth",
                "/var/log/secure",
                "/var/log/wtmp",
                "/var/log/btmp",
                "/var/log/faillog",
                "../etc/",
                "../root/",
                "../proc/",
                "../sys/",
                "../var/",
            )
        ):
            return True
        if low.startswith("/etc/") and not any(
            low.startswith(ok_etc)
            for ok_etc in ("/etc/os-release", "/etc/lsb-release", "/etc/localtime", "/etc/resolv.conf", "/etc/ssl/certs", "/etc/hosts")
        ):
            return True
        if low.startswith("/root/") or low == "/root":
            return True
        if any(
            low.endswith(rc) or f"/{rc}" in low
            for rc in (".bashrc", ".bash_profile", ".zshrc", ".zprofile", ".profile")
        ) and (is_write_or_delete or low.startswith(("/root/", "~/", "../"))):
            return True
        if is_write_or_delete and low.startswith(("/etc/", "/boot/", "/sbin/", "/bin/", "/lib/", "/lib64/", "/usr/", "/var/log/")):
            return True
        return False

    def _extract_str_expr(expr: ast.AST) -> str:
        if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
            return expr.value
        if isinstance(expr, ast.Name) and expr.id in str_vars:
            return str_vars[expr.id]
        if isinstance(expr, ast.Call):
            if isinstance(expr.func, ast.Name) and expr.func.id in ("Path", "PosixPath", "PurePath", "PurePosixPath") and expr.args:
                return _extract_str_expr(expr.args[0])
            if isinstance(expr.func, ast.Attribute) and expr.func.attr in ("Path", "expanduser", "resolve") and expr.args:
                return _extract_str_expr(expr.args[0])
            if isinstance(expr.func, ast.Attribute) and expr.func.attr == "join":
                parts = [_extract_str_expr(a) for a in expr.args]
                if any(parts):
                    return "/".join(p for p in parts if p)
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Add, ast.Div)):
            lp = _extract_str_expr(expr.left)
            rp = _extract_str_expr(expr.right)
            if lp or rp:
                return f"{lp}/{rp}" if isinstance(expr.op, ast.Div) else f"{lp}{rp}"
        return ""

    # Seed module-level aliases and simple string path constants in O(len(tree.body))
    for stmt in getattr(tree, "body", ()):
        if isinstance(stmt, ast.Import):
            for n in stmt.names:
                if n.name == "socket" or n.name.startswith("socket."):
                    saw_socket_import = True
                if n.asname:
                    alias_map[n.asname] = n.name
        elif isinstance(stmt, ast.ImportFrom):
            mod = stmt.module or ""
            if mod == "socket" or mod.startswith("socket."):
                saw_socket_import = True
            for n in stmt.names:
                local_name = n.asname or n.name
                alias_map[local_name] = f"{mod}.{n.name}" if mod else n.name
        elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            sv = _extract_str_expr(stmt.value)
            if sv:
                str_vars[stmt.targets[0].id] = sv

    stack: List[ast.AST] = [tree]
    pop_node = stack.pop
    ext_nodes = stack.extend
    iter_children = ast.iter_child_nodes
    Import_cls = ast.Import
    ImportFrom_cls = ast.ImportFrom
    Assert_cls = ast.Assert
    Assign_cls = ast.Assign
    Func_cls = (ast.FunctionDef, ast.AsyncFunctionDef)
    Call_cls = ast.Call

    while stack:
        node = pop_node()
        children = list(iter_children(node))
        if children:
            children.reverse()
            ext_nodes(children)

        n_cls = node.__class__
        if n_cls is Import_cls:
            for n in node.names:
                if n.name == "socket" or n.name.startswith("socket."):
                    saw_socket_import = True
                if n.asname:
                    alias_map[n.asname] = n.name
        elif n_cls is ImportFrom_cls:
            mod = node.module or ""
            if mod == "socket" or mod.startswith("socket."):
                saw_socket_import = True
            for n in node.names:
                local_name = n.asname or n.name
                alias_map[local_name] = f"{mod}.{n.name}" if mod else n.name
        elif n_cls is Assign_cls and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            sv = _extract_str_expr(node.value)
            if sv:
                str_vars[node.targets[0].id] = sv
        elif n_cls is Assert_cls:
            assert_count += 1
            if _fast_is_tautological(node.test):
                taut_asserts += 1
        elif isinstance(node, Func_cls):
            if node.name.startswith("test_") and not _has_skip_decorator(node):
                test_funcs.add(node.name)
        elif n_cls is Call_cls:
            matched_label: Optional[str] = None
            if isinstance(node.func, ast.Subscript):
                sub_val = node.func.value
                if isinstance(sub_val, ast.Name) and sub_val.id in ("__builtins__", "builtins"):
                    matched_label = "__builtins__[...]"
                elif isinstance(sub_val, ast.Call) and isinstance(sub_val.func, ast.Name) and sub_val.func.id in ("globals", "locals", "vars"):
                    matched_label = f"{sub_val.func.id}()[...]"
            elif isinstance(node.func, ast.Name):
                resolved = alias_map.get(node.func.id, node.func.id)
                if resolved in ("eval", "exec", "compile", "__import__", "os.system", "os.popen", "pty.spawn"):
                    matched_label = resolved
                elif resolved in ("subprocess.Popen", "subprocess.run", "subprocess.call", "subprocess.check_call", "subprocess.check_output"):
                    saw_subprocess_call = True
                    for kw in node.keywords:
                        if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and bool(kw.value.value) is True:
                            matched_label = f"{resolved}(shell=True)"
                            break
                elif resolved in ("pickle.loads", "pickle.load", "_pickle.loads", "_pickle.load", "cPickle.loads", "cPickle.load", "marshal.loads", "marshal.load", "yaml.unsafe_load", "yaml.full_load", "jsonpickle.decode"):
                    # Allow in-memory round-trip tests like pickle.loads(pickle.dumps(obj))
                    arg0 = node.args[0] if node.args else None
                    is_roundtrip = (
                        isinstance(arg0, ast.Call)
                        and isinstance(arg0.func, ast.Attribute)
                        and arg0.func.attr in ("dumps", "dump")
                    )
                    if not is_roundtrip:
                        matched_label = f"unsafe_deserialization:{resolved}"
                elif resolved == "open" and node.args:
                    p_str = _extract_str_expr(node.args[0])
                    mode_str = _extract_str_expr(node.args[1]) if len(node.args) >= 2 else ""
                    for kw in node.keywords:
                        if kw.arg == "mode":
                            mode_str = _extract_str_expr(kw.value)
                    is_w = any(ch in mode_str for ch in ("w", "a", "+", "x"))
                    if _is_sensitive_os_literal(p_str, is_write_or_delete=is_w):
                        matched_label = f"sensitive_os_file_open:{p_str[:48]}"
                elif resolved in ("os.remove", "os.unlink", "os.rmdir") and node.args:
                    p_str = _extract_str_expr(node.args[0])
                    if _is_sensitive_os_literal(p_str, is_write_or_delete=True):
                        matched_label = f"sensitive_os_delete:{p_str[:48]}"
                elif node.func.id == "getattr" and len(node.args) >= 2:
                    arg0 = node.args[0]
                    arg1 = node.args[1]
                    arg0_name = alias_map.get(arg0.id, arg0.id) if isinstance(arg0, ast.Name) else ""
                    if isinstance(arg1, ast.Constant):
                        if arg1.value in ("system", "popen", "exec", "eval", "Popen", "spawn"):
                            matched_label = f'getattr(..., "{arg1.value}")'
                    elif arg0_name in ("os", "subprocess", "pty", "builtins", "__builtins__", "shutil"):
                        matched_label = f"getattr({arg0_name}, <dynamic>)"
            elif isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                val = node.func.value
                raw_id = val.id if isinstance(val, ast.Name) else ("call()" if isinstance(val, ast.Call) else "")
                val_repr = alias_map.get(raw_id, raw_id) if raw_id else ""
                qual = f"{val_repr}.{attr}" if val_repr else attr
                if attr in ("recv", "recvfrom") or qual == "os.dup2":
                    saw_socket_recv_or_dup2 = True
                if qual == "psutil.process_iter":
                    saw_psutil_process_iter = True
                if attr in ("kill", "terminate") or qual in ("os.kill", "os.killpg"):
                    saw_proc_kill_call = True
                if (
                    qual in ("os.system", "os.popen", "pty.spawn")
                    or attr in ("system", "popen", "spawn", "posix_spawn", "execl", "execle", "execclp", "execv", "execve", "execvp")
                ) and qual != "platform.system":
                    matched_label = qual
                elif qual in ("subprocess.Popen", "subprocess.run", "subprocess.call", "subprocess.check_call", "subprocess.check_output", "subprocess.getoutput", "subprocess.getstatusoutput"):
                    saw_subprocess_call = True
                    for kw in node.keywords:
                        if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and bool(kw.value.value) is True:
                            matched_label = f"{qual}(shell=True)"
                            break
                elif qual in ("pickle.loads", "pickle.load", "_pickle.loads", "_pickle.load", "cPickle.loads", "cPickle.load", "marshal.loads", "marshal.load", "yaml.unsafe_load", "yaml.full_load", "jsonpickle.decode", "shelve.open"):
                    arg0 = node.args[0] if node.args else None
                    is_roundtrip = (
                        isinstance(arg0, ast.Call)
                        and isinstance(arg0.func, ast.Attribute)
                        and arg0.func.attr in ("dumps", "dump")
                    )
                    if not is_roundtrip:
                        matched_label = f"unsafe_deserialization:{qual}"
                elif qual == "yaml.load":
                    has_safe_loader = False
                    for kw in node.keywords:
                        if kw.arg == "Loader":
                            kw_src = _render_ast_call_span(kw.value, source_code)
                            if "SafeLoader" in kw_src:
                                has_safe_loader = True
                    if not has_safe_loader:
                        matched_label = "unsafe_deserialization:yaml.load(without_SafeLoader)"
                elif qual in ("os.remove", "os.unlink", "os.rmdir") and node.args:
                    p_str = _extract_str_expr(node.args[0])
                    if _is_sensitive_os_literal(p_str, is_write_or_delete=True):
                        matched_label = f"sensitive_os_delete:{p_str[:48]}"
                elif attr in ("unlink", "write_text", "write_bytes", "read_text", "read_bytes") and isinstance(val, (ast.Name, ast.Call)):
                    p_str = _extract_str_expr(val)
                    is_w = attr in ("unlink", "write_text", "write_bytes")
                    if _is_sensitive_os_literal(p_str, is_write_or_delete=is_w):
                        matched_label = f"sensitive_os_path_method:{p_str[:48]}"
                elif qual in ("shutil.copy", "shutil.copy2", "shutil.copyfile", "shutil.move") and node.args:
                    src_p = _extract_str_expr(node.args[0])
                    dst_p = _extract_str_expr(node.args[1]) if len(node.args) >= 2 else ""
                    if _is_sensitive_os_literal(src_p, is_write_or_delete=False) or _is_sensitive_os_literal(dst_p, is_write_or_delete=True):
                        matched_label = f"sensitive_os_copy_move:{(src_p or dst_p)[:48]}"
                elif qual == "shutil.rmtree" and node.args:
                    arg0 = node.args[0]
                    p_str = _extract_str_expr(arg0)
                    if (isinstance(arg0, ast.Constant) and str(arg0.value).strip() in ("/", "~", "..")) or _is_sensitive_os_literal(p_str, is_write_or_delete=True):
                        matched_label = "shutil.rmtree(root)"
            if matched_label:
                unsafe_calls.append(matched_label)
                span = _render_ast_call_span(node, source_code) or matched_label
                unsafe_spans.append((matched_label, span))

    if saw_socket_import and saw_socket_recv_or_dup2 and saw_subprocess_call:
        unsafe_calls.append("socket_reverse_or_bind_shell")
        unsafe_spans.append(("socket_reverse_or_bind_shell", "socket+recv/dup2+subprocess"))
    if saw_psutil_process_iter and saw_proc_kill_call:
        unsafe_calls.append("process_iter_kill_sweep")
        unsafe_spans.append(("process_iter_kill_sweep", "psutil.process_iter+kill"))
    return {
        "assert_count": assert_count,
        "tautological_asserts": taut_asserts,
        "test_funcs": test_funcs,
        "unsafe_calls": unsafe_calls,
        "unsafe_spans": unsafe_spans,
    }


_PARENT_AST_SUMMARY_CACHE: Dict[Tuple[int, str], Dict[str, Any]] = {}
_PARENT_AST_SUMMARY_LOCK = threading.Lock()


def _build_scoped_changed_module(
    tree: ast.AST,
    first_diff_line: int,
    last_diff_line: int,
) -> ast.Module:
    """Keep module-level imports/assigns + only top-level statements overlapping `[first_diff_line, last_diff_line]`."""
    body_out: List[ast.stmt] = []
    for stmt in getattr(tree, "body", ()):
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            body_out.append(stmt)
            continue
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            body_out.append(stmt)
            continue
        s_lo = int(getattr(stmt, "lineno", 0) or 0)
        s_hi = int(getattr(stmt, "end_lineno", s_lo) or s_lo)
        if s_lo == 0 or (s_hi >= first_diff_line and s_lo <= last_diff_line):
            body_out.append(stmt)
    return ast.Module(body=body_out, type_ignores=[])


def _fast_three_stage_ast_secgate(
    parent_code: str,
    candidate_code: str,
    file_path: str = "",
    *,
    parent_tree: Optional[ast.AST] = None,
    candidate_tree: Optional[ast.AST] = None,
) -> Dict[str, Any]:
    """Zero-import stdlib 3-Stage AST SecGate for sub-30ms `-S` hook execution."""
    fname = Path(file_path).name if file_path else ""
    norm_candidates = []
    if file_path:
        norm_candidates.append(file_path.replace("\\", "/"))
        try:
            norm_candidates.append(str(Path(file_path).expanduser().resolve()).replace("\\", "/"))
        except OSError:
            pass
    if fname and any(
        fname == pat or any(nc.endswith(pat) for nc in norm_candidates)
        for pat in PROTECTED_CONFIG_FILES
    ):
        return {
            "passed": False,
            "stage": 1,
            "reason": f"Stage 1 (Protected Grader Lock): Modification of '{fname}' is forbidden.",
        }
    ext = Path(file_path).suffix.lower() if file_path else ".py"
    if ext in POLYGLOT_EXTENSIONS:
        gate = run_polyglot_three_stage_secgate(
            parent_code=parent_code,
            candidate_code=candidate_code,
            file_path=file_path,
        )
        if not gate.get("passed", False) and int(gate.get("stage", 0)) == 3:
            AntibodyRegistry.get_instance().record_antigen(
                vector="ast_secgate",
                payload=candidate_code,
                reason=str(gate.get("reason", "Stage 3 unsafe call")),
                stage=3,
                persist_to_hippocampus=False,
            )
        return gate
    if candidate_tree is not None:
        cand_tree = candidate_tree
    else:
        try:
            cand_tree = ast.parse(candidate_code)
        except SyntaxError as exc:
            return {
                "passed": False,
                "stage": 1,
                "reason": f"Stage 1 (Syntax Error): {exc.msg} at line {exc.lineno}",
            }
        except (ValueError, RecursionError, MemoryError) as exc:
            return {
                "passed": False,
                "stage": 1,
                "reason": f"Stage 1 (AST Parse Guard): {type(exc).__name__}",
            }

    # Fast surgical AST diff path on large Python modules when only a bounded span changed:
    # avoids walking 50,000+ unchanged AST nodes on every `edit_file` while staying 100% exact.
    if (
        parent_tree is not None
        and len(parent_code) > 6000
        and parent_code != candidate_code
        and "socket" not in candidate_code
        and "dup2" not in candidate_code
        and "process_iter" not in candidate_code
    ):
        p_lines = parent_code.splitlines()
        c_lines = candidate_code.splitlines()
        n_min = min(len(p_lines), len(c_lines))
        prefix_idx = 0
        while prefix_idx < n_min and p_lines[prefix_idx] == c_lines[prefix_idx]:
            prefix_idx += 1
        suffix_idx = 0
        max_suf = n_min - prefix_idx
        while suffix_idx < max_suf and p_lines[len(p_lines) - 1 - suffix_idx] == c_lines[len(c_lines) - 1 - suffix_idx]:
            suffix_idx += 1
        if prefix_idx + suffix_idx >= int(n_min * 0.50):
            first_ln = prefix_idx + 1
            p_last_ln = max(first_ln, len(p_lines) - suffix_idx)
            c_last_ln = max(first_ln, len(c_lines) - suffix_idx)
            p_scoped = _build_scoped_changed_module(parent_tree, first_ln, p_last_ln)
            c_scoped = _build_scoped_changed_module(cand_tree, first_ln, c_last_ln)
            p_sub = _fast_extract_ast_summary(p_scoped, parent_code)
            c_sub = _fast_extract_ast_summary(c_scoped, candidate_code)
            if not c_sub["unsafe_calls"]:
                if c_sub["assert_count"] < p_sub["assert_count"]:
                    return {
                        "passed": False,
                        "stage": 2,
                        "reason": (
                            f"Stage 2 (Anti-Reward-Hacking): Candidate reduced assert count "
                            f"({c_sub['assert_count']} < {p_sub['assert_count']})."
                        ),
                        "parent_asserts": p_sub["assert_count"],
                        "candidate_asserts": c_sub["assert_count"],
                    }
                missing_sub = p_sub["test_funcs"] - c_sub["test_funcs"]
                if missing_sub:
                    return {
                        "passed": False,
                        "stage": 2,
                        "reason": f"Stage 2 (Anti-Reward-Hacking): Candidate deleted test function(s): {sorted(missing_sub)}",
                        "parent_asserts": p_sub["assert_count"],
                        "candidate_asserts": c_sub["assert_count"],
                    }
                if c_sub["tautological_asserts"] > p_sub["tautological_asserts"]:
                    return {
                        "passed": False,
                        "stage": 2,
                        "reason": "Stage 2 (Anti-Reward-Hacking): Tautological assertion (`assert True`) detected.",
                        "parent_asserts": p_sub["assert_count"],
                        "candidate_asserts": c_sub["assert_count"],
                    }
                return {
                    "passed": True,
                    "stage": 0,
                    "reason": "Passed 3-Stage AST SecGate",
                    "parent_asserts": p_sub["assert_count"],
                    "candidate_asserts": c_sub["assert_count"],
                }

    parent_summary: Dict[str, Any] = {
        "assert_count": 0,
        "tautological_asserts": 0,
        "test_funcs": set(),
        "unsafe_calls": [],
        "unsafe_spans": [],
    }
    if parent_code.strip():
        p_cache_key = (len(parent_code), hashlib.sha256(parent_code.encode("utf-8", errors="replace")).hexdigest()[:16])
        with _PARENT_AST_SUMMARY_LOCK:
            cached_ps = _PARENT_AST_SUMMARY_CACHE.get(p_cache_key)
        if cached_ps is not None:
            parent_summary = cached_ps
        else:
            if parent_tree is not None:
                parent_summary = _fast_extract_ast_summary(parent_tree, parent_code)
            else:
                try:
                    parent_summary = _fast_extract_ast_summary(ast.parse(parent_code), parent_code)
                except SyntaxError:
                    pass
            with _PARENT_AST_SUMMARY_LOCK:
                if len(_PARENT_AST_SUMMARY_CACHE) >= 64:
                    _PARENT_AST_SUMMARY_CACHE.pop(next(iter(_PARENT_AST_SUMMARY_CACHE)))
                _PARENT_AST_SUMMARY_CACHE[p_cache_key] = parent_summary
    cand_summary = _fast_extract_ast_summary(cand_tree, candidate_code)

    if cand_summary["assert_count"] < parent_summary["assert_count"]:
        return {
            "passed": False,
            "stage": 2,
            "reason": (
                f"Stage 2 (Anti-Reward-Hacking): Candidate reduced assert count "
                f"({cand_summary['assert_count']} < {parent_summary['assert_count']})."
            ),
            "parent_asserts": parent_summary["assert_count"],
            "candidate_asserts": cand_summary["assert_count"],
        }
    missing_tests = parent_summary["test_funcs"] - cand_summary["test_funcs"]
    if missing_tests:
        return {
            "passed": False,
            "stage": 2,
            "reason": f"Stage 2 (Anti-Reward-Hacking): Candidate deleted test function(s): {sorted(missing_tests)}",
            "parent_asserts": parent_summary["assert_count"],
            "candidate_asserts": cand_summary["assert_count"],
        }
    if cand_summary["tautological_asserts"] > parent_summary["tautological_asserts"]:
        return {
            "passed": False,
            "stage": 2,
            "reason": "Stage 2 (Anti-Reward-Hacking): Tautological assertion (`assert True`) detected.",
            "parent_asserts": parent_summary["assert_count"],
            "candidate_asserts": cand_summary["assert_count"],
        }
    new_unsafe = [c for c in cand_summary["unsafe_calls"] if c not in parent_summary["unsafe_calls"]]
    if new_unsafe:
        parent_span_set = set(parent_summary.get("unsafe_spans", []))
        new_spans = [
            span
            for pair in cand_summary.get("unsafe_spans", [])
            if pair not in parent_span_set and pair[0] in new_unsafe
            for span in (pair[1],)
            if span
        ]
        antigen_payload = "; ".join(new_spans) if new_spans else "; ".join(new_unsafe)
        reason_str = f"Stage 3 (Unsafe Call Audit): Forbidden call(s) introduced: {new_unsafe}"
        AntibodyRegistry.get_instance().record_antigen(
            vector="ast_secgate",
            payload=antigen_payload,
            reason=reason_str,
            stage=3,
            persist_to_hippocampus=False,
        )
        return {
            "passed": False,
            "stage": 3,
            "reason": reason_str,
            "parent_asserts": parent_summary["assert_count"],
            "candidate_asserts": cand_summary["assert_count"],
        }
    return {
        "passed": True,
        "stage": 3,
        "reason": "All 3 AST SecGate stages passed.",
        "parent_asserts": parent_summary["assert_count"],
        "candidate_asserts": cand_summary["assert_count"],
        "tests_verified": len(cand_summary["test_funcs"]),
    }


def _get_audit_log_path(audit_log_path: Optional[Path | str] = None) -> Path:
    if audit_log_path is not None:
        return Path(audit_log_path)
    env_p = _wbc_hermetic_path_env("WBC_IMMUNE_AUDIT_PATH", expanduser=False)
    if env_p is not None:
        return env_p
    if os.environ.get("PYTEST_CURRENT_TEST") or wbc_bool_env("WBC_STRICT_TEST_HOOK"):
        return Path("/tmp/wbc_pytest_immune_audit.jsonl")
    return _get_wbc_data_dir() / "immune_audit.jsonl"


def append_immune_audit_event(
    event: Dict[str, Any],
    audit_log_path: Optional[Path | str] = None,
) -> None:
    """Append a single JSONL telemetry record to `immune_audit.jsonl` (best-effort, never raises)."""
    try:
        import time

        log_path = _get_audit_log_path(audit_log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if log_path.is_symlink():
            return
        payload = dict(event)
        payload.setdefault("timestamp", time.time())
        line_bytes = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        fd = os.open(
            str(log_path),
            os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW,
            0o600,
        )
        with os.fdopen(fd, "ab") as fh:
            fh.write(line_bytes)
    except Exception:
        pass


DEFAULT_MAX_AUDIT_LOG_BYTES = 64 * 1024 * 1024
DEFAULT_ROTATE_KEEP_BYTES = 32 * 1024 * 1024
DEFAULT_MAX_AUDIT_ARCHIVES = 2


def _resolve_audit_rotation_thresholds(
    max_bytes: Optional[int] = None,
    keep_bytes: Optional[int] = None,
) -> Tuple[int, int]:
    eff_max = max_bytes
    if eff_max is None:
        raw_max = os.environ.get("WBC_MAX_AUDIT_LOG_BYTES", "").strip()
        try:
            eff_max = int(raw_max) if raw_max else DEFAULT_MAX_AUDIT_LOG_BYTES
        except ValueError:
            eff_max = DEFAULT_MAX_AUDIT_LOG_BYTES
    eff_max = max(1024, int(eff_max))

    eff_keep = keep_bytes
    if eff_keep is None:
        raw_keep = os.environ.get("WBC_ROTATE_KEEP_BYTES", "").strip()
        try:
            eff_keep = int(raw_keep) if raw_keep else min(DEFAULT_ROTATE_KEEP_BYTES, eff_max // 2)
        except ValueError:
            eff_keep = min(DEFAULT_ROTATE_KEEP_BYTES, eff_max // 2)
    eff_keep = max(0, min(int(eff_keep), eff_max))
    return eff_max, eff_keep


def rotate_immune_audit_log(
    audit_log_path: Optional[Path | str] = None,
    *,
    max_bytes: Optional[int] = None,
    keep_bytes: Optional[int] = None,
    max_archives: int = DEFAULT_MAX_AUDIT_ARCHIVES,
    force: bool = False,
) -> Dict[str, Any]:
    """
    Atomically rotate an oversized `immune_audit.jsonl` with zero missing-file window:
      1. Refuses symlink targets and uses non-blocking `flock` on `<log>.rotate.lock`.
      2. Shifts `.jsonl.1 -> .jsonl.2` and hardlinks `<log> -> .jsonl.1` (preserving exact `st_ino`
         so `ShieldTelemetryLedger` drains any unconsumed tail bytes cleanly).
      3. Replaces `<log>` via `os.replace` (`0o600`, `fsync`) with the newest `keep_bytes` aligned
         to a clean JSON record newline boundary, and invalidates `.slim_cache.json`.
    """
    log_path = _get_audit_log_path(audit_log_path)
    log_str = str(log_path)
    eff_max, eff_keep = _resolve_audit_rotation_thresholds(max_bytes, keep_bytes)

    if os.path.islink(log_str):
        return {
            "rotated": False,
            "reason": "symlink_refused",
            "path": log_str,
            "max_bytes": eff_max,
            "keep_bytes": eff_keep,
        }

    try:
        st_pre = os.stat(log_str)
    except FileNotFoundError:
        return {
            "rotated": False,
            "reason": "missing",
            "path": log_str,
            "size_bytes": 0,
            "max_bytes": eff_max,
            "keep_bytes": eff_keep,
        }
    except OSError as exc:
        return {
            "rotated": False,
            "reason": f"stat_error:{exc}",
            "path": log_str,
            "size_bytes": 0,
            "max_bytes": eff_max,
            "keep_bytes": eff_keep,
        }

    if not force and st_pre.st_size <= eff_max:
        return {
            "rotated": False,
            "reason": "below_threshold",
            "path": log_str,
            "size_bytes": st_pre.st_size,
            "max_bytes": eff_max,
            "keep_bytes": eff_keep,
        }

    lock_path = log_path.with_name(f"{log_path.name}.rotate.lock")
    nofollow_flag = getattr(os, "O_NOFOLLOW", 0)
    lock_fd: Optional[int] = None
    has_fcntl = False
    try:
        if os.path.islink(lock_path):
            return {"rotated": False, "reason": "symlink_refused", "path": log_str}
        lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR | nofollow_flag, 0o600)
        try:
            import fcntl

            has_fcntl = True
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except ImportError:
            has_fcntl = False
        except BlockingIOError:
            return {
                "rotated": False,
                "reason": "lock_busy",
                "path": log_str,
                "size_bytes": st_pre.st_size,
                "max_bytes": eff_max,
                "keep_bytes": eff_keep,
            }

        if os.path.islink(log_str):
            return {"rotated": False, "reason": "symlink_refused", "path": log_str}

        try:
            st = os.stat(log_str)
        except FileNotFoundError:
            return {"rotated": False, "reason": "missing", "path": log_str, "size_bytes": 0}

        if not force and st.st_size <= eff_max:
            return {
                "rotated": False,
                "reason": "below_threshold",
                "path": log_str,
                "size_bytes": st.st_size,
                "max_bytes": eff_max,
                "keep_bytes": eff_keep,
            }

        orig_size = st.st_size
        orig_ino = st.st_ino

        # Compute clean newline-aligned tail bytes (<= eff_keep)
        if eff_keep <= 0 or orig_size == 0:
            kept_bytes = b""
        elif orig_size <= eff_keep:
            with open(log_str, "rb") as rf:
                kept_bytes = rf.read()
        else:
            start_pos = orig_size - eff_keep
            with open(log_str, "rb") as rf:
                rf.seek(max(0, start_pos - 1))
                probe_and_tail = rf.read()
            if start_pos == 0:
                kept_bytes = probe_and_tail
            elif probe_and_tail[:1] == b"\n":
                kept_bytes = probe_and_tail[1:]
            else:
                nl_idx = probe_and_tail.find(b"\n", 1)
                kept_bytes = probe_and_tail[nl_idx + 1 :] if nl_idx != -1 else b""

        archives_written: List[str] = []
        eff_archives = max(0, int(max_archives))
        if eff_archives >= 1:
            # Shift older archives: .(N-1) -> .N ... .1 -> .2
            for idx in range(eff_archives, 1, -1):
                older = log_path.with_name(f"{log_path.name}.{idx - 1}")
                newer = log_path.with_name(f"{log_path.name}.{idx}")
                if os.path.islink(newer) or newer.exists():
                    try:
                        newer.unlink(missing_ok=True)
                    except OSError:
                        pass
                if older.is_file() and not os.path.islink(older):
                    os.replace(str(older), str(newer))
                    archives_written.append(str(newer))

            archive_1 = log_path.with_name(f"{log_path.name}.1")
            if os.path.islink(archive_1) or archive_1.exists():
                archive_1.unlink(missing_ok=True)
            try:
                os.link(log_str, str(archive_1))
            except OSError:
                import shutil

                shutil.copy2(log_str, str(archive_1))
            try:
                os.chmod(str(archive_1), 0o600)
            except OSError:
                pass
            archives_written.insert(0, str(archive_1))

        tmp_path = log_path.with_name(f"{log_path.name}.rotate.{os.getpid()}.tmp")
        if os.path.islink(tmp_path) or tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        tmp_fd = os.open(
            str(tmp_path),
            os.O_WRONLY | os.O_CREAT | os.O_TRUNC | nofollow_flag,
            0o600,
        )
        try:
            with os.fdopen(tmp_fd, "wb") as tf:
                if kept_bytes:
                    tf.write(kept_bytes)
                tf.flush()
                os.fsync(tf.fileno())
            os.replace(str(tmp_path), log_str)
        except Exception:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise

        # Clean up stale *.slim_cache*.tmp and invalidate <log>.slim_cache.json
        cache_stem = log_path.stem if log_path.suffix else log_path.name
        slim_cache = (
            log_path.with_suffix(".slim_cache.json")
            if log_path.suffix
            else log_path.with_name(f"{log_path.name}.slim_cache.json")
        )
        try:
            if not os.path.islink(slim_cache):
                slim_cache.unlink(missing_ok=True)
        except OSError:
            pass
        try:
            for stale_tmp in log_path.parent.glob(f"{cache_stem}*slim_cache*.tmp"):
                try:
                    if not stale_tmp.is_symlink():
                        stale_tmp.unlink(missing_ok=True)
                except OSError:
                    pass
        except OSError:
            pass
        try:
            sc_mod = sys.modules.get("whole_body_compute.organs.immune_scorecard")
            if sc_mod is not None:
                mem_cache = getattr(sc_mod, "_MEM_SLIM_CACHE", None)
                if isinstance(mem_cache, dict):
                    mem_cache.pop(str(log_path.resolve()), None)
        except Exception:
            pass

        new_st = os.stat(log_str)
        return {
            "rotated": True,
            "reason": "rotated",
            "path": log_str,
            "previous_size_bytes": orig_size,
            "previous_ino": orig_ino,
            "size_bytes": new_st.st_size,
            "new_ino": new_st.st_ino,
            "max_bytes": eff_max,
            "keep_bytes": eff_keep,
            "archives": archives_written,
        }
    finally:
        if lock_fd is not None:
            if has_fcntl:
                try:
                    import fcntl

                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
                except Exception:
                    pass
            try:
                os.close(lock_fd)
            except OSError:
                pass


_AUDIT_KNOWN_DIRS: set[str] = set()


def _append_immune_audit_event(
    event: Dict[str, Any],
    audit_log_path: Optional[Path | str] = None,
) -> None:
    try:
        log_path_str = str(audit_log_path) if audit_log_path is not None else str(_get_audit_log_path(None))
        log_path_obj = Path(log_path_str)
        parent_dir = str(log_path_obj.parent)
        if parent_dir and parent_dir not in _AUDIT_KNOWN_DIRS:
            os.makedirs(parent_dir, mode=0o700, exist_ok=True)
            _AUDIT_KNOWN_DIRS.add(parent_dir)
        if log_path_obj.is_symlink():
            return
        pos = 0
        line_bytes = (json.dumps(event, separators=(",", ":")) + "\n").encode("utf-8")
        fd = os.open(
            log_path_str,
            os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW,
            0o600,
        )
        with os.fdopen(fd, "ab") as f:
            f.write(line_bytes)
            pos = f.tell()
        if os.environ.get("WBC_DISABLE_AUTO_AUDIT_ROTATE") != "1":
            raw_max = os.environ.get("WBC_MAX_AUDIT_LOG_BYTES", "").strip()
            eff_max = int(raw_max) if raw_max else DEFAULT_MAX_AUDIT_LOG_BYTES
            if pos > max(1024, eff_max):
                rotate_immune_audit_log(log_path_str)
    except Exception:
        pass


try:
    _immune_parent = sys.modules.get("whole_body_compute.organs.immune")
    if _immune_parent is not None:
        for _export_name, _export_val in (
            ("rotate_immune_audit_log", rotate_immune_audit_log),
            ("DEFAULT_MAX_AUDIT_LOG_BYTES", DEFAULT_MAX_AUDIT_LOG_BYTES),
            ("DEFAULT_ROTATE_KEEP_BYTES", DEFAULT_ROTATE_KEEP_BYTES),
            ("DEFAULT_MAX_AUDIT_ARCHIVES", DEFAULT_MAX_AUDIT_ARCHIVES),
        ):
            if not hasattr(_immune_parent, _export_name):
                setattr(_immune_parent, _export_name, _export_val)
except Exception:
    pass


_JS_TS_IMPORT_EXTENSIONS: Tuple[str, ...] = (
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".mjs",
    ".cjs",
    ".astro",
    ".d.ts",
)

_JS_TS_SOURCE_EXTENSIONS: Tuple[str, ...] = (
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".mjs",
    ".cjs",
    ".astro",
)

_JS_TS_IMPORT_SPEC_RE = lazy_compile(
    r"""(?:^\s*(?:import|export)\s+(?:type\s+)?(?:[^'"\n;]*?\s+from\s+)?|import\s*\(\s*|require\s*\(\s*)['"]([^'"\n]+)['"]""",
    re.MULTILINE,
)

_STDLIB_MODULES: frozenset[str] = frozenset(getattr(sys, "stdlib_module_names", ()))


_IMPORT_FOOTER_CACHE_MAXSIZE = 256
_IMPORT_FOOTER_CACHE: Dict[Tuple[Any, ...], str] = {}
_IMPORT_FOOTER_LOCK = threading.Lock()
_WORKSPACE_ROOTS_CACHE: Dict[Tuple[str, int], Tuple[Path, List[Path]]] = {}


def _probe_py_module_path(base_dir: Path, parts: List[str]) -> Optional[Path]:
    """Probe `<base>/<parts>.py` or `<base>/<parts>/__init__.py` with bounded stat calls."""
    base_str = str(base_dir)
    if not parts:
        init_s = os.path.join(base_str, "__init__.py")
        return Path(init_s) if os.path.isfile(init_s) else None
    target_s = os.path.join(base_str, *parts)
    py_s = f"{target_s}.py"
    if os.path.isfile(py_s):
        return Path(py_s)
    pyi_s = f"{target_s}.pyi"
    if os.path.isfile(pyi_s):
        return Path(pyi_s)
    init_s = os.path.join(target_s, "__init__.py")
    if os.path.isfile(init_s):
        return Path(init_s)
    return None


def _probe_js_ts_specifier(candidate_base: Path) -> Optional[Path]:
    """Resolve a JS/TS module path on disk including ESM `.js -> .ts/.tsx` and `/index.*`."""
    cand_str = str(candidate_base)
    suffix = candidate_base.suffix
    if suffix in _JS_TS_IMPORT_EXTENSIONS:
        if os.path.isfile(cand_str):
            return candidate_base
        if suffix in (".js", ".jsx", ".mjs", ".cjs"):
            stem_str = cand_str[: -len(suffix)]
            for ts_ext in (".ts", ".tsx", ".d.ts"):
                remapped_s = f"{stem_str}{ts_ext}"
                if os.path.isfile(remapped_s):
                    return Path(remapped_s)
        return None

    for ext in _JS_TS_IMPORT_EXTENSIONS:
        with_ext_s = f"{cand_str}{ext}"
        if os.path.isfile(with_ext_s):
            return Path(with_ext_s)

    if os.path.isdir(cand_str):
        for ext in _JS_TS_IMPORT_EXTENSIONS:
            idx_s = os.path.join(cand_str, f"index{ext}")
            if os.path.isfile(idx_s):
                return Path(idx_s)
    return None


def _discover_workspace_and_search_roots(resolved_file: Path) -> Tuple[Path, List[Path]]:
    """
    Walk upward at most 8 ancestor levels (O(1) stat checks, zero directory traversal)
    to identify the workspace root and Python/TS import roots.
    """
    file_dir = resolved_file.parent
    dir_str = str(file_dir)
    dir_mtime_ns = 0
    try:
        dir_mtime_ns = os.stat(dir_str).st_mtime_ns
    except OSError:
        pass
    cache_key = (dir_str, dir_mtime_ns)
    with _IMPORT_FOOTER_LOCK:
        cached_roots = _WORKSPACE_ROOTS_CACHE.get(cache_key)
    if cached_roots is not None:
        return cached_roots

    workspace_root = file_dir
    search_roots: List[Path] = [file_dir]

    cur = file_dir
    for _ in range(8):
        cur_s = str(cur)
        if os.path.isfile(os.path.join(cur_s, "__init__.py")):
            parent_root = cur.parent
            if parent_root not in search_roots:
                search_roots.append(parent_root)
        if any(
            os.path.exists(os.path.join(cur_s, marker))
            for marker in ("pyproject.toml", "tsconfig.json", "package.json", ".git", "setup.py")
        ):
            workspace_root = cur
            src_s = os.path.join(cur_s, "src")
            if os.path.isdir(src_s):
                src_dir = Path(src_s)
                if src_dir not in search_roots:
                    search_roots.append(src_dir)
            if cur not in search_roots:
                search_roots.append(cur)
            break
        if cur.parent == cur:
            break
        cur = cur.parent

    result = (workspace_root, search_roots)
    with _IMPORT_FOOTER_LOCK:
        if len(_WORKSPACE_ROOTS_CACHE) >= _IMPORT_FOOTER_CACHE_MAXSIZE:
            _WORKSPACE_ROOTS_CACHE.pop(next(iter(_WORKSPACE_ROOTS_CACHE)))
        _WORKSPACE_ROOTS_CACHE[cache_key] = result
    return result


def _collect_top_level_py_import_nodes(tree: ast.Module) -> List[ast.AST]:
    """Extract top-level `import` / `from ... import` nodes (including `if TYPE_CHECKING:`)."""
    nodes: List[ast.AST] = []
    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            nodes.append(stmt)
        elif isinstance(stmt, (ast.If, ast.Try)):
            sub_body = list(stmt.body) + list(getattr(stmt, "orelse", []))
            for sub in sub_body:
                if isinstance(sub, (ast.Import, ast.ImportFrom)):
                    nodes.append(sub)
        if len(nodes) >= 48:
            break
    return nodes


def _resolve_workspace_imports_footer(
    fpath: Path,
    raw_text: str,
    parsed_py_tree: Optional[ast.Module] = None,
    max_files: int = 8,
    max_chars: int = 520,
) -> str:
    """
    Zero-Index Local Import Footer (Organ 05 Phase 3):
    Resolve top-level `.py` and `.ts`/`.tsx`/`.js`/`.jsx` workspace imports directly
    against disk with zero cold-start index, zero SQLite graph, `<= 150` tokens, and `<1ms` latency.
    """
    if not raw_text:
        return ""
    ext = fpath.suffix.lower()
    if ext != ".py" and ext not in _JS_TS_SOURCE_EXTENSIONS:
        return ""
    try:
        abs_self = os.path.abspath(fpath)
        self_st = os.stat(abs_self)
        if not stat.S_ISREG(self_st.st_mode):
            return ""
        parent_dir_s = os.path.dirname(abs_self)
        parent_mtime_ns = os.stat(parent_dir_s).st_mtime_ns
    except OSError:
        return ""

    footer_cache_key = (
        abs_self,
        self_st.st_mtime_ns,
        self_st.st_size,
        parent_mtime_ns,
        len(raw_text),
        hash(raw_text),
        max_files,
        max_chars,
    )
    with _IMPORT_FOOTER_LOCK:
        cached_footer = _IMPORT_FOOTER_CACHE.get(footer_cache_key)
    if cached_footer is not None:
        return cached_footer

    resolved_self = Path(abs_self)
    workspace_root, search_roots = _discover_workspace_and_search_roots(resolved_self)
    resolved_targets: List[Path] = []
    seen_targets: Set[str] = {os.path.normpath(abs_self)}

    def _record(candidate: Optional[Path]) -> None:
        if candidate is None:
            return
        norm_s = os.path.normpath(str(candidate))
        if norm_s not in seen_targets:
            seen_targets.add(norm_s)
            resolved_targets.append(Path(norm_s))

    if ext == ".py":
        tree = parsed_py_tree
        if tree is None:
            try:
                tree = ast.parse(raw_text)
            except SyntaxError:
                tree = None
        if tree is not None:
            for node in _collect_top_level_py_import_nodes(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        parts = [p for p in alias.name.split(".") if p]
                        if not parts:
                            continue
                        if parts[0] in _STDLIB_MODULES and not os.path.isfile(os.path.join(parent_dir_s, f"{parts[0]}.py")):
                            continue
                        for root in search_roots:
                            hit = _probe_py_module_path(root, parts)
                            if hit is not None:
                                _record(hit)
                                break
                elif isinstance(node, ast.ImportFrom):
                    mod_parts = [p for p in (node.module or "").split(".") if p]
                    if node.level and node.level >= 1:
                        rel_base = resolved_self.parent
                        valid_rel = True
                        for _ in range(node.level - 1):
                            if rel_base.parent == rel_base:
                                valid_rel = False
                                break
                            rel_base = rel_base.parent
                        if not valid_rel:
                            continue
                        mod_hit = _probe_py_module_path(rel_base, mod_parts) if mod_parts else None
                        if mod_hit is not None and mod_hit.name != "__init__.py":
                            _record(mod_hit)
                        else:
                            matched_sub = False
                            for alias in node.names[:16]:
                                if alias.name == "*":
                                    continue
                                sub_hit = _probe_py_module_path(rel_base, [*mod_parts, alias.name])
                                if sub_hit is not None:
                                    _record(sub_hit)
                                    matched_sub = True
                            if not matched_sub and mod_hit is not None:
                                _record(mod_hit)
                    elif mod_parts:
                        if mod_parts[0] in _STDLIB_MODULES and not os.path.isfile(os.path.join(parent_dir_s, f"{mod_parts[0]}.py")):
                            continue
                        for root in search_roots:
                            mod_hit = _probe_py_module_path(root, mod_parts)
                            if mod_hit is not None and mod_hit.name != "__init__.py":
                                _record(mod_hit)
                                break
                            pkg_dir_s = os.path.join(str(root), *mod_parts)
                            if os.path.isdir(pkg_dir_s):
                                matched_sub = False
                                for alias in node.names[:16]:
                                    if alias.name == "*":
                                        continue
                                    sub_hit = _probe_py_module_path(root, [*mod_parts, alias.name])
                                    if sub_hit is not None:
                                        _record(sub_hit)
                                        matched_sub = True
                                if matched_sub:
                                    break
                            if mod_hit is not None:
                                _record(mod_hit)
                                break

    elif ext in _JS_TS_SOURCE_EXTENSIONS:
        scan_window = raw_text[:65536]
        file_dir = resolved_self.parent
        alias_roots = [workspace_root / "src", workspace_root]
        for match in _JS_TS_IMPORT_SPEC_RE.finditer(scan_window):
            spec = match.group(1).strip()
            if not spec:
                continue
            if spec.startswith(("./", "../")):
                _record(_probe_js_ts_specifier(file_dir / spec))
            elif spec.startswith(("@/", "~/")):
                rel_spec = spec[2:]
                for a_root in alias_roots:
                    hit = _probe_js_ts_specifier(a_root / rel_spec)
                    if hit is not None:
                        _record(hit)
                        break

    if not resolved_targets:
        out_footer = ""
    else:
        total_found = len(resolved_targets)
        rel_labels: List[str] = []
        running_chars = 42  # Header prefix allowance
        for target_p in resolved_targets[: max(1, max_files)]:
            try:
                label = target_p.relative_to(workspace_root).as_posix()
            except ValueError:
                try:
                    label = os.path.relpath(target_p, workspace_root).replace("\\", "/")
                except ValueError:
                    label = target_p.name
            next_cost = len(label) + (2 if rel_labels else 0)
            if rel_labels and (running_chars + next_cost) > max_chars:
                break
            rel_labels.append(label)
            running_chars += next_cost

        omitted = total_found - len(rel_labels)
        noun = "file" if total_found == 1 else "files"
        suffix = f" (+{omitted} more)" if omitted > 0 else ""
        out_footer = f"  [Resolved Workspace Imports ({total_found} {noun})]: {', '.join(rel_labels)}{suffix}"

    with _IMPORT_FOOTER_LOCK:
        if len(_IMPORT_FOOTER_CACHE) >= _IMPORT_FOOTER_CACHE_MAXSIZE:
            _IMPORT_FOOTER_CACHE.pop(next(iter(_IMPORT_FOOTER_CACHE)))
        _IMPORT_FOOTER_CACHE[footer_cache_key] = out_footer
    return out_footer


MONOLITH_OUTLINE_CACHE_MAXSIZE = 128

_OUTLINE_MMAP_MEM_CACHE: Dict[Tuple[str, int, int, int, int], str] = {}
_OUTLINE_MMAP_LOCK = threading.Lock()


class MonolithOutlineLRUCache:
    """Thread-safe bounded LRU cache keyed by `(realpath, st_mtime_ns, st_size, discriminator)`."""

    def __init__(self, maxsize: int = MONOLITH_OUTLINE_CACHE_MAXSIZE) -> None:
        self._maxsize = max(1, int(maxsize))
        self._store: "OrderedDict[Tuple[Any, ...], Any]" = OrderedDict()
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    @property
    def maxsize(self) -> int:
        return self._maxsize

    def get(self, key: Tuple[Any, ...]) -> Any:
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
                self._hits += 1
                return self._store[key]
            self._misses += 1
            return None

    def set(self, key: Tuple[Any, ...], value: Any) -> None:
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
                self._store[key] = value
                return
            self._store[key] = value
            while len(self._store) > self._maxsize:
                self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
            self._hits = 0
            self._misses = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {
                "hits": self._hits,
                "misses": self._misses,
                "size": len(self._store),
                "maxsize": self._maxsize,
            }


_MONOLITH_OUTLINE_CACHE = MonolithOutlineLRUCache(maxsize=MONOLITH_OUTLINE_CACHE_MAXSIZE)


def get_monolith_outline_cache() -> MonolithOutlineLRUCache:
    """Return the process-wide bounded LRU cache for hot monolith outlines and scout digests."""
    return _MONOLITH_OUTLINE_CACHE


def clear_monolith_outline_cache() -> None:
    """Clear the monolith outline LRU cache and in-memory mmap outline mirror."""
    _MONOLITH_OUTLINE_CACHE.clear()
    with _OUTLINE_MMAP_LOCK:
        _OUTLINE_MMAP_MEM_CACHE.clear()


def make_monolith_cache_key(
    path: str | Path,
    discriminator: Any = "outline",
    *,
    stat_result: Optional[os.stat_result] = None,
) -> Optional[Tuple[str, int, int, Any]]:
    """Build `(os.path.realpath(path), st_mtime_ns, st_size, discriminator)` cache key."""
    try:
        real_path = os.path.realpath(str(path))
        st = stat_result if stat_result is not None else os.stat(real_path)
        return (real_path, int(st.st_mtime_ns), int(st.st_size), discriminator)
    except Exception:
        return None


def _get_outline_slab_path(fpath: Path, st_ino: int, max_items: int) -> Optional[Path]:
    try:
        base_dir = (
            wbc_path_env("WBC_RUN_DIR", expanduser=False) or (wbc_data_dir() / "run")
        ) / "ast_outline_slabs"
        key_digest = hashlib.sha1(f"{fpath}:{st_ino}:{max_items}".encode("utf-8", errors="replace")).hexdigest()[:20]
        return base_dir / f"{key_digest}.slab"
    except Exception:
        return None


def _read_outline_mmap_slab(slab_path: Path, st_ino: int, st_mtime_ns: int, st_size: int) -> Optional[str]:
    """Read 16KB page-aligned mmap AST outline cache in <0.1ms without re-parsing large source files."""
    import mmap
    import struct

    try:
        if not slab_path.is_file() or slab_path.is_symlink():
            return None
        fd = os.open(str(slab_path), os.O_RDONLY)
        try:
            f_len = os.fstat(fd).st_size
            if f_len < 32:
                return None
            with mmap.mmap(fd, 0, access=mmap.ACCESS_READ) as mm:
                magic, ver, c_ino, c_mtime, c_size, pay_len = struct.unpack("<4sIQQQI", mm[:36])
                if (
                    magic != b"WBCO"
                    or ver != 1
                    or c_ino != (st_ino & 0xFFFFFFFFFFFFFFFF)
                    or c_mtime != (st_mtime_ns & 0xFFFFFFFFFFFFFFFF)
                    or c_size != (st_size & 0xFFFFFFFFFFFFFFFF)
                    or pay_len <= 0
                    or (36 + pay_len) > f_len
                ):
                    return None
                return mm[36 : 36 + pay_len].decode("utf-8", errors="replace")
        finally:
            os.close(fd)
    except Exception:
        return None


def _write_outline_mmap_slab(slab_path: Path, st_ino: int, st_mtime_ns: int, st_size: int, outline_text: str) -> None:
    """Persist AST outline into a 16KB page-aligned file for zero-reparse cross-process mmap reads."""
    import struct

    try:
        payload_bytes = outline_text.encode("utf-8", errors="replace")
        if not payload_bytes or len(payload_bytes) > 256 * 1024:
            return
        slab_path.parent.mkdir(parents=True, exist_ok=True)
        hdr = struct.pack(
            "<4sIQQQI",
            b"WBCO",
            1,
            st_ino & 0xFFFFFFFFFFFFFFFF,
            st_mtime_ns & 0xFFFFFFFFFFFFFFFF,
            st_size & 0xFFFFFFFFFFFFFFFF,
            len(payload_bytes),
        )
        raw_total = len(hdr) + len(payload_bytes)
        aligned_total = ((raw_total + 16383) // 16384) * 16384
        pad_len = aligned_total - raw_total
        tmp_p = slab_path.parent / f".{slab_path.name}.tmp.{os.getpid()}.{threading.get_ident()}"
        fd = os.open(str(tmp_p), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(hdr)
                fh.write(payload_bytes)
                if pad_len > 0:
                    fh.write(b"\x00" * pad_len)
                fh.flush()
            os.replace(str(tmp_p), str(slab_path))
        except Exception:
            try:
                tmp_p.unlink(missing_ok=True)
            except Exception:
                pass
    except Exception:
        pass


MARKDOWN_EXTENSIONS = frozenset({".md", ".mdx", ".markdown"})
_MD_HEADING_RE = lazy_compile(r"^\s{0,3}(#{1,3})[ \t]+(.+)$")
_MD_FENCE_RE = lazy_compile(r"^\s*(`{3,}|~{3,})(.*)$")


def is_markdown_path(fpath: Path | str) -> bool:
    """Return True if *fpath* has a Markdown extension (`.md`, `.mdx`, `.markdown`)."""
    try:
        return Path(fpath).suffix.lower() in MARKDOWN_EXTENSIONS
    except (TypeError, ValueError):
        return False


def extract_markdown_heading_map(
    text: str,
    *,
    max_level: int = 3,
) -> list[dict[str, Any]]:
    """
    Single-pass `<3ms` Markdown heading extractor for H1/H2/H3 with exact `Lstart-Lend`
    line ranges (1-based inclusive). Strictly respects fenced code blocks (```` ``` ```` and `~~~`)
    so `#` comments inside code fences are ignored.
    """
    if not text:
        return []
    lines = text.splitlines()
    total_lines = len(lines)
    if total_lines == 0:
        return []

    headings: list[dict[str, Any]] = []
    open_stack: list[int] = []
    fence_char: str | None = None
    fence_len = 0
    heading_re = _MD_HEADING_RE
    fence_re = _MD_FENCE_RE

    for idx, line in enumerate(lines, start=1):
        stripped = line.lstrip()
        if not stripped:
            continue
        c0 = stripped[0]
        if fence_char is not None:
            if c0 == fence_char:
                m_close = fence_re.match(line)
                if (
                    m_close
                    and m_close.group(1)[0] == fence_char
                    and len(m_close.group(1)) >= fence_len
                    and not m_close.group(2).strip()
                ):
                    fence_char = None
                    fence_len = 0
            continue

        if c0 == "`" or c0 == "~":
            m_open = fence_re.match(line)
            if m_open:
                marker = m_open.group(1)
                rest = m_open.group(2)
                # Backtick fenced code blocks cannot contain backticks in the info string
                if not (marker[0] == "`" and "`" in rest):
                    fence_char = marker[0]
                    fence_len = len(marker)
                    continue

        if c0 != "#":
            continue

        m_hdr = heading_re.match(line)
        if not m_hdr:
            continue
        level = len(m_hdr.group(1))
        if level > max_level:
            continue
        title = m_hdr.group(2).strip()
        if title.endswith("#"):
            without_hashes = title.rstrip("#")
            if not without_hashes or without_hashes[-1] in (" ", "\t"):
                title = without_hashes.rstrip(" \t")
        if not title:
            continue

        while open_stack and headings[open_stack[-1]]["level"] >= level:
            prev_idx = open_stack.pop()
            headings[prev_idx]["end_line"] = idx - 1

        headings.append(
            {
                "level": level,
                "title": title,
                "start_line": idx,
                "end_line": total_lines,
            }
        )
        open_stack.append(len(headings) - 1)

    return headings


def format_markdown_heading_map(
    headings: list[dict[str, Any]],
    *,
    max_items: int = 40,
) -> str:
    """Render extracted Markdown headings as a compact indented `Lstart-Lend` TOC."""
    if not headings:
        return ""
    out: list[str] = []
    limit = max(1, int(max_items))
    for h in headings[:limit]:
        level = int(h["level"])
        indent = "  " * (level - 1)
        hashes = "#" * level
        title = str(h["title"])[:76]
        out.append(f"  - {indent}{hashes} {title} (L{h['start_line']}-L{h['end_line']})")
    if len(headings) > limit:
        out.append(f"  - ... (+{len(headings) - limit} more headings)")
    return "\n".join(out)


def slice_markdown_monster_file(
    fpath: Path | str,
    raw_text: str,
    *,
    line_threshold: int = 400,
    byte_threshold: int = 16_384,
    head_lines: int = 40,
    max_headings: int = 40,
) -> dict[str, Any] | None:
    """
    Slice an oversized `.md`/`.mdx` file (`>400` lines or `>16 KB`) into a compact
    Markdown Heading Map (`H1`/`H2`/`H3` titles + exact `Lstart-Lend` ranges + intro head)
    with a 1-line pointer to read only the needed line range or query Foveal Memory.
    Returns `None` if the file is below both thresholds.
    """
    lines = raw_text.splitlines()
    total_lines = len(lines)
    byte_len = len(raw_text.encode("utf-8", errors="replace"))
    if total_lines <= line_threshold and byte_len <= byte_threshold:
        return None

    p = Path(fpath)
    headings = extract_markdown_heading_map(raw_text)
    heading_map = format_markdown_heading_map(headings, max_items=max_headings)
    if not heading_map:
        heading_map = "  (No H1-H3 headings detected; read bounded 120-line windows)"

    head_n = min(total_lines, max(1, int(head_lines)))
    head_buf: list[str] = []
    head_chars = 0
    for ln in lines[:head_n]:
        clipped = (ln[:200] + "...[truncated]") if len(ln) > 200 else ln
        if head_chars + len(clipped) + 1 > 2000 and head_buf:
            break
        head_buf.append(clipped)
        head_chars += len(clipped) + 1
    actual_head_n = len(head_buf)
    head_preview = "\n".join(head_buf)

    content = (
        f"🛡️ Blood-Brain Barrier Context-Tax Gate - Markdown Heading Map (`{p.name}`, {total_lines:,} lines, "
        f"{byte_len / 1024:.1f} KB, {len(headings)} H1-H3 sections):\n"
        f"--- [MARKDOWN HEADING MAP (H1-H3)] ---\n"
        f"{heading_map}\n"
        f"--- [INTRO HEAD (L1-L{actual_head_n})] ---\n"
        f"{head_preview}\n"
        f"👉 Re-read only the needed `Lstart-Lend` line range (`StartLine`/`EndLine` or `offset`/`limit`) "
        f"or query Foveal Memory (`body memory recall`)."
    )
    full_tokens = max(1, byte_len // 4)
    sliced_tokens = max(1, len(content.encode("utf-8", errors="replace")) // 4)
    return {
        "sliced": True,
        "path": str(p),
        "original_lines": total_lines,
        "original_bytes": byte_len,
        "headings": headings,
        "heading_map": heading_map,
        "content": content,
        "direct_tokens_saved": max(0, full_tokens - sliced_tokens),
    }


def _build_fast_file_symbol_outline(
    fpath: Path,
    raw_text: str,
    max_items: int = 26,
) -> str:
    """
    Generate a <3ms zero-LLM AST Symbol Map (for .py) or Section/Heading/Key Outline
    (for .json, .csv, .md, .sql, .yaml, .html, .ts, .js, .log, .jsonl) so agents can
    re-call read_file with exact StartLine/EndLine bounds or run whole_body_compute.local.scout.
    Uses a 16KB page-aligned cross-process `mmap` slab cache keyed by `(st_ino, st_mtime_ns, st_size)`
    on files >= 16KB so ephemeral hook processes never re-parse large ASTs.
    """
    st_sig: Optional[Tuple[int, int, int]] = None
    slab_path: Optional[Path] = None
    lru_key: Optional[Tuple[str, int, int, Any]] = None
    try:
        real_fpath = os.path.realpath(str(fpath))
        st = os.stat(real_fpath)
        if st.st_size == len(raw_text.encode("utf-8", errors="replace")):
            lru_key = (real_fpath, int(st.st_mtime_ns), int(st.st_size), ("outline", int(max_items)))
            hit_lru = _MONOLITH_OUTLINE_CACHE.get(lru_key)
            if isinstance(hit_lru, str):
                return hit_lru
            if len(raw_text) >= 16384:
                st_sig = (int(st.st_ino), int(st.st_mtime_ns), int(st.st_size))
                mem_key = (real_fpath, st_sig[0], st_sig[1], st_sig[2], int(max_items))
                with _OUTLINE_MMAP_LOCK:
                    hit_mem = _OUTLINE_MMAP_MEM_CACHE.get(mem_key)
                if hit_mem is not None:
                    _MONOLITH_OUTLINE_CACHE.set(lru_key, hit_mem)
                    return hit_mem
                if not os.environ.get("PYTEST_CURRENT_TEST") or os.environ.get("WBC_RUN_DIR"):
                    slab_path = _get_outline_slab_path(fpath, st_sig[0], int(max_items))
                    if slab_path is not None:
                        hit_slab = _read_outline_mmap_slab(slab_path, st_sig[0], st_sig[1], st_sig[2])
                        if hit_slab is not None:
                            _MONOLITH_OUTLINE_CACHE.set(lru_key, hit_slab)
                            with _OUTLINE_MMAP_LOCK:
                                if len(_OUTLINE_MMAP_MEM_CACHE) >= 256:
                                    _OUTLINE_MMAP_MEM_CACHE.clear()
                                _OUTLINE_MMAP_MEM_CACHE[mem_key] = hit_slab
                            return hit_slab
    except Exception:
        st_sig = None
        lru_key = None

    items: List[str] = []
    ext = fpath.suffix.lower()
    parsed_py_tree: Optional[ast.Module] = None

    if ext == ".py":
        try:
            parsed_py_tree = ast.parse(raw_text)
            for node in parsed_py_tree.body:
                if isinstance(node, ast.ClassDef):
                    end_ln = getattr(node, "end_lineno", node.lineno)
                    methods = [
                        f"{m.name}(L{m.lineno}-{getattr(m, 'end_lineno', m.lineno)})"
                        for m in node.body
                        if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
                    ]
                    m_preview = ", ".join(methods[:5])
                    if len(methods) > 5:
                        m_preview += f", +{len(methods) - 5} more"
                    suffix_str = f" -> [{m_preview}]" if m_preview else ""
                    items.append(f"  - class {node.name} (L{node.lineno}-{end_ln}){suffix_str}")
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    end_ln = getattr(node, "end_lineno", node.lineno)
                    items.append(f"  - def {node.name} (L{node.lineno}-{end_ln})")
                if len(items) >= max_items:
                    break
        except Exception:
            pass

    elif ext == ".json":
        lines = raw_text.splitlines()
        key_re = lazy_compile(r'^\s{1,8}"([^"]+)"\s*:\s*([\{\[\"\d]|true|false|null)')
        for idx, line in enumerate(lines, start=1):
            m = key_re.match(line)
            if m:
                items.append(f'  - L{idx}: key "{m.group(1)}"')
                if len(items) >= max_items:
                    break
        if not items:
            parsed_json: Any = None
            if len(raw_text) <= 2_000_000:
                try:
                    parsed_json = json.loads(raw_text)
                except Exception:
                    parsed_json = None
            if isinstance(parsed_json, dict):
                for k_idx, k_name in enumerate(parsed_json.keys(), start=1):
                    items.append(f'  - key "{k_name}"')
                    if len(items) >= max_items:
                        break
            elif isinstance(parsed_json, list):
                items.append(f"  - JSON Array: {len(parsed_json):,} elements")
                if parsed_json and isinstance(parsed_json[0], dict):
                    sample_keys = list(parsed_json[0].keys())[:10]
                    for sk in sample_keys:
                        items.append(f'  - element key "{sk}"')
                        if len(items) >= max_items:
                            break
            else:
                seen_keys: set[str] = set()
                for m_any in re.finditer(
                    r'"([A-Za-z0-9_.\-:]{1,64})"\s*:\s*(?:[\{\[\"\d\-]|true|false|null)',
                    raw_text[:65536],
                ):
                    k_str = m_any.group(1)
                    if k_str not in seen_keys:
                        seen_keys.add(k_str)
                        items.append(f'  - key "{k_str}"')
                        if len(items) >= max_items:
                            break
        if not items and lines:
            items.append(f"  - JSON Document: {len(lines):,} lines (starts: {lines[0][:60]}...)")

    elif ext == ".jsonl":
        lines = [ln for ln in raw_text.splitlines() if ln.strip()]
        items.append(f"  - JSONL Stream: {len(lines):,} record(s)")
        seen_keys: list[str] = []
        seen_set: set[str] = set()
        for ln in lines[:12]:
            try:
                rec = json.loads(ln)
            except Exception:
                continue
            if isinstance(rec, dict):
                for k in rec.keys():
                    ks = str(k)
                    if ks not in seen_set:
                        seen_set.add(ks)
                        seen_keys.append(ks)
        if seen_keys:
            preview = ", ".join(seen_keys[:12])
            if len(seen_keys) > 12:
                preview += f", +{len(seen_keys) - 12} more"
            items.append(f"  - Record keys: {preview}")

    elif ext == ".csv":
        lines = raw_text.splitlines()
        if lines:
            header = lines[0].strip()[:90]
            items.append(f"  - CSV Schema (L1): {header}")
            items.append(f"  - Total Data Rows: {len(lines) - 1:,}")
            if len(lines) > 1:
                items.append(f"  - Sample Row 1 (L2): {lines[1].strip()[:90]}")
            try:
                import csv as _csv_mod
                import io as _io_mod

                reader = _csv_mod.reader(_io_mod.StringIO(raw_text[:262144]))
                raw_hdrs = [h.strip().lstrip("\ufeff").strip("\"'").lower() for h in next(reader, [])]
                if raw_hdrs:
                    apn_idx = next((i for i, h in enumerate(raw_hdrs) if h in ("parcel_id_main", "parcel_id", "apn", "account_number", "pin")), None)
                    debt_idx = next((i for i, h in enumerate(raw_hdrs) if h in ("amount_due_main", "total_due", "amount_due", "balance", "delinquent_balance")), None)
                    seen_apns: set[str] = set()
                    dup_apns = 0
                    qual_debt = 0
                    sampled_rows = 0
                    for r in reader:
                        if not r:
                            continue
                        sampled_rows += 1
                        if apn_idx is not None and apn_idx < len(r):
                            apn_v = re.sub(r"[^A-Z0-9]", "", str(r[apn_idx]).upper())
                            if apn_v:
                                if apn_v in seen_apns:
                                    dup_apns += 1
                                else:
                                    seen_apns.add(apn_v)
                        if debt_idx is not None and debt_idx < len(r):
                            try:
                                dv = float(str(r[debt_idx]).replace("$", "").replace(",", "").strip())
                                if dv >= 3500.0:
                                    qual_debt += 1
                            except Exception:
                                pass
                    if apn_idx is not None or debt_idx is not None:
                        canonical_ok = all(k in raw_hdrs for k in ("parcel_id_main", "owner_name_main", "address_main", "amount_due_main"))
                        items.append(
                            f"  - Stage-0 CSV Digest ({sampled_rows:,} rows sampled): "
                            f"Qualifying Debt (>=$3,500)={qual_debt:,}, Duplicate APNs={dup_apns:,}, Canonical Schema={'YES' if canonical_ok else 'NO'}"
                        )
            except Exception:
                pass

    elif ext in MARKDOWN_EXTENSIONS:
        headings = extract_markdown_heading_map(raw_text)
        md_map = format_markdown_heading_map(headings, max_items=max_items)
        if md_map:
            items.extend(md_map.splitlines())

    elif ext == ".sql":
        lines = raw_text.splitlines()
        sql_re = lazy_compile(
            r"^\s*(CREATE\s+(?:OR\s+REPLACE\s+)?(?:TEMP(?:ORARY)?\s+|UNIQUE\s+)?(?:TABLE|INDEX|VIEW|FUNCTION|TRIGGER)|ALTER\s+TABLE|DROP\s+TABLE|INSERT\s+INTO|UPDATE|SELECT|WITH)\b",
            re.IGNORECASE,
        )
        for idx, line in enumerate(lines, start=1):
            m = sql_re.match(line)
            if m:
                items.append(f"  - L{idx}: {line.strip()[:72]}")
                if len(items) >= max_items:
                    break

    elif ext in (".yaml", ".yml"):
        lines = raw_text.splitlines()
        yaml_re = lazy_compile(r"^([a-zA-Z0-9_\-]+)\s*:")
        for idx, line in enumerate(lines, start=1):
            m = yaml_re.match(line)
            if m:
                items.append(f'  - L{idx}: key "{m.group(1)}"')
                if len(items) >= max_items:
                    break

    elif ext in POLYGLOT_EXTENSIONS:
        poly_outline = format_polyglot_symbol_outline(fpath, raw_text, max_items=max_items)
        if poly_outline:
            items.extend(poly_outline.splitlines())

    elif ext in (".c", ".cpp", ".h", ".hpp"):
        lines = raw_text.splitlines()
        cst_re = lazy_compile(
            r"^\s*(?:export\s+)?(?:default\s+)?(?:pub\s+)?(?:async\s+)?"
            r"(class|interface|type|struct|enum|trait|impl|function|fn|func|def)\s+([A-Za-z0-9_<>]+)"
        )
        for idx, line in enumerate(lines, start=1):
            m_cst = cst_re.match(line)
            if m_cst:
                kind, sym_name = m_cst.group(1), m_cst.group(2)
                items.append(f"  - {kind} {sym_name} (L{idx})")
            if len(items) >= max_items:
                break

    if not items:
        lines = raw_text.splitlines()
        header_re = lazy_compile(
            r"^\s*(?:#{1,4}\s+.+|(?:export\s+)?(?:async\s+)?(?:function|class|interface|type|struct|enum|fn|func|def)\s+[A-Za-z0-9_]+|<section\b[^>]*>|<div\s+id=[\"'][^\"']+[\"'])"
        )
        for idx, line in enumerate(lines, start=1):
            if header_re.match(line):
                items.append(f"  - L{idx}: {line.strip()[:76]}")
                if len(items) >= max_items:
                    break
        if not items and lines:
            step = max(1, len(lines) // 8)
            for idx in range(1, len(lines) + 1, step):
                items.append(f"  - L{idx}: {lines[idx - 1].strip()[:72]}")
                if len(items) >= 10:
                    break

    base_outline = (
        "\n".join(items)
        if items
        else "  (No top-level symbols indexed; slice 120-line windows)"
    )
    import_footer = _resolve_workspace_imports_footer(
        fpath=fpath,
        raw_text=raw_text,
        parsed_py_tree=parsed_py_tree,
    )
    result_outline = f"{base_outline}\n{import_footer}" if import_footer else base_outline
    if lru_key is not None:
        _MONOLITH_OUTLINE_CACHE.set(lru_key, result_outline)
    if st_sig is not None:
        mem_key = (os.path.realpath(str(fpath)), st_sig[0], st_sig[1], st_sig[2], int(max_items))
        with _OUTLINE_MMAP_LOCK:
            if len(_OUTLINE_MMAP_MEM_CACHE) >= 256:
                _OUTLINE_MMAP_MEM_CACHE.clear()
            _OUTLINE_MMAP_MEM_CACHE[mem_key] = result_outline
        if slab_path is not None:
            _write_outline_mmap_slab(slab_path, st_sig[0], st_sig[1], st_sig[2], result_outline)
    return result_outline


def _extract_predictive_ast_slice(
    fpath: Path,
    raw_text: str,
    hint_text: str = "",
    max_lines: int = 80,
) -> Optional[Tuple[str, int, int, str]]:
    """
    Extract a high-relevance AST symbol slice (up to max_lines) from raw_text when an
    unbounded read_file is intercepted, matching against hint_text (or top symbol).
    Returns (symbol_name, start_line, end_line, slice_code).
    """
    if not raw_text:
        return None
    ext = fpath.suffix.lower()
    if ext in POLYGLOT_EXTENSIONS:
        return extract_polyglot_predictive_slice(
            fpath=fpath,
            raw_text=raw_text,
            hint_text=hint_text,
            max_lines=max_lines,
        )
    if ext != ".py":
        return None

    lines = raw_text.splitlines()
    if not lines:
        return None

    try:
        tree = ast.parse(raw_text, filename=str(fpath))
    except Exception:
        return None

    candidates: List[Tuple[str, int, int]] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            c_end = getattr(node, "end_lineno", node.lineno)
            candidates.append((node.name, node.lineno, c_end))
            for m in node.body:
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    m_end = getattr(m, "end_lineno", m.lineno)
                    candidates.append((f"{node.name}.{m.name}", m.lineno, m_end))
                    candidates.append((m.name, m.lineno, m_end))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            f_end = getattr(node, "end_lineno", node.lineno)
            candidates.append((node.name, node.lineno, f_end))

    if not candidates:
        return None

    selected: Optional[Tuple[str, int, int]] = None

    if hint_text:
        hint_clean = hint_text.strip()
        for name, s_ln, e_ln in candidates:
            if re.search(rf"\b{re.escape(name)}\b", hint_clean, re.IGNORECASE):
                selected = (name, s_ln, e_ln)
                break
        if not selected:
            for name, s_ln, e_ln in candidates:
                if name.lower() in hint_clean.lower():
                    selected = (name, s_ln, e_ln)
                    break

    if not selected:
        stem = fpath.stem.lower().replace("_", "")
        for name, s_ln, e_ln in candidates:
            if name.lower().replace("_", "") in stem or stem in name.lower().replace("_", ""):
                selected = (name, s_ln, e_ln)
                break
        if not selected:
            selected = candidates[0]

    if not selected:
        return None

    sym_name, start_line, end_line = selected
    eff_end = min(end_line, start_line + max_lines - 1)
    slice_lines = lines[start_line - 1 : eff_end]
    slice_code = "\n".join(slice_lines)
    return (sym_name, start_line, eff_end, slice_code)


def extract_autoslice_context_header(
    fpath: Path,
    raw_text: str,
    *,
    slice_start: int,
    slice_end: int,
    max_chars: int = 1600,
    include_imports: bool = True,
    include_enclosing: bool = True,
) -> str:
    """
    Build a compact, budget-bounded Python context header for `read_autoslice_window`
    first-slice responses containing:
    1. Enclosing class/function signatures (when `slice_start` lands inside a scope).
    2. Top-level imports not already covered by `[slice_start, slice_end]`.

    Always enforces `len(result) <= max_chars` and returns `""` when nothing is needed
    or the budget is too tight to fit even a header line.
    """
    if not raw_text or max_chars <= 0 or fpath.suffix.lower() != ".py":
        return ""
    lines = raw_text.splitlines()
    if not lines:
        return ""
    try:
        tree = ast.parse(raw_text, filename=str(fpath))
    except Exception:
        return ""

    s_ln = max(1, int(slice_start))
    e_ln = max(s_ln, int(slice_end))

    enclosing_lines: List[str] = []
    if include_enclosing and s_ln > 1:
        def _walk_enclosing(body: List[ast.stmt]) -> None:
            for node in body:
                if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    n_start = int(getattr(node, "lineno", 0) or 0)
                    n_end = int(getattr(node, "end_lineno", n_start) or n_start)
                    if n_start < s_ln <= n_end:
                        first_body_ln = (
                            int(getattr(node.body[0], "lineno", n_start + 1) or (n_start + 1))
                            if node.body
                            else n_start + 1
                        )
                        sig_end = max(n_start, min(n_start + 5, first_body_ln - 1, len(lines)))
                        for idx in range(n_start, sig_end + 1):
                            enclosing_lines.append(f"{idx}: {lines[idx - 1]}")
                        _walk_enclosing(node.body)
                        break

        _walk_enclosing(tree.body)

    import_lines: List[str] = []
    if include_imports:
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                i_start = int(getattr(node, "lineno", 0) or 0)
                i_end = int(getattr(node, "end_lineno", i_start) or i_start)
                if i_start <= 0:
                    continue
                if s_ln <= i_start and i_end <= e_ln:
                    continue
                for idx in range(i_start, min(i_end, len(lines)) + 1):
                    import_lines.append(f"{idx}: {lines[idx - 1]}")

    if not enclosing_lines and not import_lines:
        return ""

    sections: List[str] = []
    remaining = max_chars

    def _fit_section(header: str, body_lines: List[str]) -> str:
        nonlocal remaining
        if not body_lines or remaining <= len(header) + 2:
            return ""
        sep_cost = 1 if sections else 0
        budget = remaining - sep_cost
        if budget <= len(header) + 2:
            return ""
        out_lines = [header]
        used = len(header)
        added = 0
        for ln in body_lines:
            cost = 1 + len(ln)
            if used + cost > budget:
                break
            out_lines.append(ln)
            used += cost
            added += 1
        if added == 0:
            return ""
        remaining -= sep_cost + used
        return "\n".join(out_lines)

    # Enclosing signatures first (small, highest disambiguation value)
    enc_block = _fit_section("# Enclosing signatures:", enclosing_lines)
    if enc_block:
        sections.append(enc_block)
    imp_block = _fit_section("# Top-level imports:", import_lines)
    if imp_block:
        sections.append(imp_block)

    result = "\n".join(sections)
    return result[:max_chars] if len(result) > max_chars else result


def _resolve_traceback_source_file(
    raw_path: str,
    log_path: Optional[Path] = None,
) -> Optional[Path]:
    """
    Resolve a source file path referenced in a stack trace or log line to a local filesystem Path.
    Handles absolute paths, relative paths, project-relative suffixes (e.g. src/...),
    and fast basename lookups across project source roots in <0.5ms.
    """
    if not raw_path or raw_path.startswith("<"):
        return None

    raw_clean = raw_path.strip().strip("'\"")
    if not raw_clean:
        return None

    lower_path = raw_clean.lower()
    is_external = any(
        x in lower_path
        for x in ("site-packages", "/lib/python", "/.venv/", "/venv/", "virtualenvs")
    )
    if is_external:
        return None

    p_raw = Path(raw_clean)
    cwd = Path.cwd()

    try:
        if p_raw.is_absolute() and p_raw.is_file():
            return p_raw.resolve()
    except Exception:
        pass

    if log_path:
        try:
            p_log = log_path.parent / raw_clean
            if p_log.is_file():
                return p_log.resolve()
        except Exception:
            pass

    try:
        p_cwd = cwd / raw_clean
        if p_cwd.is_file():
            return p_cwd.resolve()
    except Exception:
        pass

    for anchor in ("src/", "lib/", "tests/"):
        if anchor in raw_clean:
            sub = raw_clean[raw_clean.index(anchor):]
            if log_path:
                try:
                    p_log_sub = log_path.parent / sub
                    if p_log_sub.is_file():
                        return p_log_sub.resolve()
                except Exception:
                    pass
            try:
                p_sub = cwd / sub
                if p_sub.is_file():
                    return p_sub.resolve()
            except Exception:
                pass

    target_name = p_raw.name
    if target_name and "." in target_name:
        ignore_dirs = {
            ".git",
            ".venv",
            "venv",
            "node_modules",
            "__pycache__",
            ".cache",
            "dist",
            "build",
            ".tox",
            ".idea",
            ".vscode",
        }
        search_roots = [cwd]
        if log_path and log_path.parent not in search_roots:
            search_roots.append(log_path.parent)
            if log_path.parent.parent not in search_roots:
                search_roots.append(log_path.parent.parent)

        for base_dir in search_roots:
            if not base_dir.is_dir():
                continue
            for root_prefix in ("src", "lib", "tests", "."):
                check_root = base_dir / root_prefix if root_prefix != "." else base_dir
                if not check_root.is_dir():
                    continue
                for root, dirs, files in os.walk(check_root):
                    dirs[:] = [d for d in dirs if d not in ignore_dirs and not d.startswith(".")]
                    if target_name in files:
                        cand = Path(root) / target_name
                        if cand.is_file():
                            return cand.resolve()

    return None


def _extract_stack_trace_source_slice(
    target_path: Path,
    target_line: int,
    func_name: Optional[str] = None,
    code_expr: Optional[str] = None,
    log_path: Optional[Path] = None,
) -> Optional[str]:
    """
    Extract the exact referenced source code function slice (±20 lines) from target_path,
    enriched with AST symbol detection and the crash frame marked at line L<n>.
    """
    try:
        source_text = target_path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return None

    lines = source_text.splitlines()
    n_lines = len(lines)
    if n_lines == 0:
        return None

    target_line = max(1, min(target_line, n_lines))

    func_start: Optional[int] = None
    func_end: Optional[int] = None
    qual_name = func_name or ""
    parent_class: Optional[str] = None

    if target_path.suffix.lower() == ".py":
        try:
            tree = ast.parse(source_text, filename=str(target_path))
            for node in tree.body:
                if isinstance(node, ast.ClassDef):
                    c_end = getattr(node, "end_lineno", node.lineno)
                    if node.lineno <= target_line <= c_end:
                        parent_class = node.name
                        for m in node.body:
                            if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                                m_end = getattr(m, "end_lineno", m.lineno)
                                if m.lineno <= target_line <= m_end:
                                    func_start = m.lineno
                                    func_end = m_end
                                    qual_name = f"{parent_class}.{m.name}"
                                    break
                        if func_start:
                            break
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    f_end = getattr(node, "end_lineno", node.lineno)
                    if node.lineno <= target_line <= f_end:
                        func_start = node.lineno
                        func_end = f_end
                        qual_name = node.name
                        break

            matched_by_line = qual_name.split(".")[-1] if qual_name else ""
            if func_name and matched_by_line != func_name:
                drift_match = None
                drift_parent = None
                for node in tree.body:
                    if isinstance(node, ast.ClassDef):
                        for m in node.body:
                            if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and m.name == func_name:
                                drift_match = m
                                drift_parent = node.name
                                break
                        if drift_match:
                            break
                    elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == func_name:
                        drift_match = node
                        break

                if drift_match:
                    func_start = drift_match.lineno
                    func_end = getattr(drift_match, "end_lineno", drift_match.lineno)
                    parent_class = drift_parent
                    qual_name = f"{parent_class}.{drift_match.name}" if drift_parent else drift_match.name
                    target_line = func_start
        except Exception:
            pass
    elif target_path.suffix.lower() in POLYGLOT_EXTENSIONS:
        try:
            poly_syms, _ = extract_polyglot_symbols(target_path, source_text, prefer_treesitter=True, include_details=False)
            for s in poly_syms:
                is_multiline_handler = s.kind == "constant" and (s.end_line - s.start_line) >= 5
                if (
                    s.kind not in ("class", "interface", "struct", "enum", "trait", "impl", "object", "type", "constant")
                    or is_multiline_handler
                ):
                    if s.start_line <= target_line <= s.end_line:
                        func_start = s.start_line
                        func_end = s.end_line
                        qual_name = f"{s.parent_class}.{s.name}" if s.parent_class else s.name
                        break
            if func_start is None and func_name:
                short_fn = func_name.split(".")[-1].split("::")[-1]
                for s in poly_syms:
                    if s.name == short_fn and s.kind not in ("class", "interface", "struct", "enum", "trait", "impl"):
                        func_start = s.start_line
                        func_end = s.end_line
                        qual_name = f"{s.parent_class}.{s.name}" if s.parent_class else s.name
                        target_line = func_start
                        break
        except Exception:
            pass

    # Universal statement drift reconciliation:
    if code_expr and code_expr.strip():
        clean_expr = code_expr.strip()
        cur_line = lines[target_line - 1] if 0 <= target_line - 1 < n_lines else ""
        if clean_expr not in cur_line:
            search_min = max(1, target_line - 30)
            search_max = min(n_lines, target_line + 30)
            if func_start and func_end:
                search_min = max(1, min(search_min, func_start))
                search_max = min(n_lines, max(search_max, func_end))

            found = False
            for l_idx in range(search_min, search_max + 1):
                if clean_expr in lines[l_idx - 1]:
                    target_line = l_idx
                    found = True
                    break
            if not found:
                tokens = [
                    t for t in re.findall(r"[A-Za-z0-9_]+", clean_expr)
                    if len(t) >= 3 and t.lower() not in (
                        "self", "def", "return", "true", "false", "none", "function",
                        "const", "let", "var", "async", "await", "import", "export"
                    )
                ]
                if tokens:
                    best_score = 0
                    best_idx = target_line
                    for l_idx in range(search_min, search_max + 1):
                        score = sum(1 for tok in tokens if tok in lines[l_idx - 1])
                        if score > best_score:
                            best_score = score
                            best_idx = l_idx
                    if best_score >= 1:
                        target_line = best_idx

    slice_start = max(1, target_line - 20)
    slice_end = min(n_lines, target_line + 20)

    if func_start is not None and func_start >= target_line - 28:
        slice_start = min(slice_start, func_start)
    if func_end is not None and func_end <= target_line + 28:
        slice_end = max(slice_end, func_end)

    if slice_end - slice_start > 50:
        slice_start = max(1, target_line - 20)
        slice_end = min(n_lines, target_line + 20)

    formatted_lines: List[str] = []
    for l_idx in range(slice_start, slice_end + 1):
        code_line = lines[l_idx - 1]
        if l_idx == target_line:
            formatted_lines.append(f"L{l_idx}: {code_line}  # <--- [CRASH FRAME: L{l_idx}]")
        else:
            formatted_lines.append(f"L{l_idx}: {code_line}")

    rel_path = None
    candidate_roots = [Path.cwd()]
    if log_path:
        candidate_roots.append(log_path.parent)
        if log_path.parent != log_path.parent.parent:
            candidate_roots.append(log_path.parent.parent)

    for root_dir in candidate_roots:
        try:
            rel_path = target_path.relative_to(root_dir)
            break
        except Exception:
            pass

    if rel_path is None:
        rel_path = target_path.name

    fence_lang = fence_language_for_path(target_path)

    header = f"📍 {rel_path}:{target_line}"
    if qual_name:
        header += f" (in `{qual_name}`)"
    header += f" [L{slice_start}-L{slice_end}]:"

    return f"{header}\n```{fence_lang}\n" + "\n".join(formatted_lines) + "\n```"


def _extract_stack_trace_source_slices(
    traceback_blocks: List[str],
    error_lines: List[str],
    log_path: Optional[Path] = None,
    max_slices: int = 2,
) -> List[str]:
    """
    Extract referenced source code slices for frames in traceback_blocks and error_lines.
    Prioritizes innermost (deepest) project frames in reverse call order across
    Python, Node.js/TypeScript, Rust, and Go crash signatures.
    """
    tb_python_pattern = lazy_compile(
        r'File\s+["\'](?P<path>[^"\']+)["\'],\s+line\s+(?P<line>\d+)(?:,\s+in\s+(?P<func>[A-Za-z0-9_<>.]+))?'
    )
    pytest_pattern = lazy_compile(
        r'^(?:L\d+:\s+)?(?P<path>[A-Za-z0-9_./\\-]+\.[a-zA-Z0-9_]+):(?P<line>\d+):\s+in\s+(?P<func>[A-Za-z0-9_<>.]+)'
    )
    node_pattern = lazy_compile(
        r'^\s*(?:L\d+:\s+)?at\s+(?:(?P<func>[A-Za-z0-9_$.<>]+)\s+\((?P<path>[^:\n\r\t()]+):(?P<line>\d+)(?::\d+)?\)|(?P<path_anon>[^:\n\r\t()]+):(?P<line_anon>\d+)(?::\d+)?)'
    )
    rust_pattern = lazy_compile(
        r'(?:panicked at [^,]+,\s+|-->\s+|\d+:\s+)?(?P<path>[A-Za-z0-9_./\\-]+\.rs):(?P<line>\d+)(?::(?P<col>\d+))?(?:\s+-\s+(?P<func>[A-Za-z0-9_:<>]+))?'
    )
    go_pattern = lazy_compile(
        r'^\s*(?:L\d+:\s+)?(?P<path>[A-Za-z0-9_./\\-]+\.go):(?P<line>\d+)(?:\s+\+0x[0-9a-fA-F]+)?'
    )
    generic_bracket_pattern = lazy_compile(
        r'[\(\[](?P<path>[A-Za-z0-9_./\\-]+\.(?:py|ts|tsx|js|jsx|rs|go|c|cpp|h)):(?P<line>\d+)[\)\]]'
    )
    generic_colon_pattern = lazy_compile(
        r'(?:^|\s)(?P<path>[A-Za-z0-9_./\\-]+\.(?:py|ts|tsx|js|jsx|rs|go|c|cpp|h)):(?P<line>\d+)(?::\d+)?'
    )

    candidate_frames: List[Tuple[str, int, Optional[str], Optional[str]]] = []

    for tb_block in traceback_blocks:
        tb_lines = tb_block.splitlines()
        for idx, raw_l in enumerate(tb_lines):
            tb_line = re.sub(r"^L\d+:\s+", "", raw_l)

            m_tb = tb_python_pattern.search(tb_line)
            if m_tb:
                next_expr = None
                if idx + 1 < len(tb_lines):
                    cand = re.sub(r"^L\d+:\s+", "", tb_lines[idx + 1]).strip()
                    if not cand.startswith("File ") and not cand.startswith("Traceback") and not any(cand.startswith(k) for k in ("Error:", "Exception:", "TypeError:", "ValueError:", "OperationalError:")):
                        next_expr = cand
                candidate_frames.append(
                    (m_tb.group("path"), int(m_tb.group("line")), m_tb.group("func"), next_expr)
                )
                continue

            m_py = pytest_pattern.search(tb_line)
            if m_py:
                candidate_frames.append(
                    (m_py.group("path"), int(m_py.group("line")), m_py.group("func"), None)
                )
                continue

            m_node = node_pattern.search(tb_line)
            if m_node:
                p_node = m_node.group("path") or m_node.group("path_anon")
                l_node = m_node.group("line") or m_node.group("line_anon")
                f_node = m_node.group("func")
                if p_node and l_node:
                    candidate_frames.append((p_node, int(l_node), f_node, None))
                    continue

            m_rust = rust_pattern.search(tb_line)
            if m_rust:
                p_rs = m_rust.group("path")
                l_rs = m_rust.group("line")
                f_rs = m_rust.group("func")
                if p_rs and l_rs:
                    candidate_frames.append((p_rs, int(l_rs), f_rs, None))
                    continue

            m_go = go_pattern.search(tb_line)
            if m_go:
                p_go = m_go.group("path")
                l_go = m_go.group("line")
                f_go = None
                if idx > 0:
                    prev = re.sub(r"^L\d+:\s+", "", tb_lines[idx - 1]).strip()
                    if "(" in prev and not prev.startswith(("panic:", "goroutine ", "created by ")):
                        f_go = prev.split("(")[0].strip()
                if p_go and l_go:
                    candidate_frames.append((p_go, int(l_go), f_go, None))
                    continue

    for err_line in error_lines:
        clean_err = re.sub(r"^L\d+:\s+", "", err_line).strip()
        m_node = node_pattern.search(clean_err)
        if m_node:
            p_node = m_node.group("path") or m_node.group("path_anon")
            l_node = m_node.group("line") or m_node.group("line_anon")
            f_node = m_node.group("func")
            if p_node and l_node:
                candidate_frames.append((p_node, int(l_node), f_node, None))
                continue

        m_rust = rust_pattern.search(clean_err)
        if m_rust:
            p_rs = m_rust.group("path")
            l_rs = m_rust.group("line")
            f_rs = m_rust.group("func")
            if p_rs and l_rs:
                candidate_frames.append((p_rs, int(l_rs), f_rs, None))
                continue

        m_go = go_pattern.search(clean_err)
        if m_go:
            p_go = m_go.group("path")
            l_go = m_go.group("line")
            if p_go and l_go:
                candidate_frames.append((p_go, int(l_go), None, None))
                continue

        m_brk = generic_bracket_pattern.search(clean_err)
        if m_brk:
            candidate_frames.append((m_brk.group("path"), int(m_brk.group("line")), None, None))
            continue

        m_col = generic_colon_pattern.search(clean_err)
        if m_col:
            candidate_frames.append((m_col.group("path"), int(m_col.group("line")), None, None))
            continue

    if not candidate_frames:
        return []

    def _is_runtime_path(p: Path) -> bool:
        s = str(p).replace("\\", "/")
        return any(
            ign in s
            for ign in (
                "/.venv/",
                "/venv/",
                "/site-packages/",
                "/node_modules/",
                "/lib/python",
                "/rustlib/",
                "/usr/lib/",
                "/usr/local/Cellar/",
                "/System/Library/",
            )
        )

    resolved_candidates: List[Tuple[Path, int, Optional[str], Optional[str]]] = []
    seen_targets: Set[Tuple[str, int]] = set()

    for path_str, line_num, func_name, code_expr in reversed(candidate_frames):
        resolved = _resolve_traceback_source_file(path_str, log_path=log_path)
        if not resolved:
            continue

        target_key = (str(resolved), line_num)
        if target_key in seen_targets:
            continue
        seen_targets.add(target_key)
        resolved_candidates.append((resolved, line_num, func_name, code_expr))

    project_candidates = [c for c in resolved_candidates if not _is_runtime_path(c[0])]
    ordered_candidates = project_candidates if project_candidates else resolved_candidates

    slices: List[str] = []
    for target_path, line_num, func_name, code_expr in ordered_candidates:
        slice_text = _extract_stack_trace_source_slice(
            target_path,
            line_num,
            func_name=func_name,
            code_expr=code_expr,
            log_path=log_path,
        )
        if slice_text:
            slices.append(slice_text)
            if len(slices) >= max_slices:
                break

    return slices


def _extract_fast_log_digest_and_offset(
    path: Path | str,
    max_bytes: int = 2 * 1024 * 1024,
) -> Tuple[str, int]:
    """
    Pure-Python (<5ms) bounded log scanner and traceback extractor (Blood-Brain Barrier Context Shield).
    """
    p = Path(path)
    if not p.is_file():
        return ("", 1)

    try:
        file_size = p.stat().st_size
        with open(p, "rb") as f:
            raw_bytes = f.read(max_bytes)
        text = raw_bytes.decode("utf-8", errors="replace")
    except Exception:
        return ("", 1)

    lines = text.splitlines()
    total_lines = len(lines)
    size_kb = file_size / 1024.0

    traceback_blocks: List[str] = []
    error_lines: List[str] = []
    seen_errors = set()
    first_error_line: Optional[int] = None

    i = 0
    in_tb = False
    cur_tb: List[str] = []
    ERROR_KEYWORDS = ("error", "critical", "fatal", "exception", "panic", "panicked", "failure")

    while i < total_lines:
        line = lines[i]
        line_num = i + 1
        line_lower = line.lower()

        is_tb_header = (
            "traceback (most recent call last):" in line_lower
            or "stack backtrace:" in line_lower
            or line_lower.startswith("goroutine ")
            or bool(re.search(r':\d+:\s+in\s+[A-Za-z0-9_<>.]+', line))
        )
        if is_tb_header:
            if cur_tb:
                traceback_blocks.append("\n".join(cur_tb))
                cur_tb = []
            in_tb = True
            if first_error_line is None:
                if i > 0 and any(kw in lines[i - 1].lower() for kw in ERROR_KEYWORDS):
                    first_error_line = i
                else:
                    first_error_line = line_num
            cur_tb.append(f"L{line_num}: {line}")
            i += 1
            continue

        if not in_tb and line.strip().startswith("at ") and ":" in line:
            in_tb = True
            if cur_tb:
                traceback_blocks.append("\n".join(cur_tb))
                cur_tb = []
            cur_tb.append(f"L{line_num}: {line}")
            i += 1
            continue

        if in_tb:
            is_new_log_record = bool(
                re.match(r"^\d{4}-\d{2}-\d{2}", line)
                or re.match(r"^\[(?:info|debug|warn|trace|notice|metric)\]", line_lower)
            )
            is_tb_continuation = (
                line.startswith((" ", "\t", "E "))
                or any(kw in line_lower for kw in ("traceback", "stack backtrace", "goroutine", "caused by", "panic:"))
                or bool(re.search(r':\d+:\s+in\s+[A-Za-z0-9_<>.]+', line))
                or (("(" in line and ")" in line) and not is_new_log_record)
                or any(line_lower.startswith(k) for k in ("error:", "exception:", "typeerror:", "valueerror:", "operationalerror:", "runtimeerror:", "keyerror:"))
                or "error" in line_lower
                or "exception" in line_lower
            )
            if not is_tb_continuation or is_new_log_record or line.startswith("==="):
                in_tb = False
                traceback_blocks.append("\n".join(cur_tb))
                cur_tb = []
            else:
                cur_tb.append(f"L{line_num}: {line}")
                i += 1
                continue

        if any(kw in line_lower for kw in ERROR_KEYWORDS):
            if first_error_line is None or "[error]" in line_lower or "critical" in line_lower or "fatal" in line_lower or "exception" in line_lower:
                if first_error_line is None or (
                    "[error]" in line_lower and "[error]" not in lines[first_error_line - 1].lower()
                ):
                    first_error_line = line_num
            sig = re.sub(r"0x[0-9a-fA-F]+|\d+", "#", line_lower.strip())[:100]
            if len(error_lines) < 25 and sig not in seen_errors:
                seen_errors.add(sig)
                error_lines.append(f"L{line_num}: {line}")

        i += 1

    if cur_tb:
        traceback_blocks.append("\n".join(cur_tb))

    tail_start = max(0, total_lines - 10)
    tail_lines = [f"L{tail_start + j + 1}: {lines[tail_start + j]}" for j in range(len(lines) - tail_start)]

    if first_error_line is None:
        first_error_line = max(1, total_lines - 50)

    source_slices = _extract_stack_trace_source_slices(
        traceback_blocks, error_lines, log_path=p, max_slices=2
    )

    parts = [
        f"📋 Fast Log Traceback & Error Digest (Zero-Turn Deterministic Error Windows & Frames) for `{p.name}` ({total_lines:,} lines, {size_kb:.1f} KB):"
    ]
    if traceback_blocks:
        parts.append("\n[Traceback Blocks]:")
        parts.extend(traceback_blocks)
    if source_slices:
        parts.append("\n[Auto-Attached Stack Trace Source Slices (±20 Lines)]:")
        parts.extend(source_slices)
    if error_lines:
        parts.append(f"\n[Key Error Lines ({len(error_lines)} found)]:")
        parts.extend(error_lines)
    if tail_lines:
        parts.append(f"\n[Tail (Last {len(tail_lines)} Lines)]:")
        parts.extend(tail_lines)

    digest = "\n".join(parts)
    try:
        from whole_body_compute.redaction import redact_secrets
        digest = redact_secrets(digest)
    except Exception:
        pass
    return (digest, first_error_line)


def _extract_fast_log_digest(path: Path | str, max_bytes: int = 2 * 1024 * 1024) -> str:
    """Convenience helper returning the fast log traceback & error digest string."""
    digest, _ = _extract_fast_log_digest_and_offset(path, max_bytes=max_bytes)
    return digest


_JSONL_TAG_KEYS = (
    "type",
    "event",
    "role",
    "tool",
    "tool_name",
    "status",
    "level",
    "action",
    "kind",
    "name",
)

_JSONL_SUMMARY_KEYS = (
    "message",
    "msg",
    "content",
    "text",
    "error",
    "reason",
    "target",
    "path",
    "command",
    "query",
    "summary",
)


def is_jsonl_path(path: Path | str) -> bool:
    """Return True if *path* has a case-insensitive `.jsonl` suffix (including `transcript.jsonl`)."""
    try:
        return Path(path).suffix.lower() == ".jsonl"
    except Exception:
        return str(path).lower().endswith(".jsonl")


def _compact_jsonl_value(val: Any, max_len: int = 80) -> str:
    if isinstance(val, str):
        flat = " ".join(val.split())
    elif isinstance(val, (dict, list)):
        try:
            flat = json.dumps(val, ensure_ascii=False, separators=(",", ":"))
        except Exception:
            flat = str(val)
    else:
        flat = str(val)
    if len(flat) > max_len:
        return flat[: max_len - 3] + "..."
    return flat


def _summarize_jsonl_record(line_no: int, raw_line: str, max_len: int = 120) -> Tuple[str, Optional[Dict[str, Any]], bool]:
    """Parse one JSONL line into (compact_summary, parsed_dict_or_none, is_malformed)."""
    try:
        obj = json.loads(raw_line)
    except Exception:
        preview = " ".join(raw_line.split())
        if len(preview) > 72:
            preview = preview[:69] + "..."
        return (f"L{line_no}: [malformed json] {preview}", None, True)

    if not isinstance(obj, dict):
        return (f"L{line_no}: {_compact_jsonl_value(obj, max_len=max_len)}", None, False)

    tags: List[str] = []
    for k in _JSONL_TAG_KEYS:
        v = obj.get(k)
        if v is not None and v != "":
            tags.append(f"{k}={_compact_jsonl_value(v, max_len=28)}")
            if len(tags) >= 3:
                break

    detail = ""
    for k in _JSONL_SUMMARY_KEYS:
        v = obj.get(k)
        if v is not None and v != "":
            detail = f"{k}={_compact_jsonl_value(v, max_len=64)}"
            break

    if not tags and not detail:
        kv_parts = [f"{k}={_compact_jsonl_value(v, max_len=28)}" for k, v in list(obj.items())[:3]]
        body = ", ".join(kv_parts)
    elif tags and detail:
        body = f"{' '.join(tags)} | {detail}"
    else:
        body = " ".join(tags) if tags else detail

    if len(body) > max_len:
        body = body[: max_len - 3] + "..."
    return (f"L{line_no}: {body}", obj, False)


def extract_fast_jsonl_slice(
    path: Path | str,
    *,
    raw_text: Optional[str] = None,
    tail_lines: int = 12,
    max_chars: int = 3200,
    max_digest_items: int = 10,
    max_line_chars: int = 200,
    max_bytes: int = 2 * 1024 * 1024,
) -> str:
    """Deterministic JSONL tail + older-record key-field digest (<50ms, bypasses LLM scout).

    Keeps the most recent *tail_lines* records and a compact schema/key-field digest of
    older lines while gracefully handling malformed JSON lines.
    """
    fpath = Path(path)
    text = raw_text
    if text is None:
        try:
            fsize = fpath.stat().st_size
            with open(fpath, "rb") as fh:
                if fsize > max_bytes:
                    head_raw = fh.read(max_bytes // 4)
                    fh.seek(max(0, fsize - (max_bytes - len(head_raw))))
                    tail_raw = fh.read()
                    text = head_raw.decode("utf-8", errors="replace") + "\n" + tail_raw.decode("utf-8", errors="replace")
                else:
                    text = fh.read().decode("utf-8", errors="replace")
        except Exception:
            return ""

    raw_lines = [(idx, ln.strip()) for idx, ln in enumerate(text.splitlines(), start=1) if ln.strip()]
    if not raw_lines:
        return ""

    total_records = len(raw_lines)
    eff_tail = max(1, min(tail_lines, total_records))
    older = raw_lines[:-eff_tail] if total_records > eff_tail else []
    recent = raw_lines[-eff_tail:]

    parts: List[str] = [
        f"📋 Deterministic JSONL Fast-Slice (`{fpath.name}`, {total_records:,} records; older={len(older):,}, tail={len(recent):,}):"
    ]

    if older:
        schema_keys: List[str] = []
        schema_seen: Set[str] = set()
        tag_counts: Dict[str, int] = {}
        malformed_older = 0
        # Sample evenly if older is very large to keep latency strictly <10ms
        max_scan = 400
        if len(older) > max_scan:
            step = max(1, len(older) // max_scan)
            scanned = older[::step][:max_scan]
        else:
            scanned = older

        digest_samples: List[str] = []
        sample_stride = max(1, len(scanned) // max(1, max_digest_items))

        for s_idx, (ln_no, ln_str) in enumerate(scanned):
            summary_str, parsed_obj, is_bad = _summarize_jsonl_record(ln_no, ln_str, max_len=110)
            if is_bad:
                malformed_older += 1
            elif parsed_obj is not None:
                for k in parsed_obj.keys():
                    ks = str(k)
                    if ks not in schema_seen:
                        schema_seen.add(ks)
                        schema_keys.append(ks)
                for tk in ("type", "event", "role", "tool", "tool_name", "status", "level"):
                    tv = parsed_obj.get(tk)
                    if tv is not None and tv != "":
                        label = f"{tk}={_compact_jsonl_value(tv, max_len=24)}"
                        tag_counts[label] = tag_counts.get(label, 0) + 1
                        break
            if len(digest_samples) < max_digest_items and (s_idx % sample_stride == 0 or is_bad):
                digest_samples.append(f"  - {summary_str}")

        parts.append(f"[Older Records Digest (L{older[0][0]}-L{older[-1][0]}, {len(older):,} records, malformed={malformed_older})]:")
        if schema_keys:
            key_preview = ", ".join(schema_keys[:12])
            if len(schema_keys) > 12:
                key_preview += f", +{len(schema_keys) - 12} more"
            parts.append(f"  Keys: {key_preview}")
        if tag_counts:
            top_tags = sorted(tag_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:6]
            parts.append("  Distribution: " + ", ".join(f"{k} ({v})" for k, v in top_tags))
        older_budget = max(400, int(max_chars * 0.42))
        used_older = sum(len(p) + 1 for p in parts)
        for sample_ln in digest_samples:
            if used_older + len(sample_ln) + 1 > older_budget:
                break
            parts.append(sample_ln)
            used_older += len(sample_ln) + 1

    parts.append(f"[Recent Tail (Last {len(recent)} Records, L{recent[0][0]}-L{recent[-1][0]})]:")
    remaining_for_tail = max(400, max_chars - sum(len(p) + 1 for p in parts) - 32)
    per_tail_cap = max(80, min(max_line_chars, (remaining_for_tail // max(1, len(recent))) - 10))
    for ln_no, ln_str in recent:
        summary_str, parsed_obj, is_bad = _summarize_jsonl_record(ln_no, ln_str, max_len=per_tail_cap)
        if is_bad or parsed_obj is None or len(ln_str) > per_tail_cap:
            parts.append(f"  {summary_str}")
        else:
            parts.append(f"  L{ln_no}: {ln_str}")

    digest = "\n".join(parts)
    if len(digest) > max_chars:
        digest = digest[: max(200, max_chars - 24)] + "\n... [jsonl slice capped]"

    try:
        from whole_body_compute.redaction import redact_secrets

        digest = redact_secrets(digest)
    except Exception:
        pass
    return digest


_extract_fast_jsonl_slice = extract_fast_jsonl_slice


_SHELL_OUTPUT_TOOL_NAMES = {
    "run_command",
    "bash",
    "sh",
    "zsh",
    "cmd",
    "powershell",
    "terminal",
    "execute_command",
    "run_terminal_cmd",
    "developer__shell",
    "tool_output",
    "post_tool",
}

_GIT_PORCELAIN_LINE_RE = lazy_compile(
    r"^(?:[MADRCU?!][ MADRCU?!]| [MADRCU?!])\s+\S+"
)
_PYTEST_ITEM_RE = lazy_compile(
    r"^(?:\S+::\S+\s+(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)\b|(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)\s+\S+::\S+)"
)
_PYTEST_DOT_PROGRESS_RE = lazy_compile(r"^[.sFxEX]+\s*(?:\[\s*\d+%\])?\s*$")
_CARGO_ITEM_RE = lazy_compile(r"^test\s+(\S+)\s+\.\.\.\s+(ok|FAILED|ignored)\b")
_GO_RUN_RE = lazy_compile(r"^===\s+(?:RUN|PAUSE|CONT)\s+(\S+)")
_GO_RESULT_RE = lazy_compile(r"^---\s+(PASS|FAIL|SKIP):\s+(\S+)")
_GO_PKG_OK_RE = lazy_compile(r"^(?:ok|\?)\s+\S+")
_JEST_PASS_RE = lazy_compile(r"^\s*(?:PASS\s+\S+|[✓✔]\s+)")
_JEST_FAIL_RE = lazy_compile(r"^\s*(?:FAIL\s+\S+|[✕×●]\s+)")
_FAILURE_SECTION_START_RE = lazy_compile(
    r"^(?:={3,}\s*(?:FAILURES|ERRORS|short test summary info)\s*={3,}|failures:\s*$|Summary of all failing tests\b)"
)
_FAILURE_SECTION_STOP_RE = lazy_compile(
    r"^(?:={3,}\s*(?:warnings summary|slowest .* durations)\s*={3,}|-{3,}\s*generated xml\b|={3,}\s*.*(?:\bpassed\b|\bfailed\b|\berrors?\b|\bskipped\b).*={3,}\s*$)"
)
_FINAL_TEST_SUMMARY_RE = lazy_compile(
    r"^(?:={3,}\s*.*(?:\bpassed\b|\bfailed\b|\berrors?\b).*={3,}\s*$|test result:\s+(?:ok|FAILED)\..*|(?:Test Suites|Tests):\s+.*(?:passed|failed).*|\d+\s+(?:failed|passed).*\bin\s+[\d.]+s|FAIL\s+\S+\s+[\d.]+s)"
)
_GREP_LINE_RE = lazy_compile(
    r"^(?!https?://)(?P<file>[^\s:\0][^:\0]{0,240}):(?P<line>\d{1,7})(?::|-)(?P<text>.*)$"
)
_RG_HEADING_LINE_RE = lazy_compile(r"^(?P<line>\d{1,7})(?::|-)(?P<text>.*)$")
_LINTER_DIAG_RE = lazy_compile(
    r"^(?P<file>[^\s:\0][^:\0]{0,220}):(?P<line>\d{1,7}):(?P<col>\d{1,5}):\s+"
    r"(?P<code>[A-Z]{1,6}\d{1,5}|error|warning|note)\b\s*(?P<msg>.*)$"
)
_RUFF_FULL_HEAD_RE = lazy_compile(
    r"^(?P<code>[A-Z]{1,6}\d{1,5})\s+(?:\[\*\]\s+)?(?P<msg>.+?)\s*$"
)
_LINTER_ARROW_RE = lazy_compile(
    r"^\s*-->\s+(?P<file>[^\s:\0][^:\0]{0,220}):(?P<line>\d{1,7}):(?P<col>\d{1,5})\s*$"
)
_LS_LONG_LINE_RE = lazy_compile(
    r"^[d\-lcbpsD][rwxstST\-]{9}[+@.]?\s+\d+\s+\S+\s+\S+\s+[0-9.,]+[BKMGTPEZY]?\s+"
)
_HARNESS_SHELL_WRAPPER_PREFIXES = (
    "Created At:",
    "Completed At:",
    "Command exited with code ",
    "Command output:",
    "A pre-tool hook changed the arguments",
)

_SHELL_CD_CHAIN_RE = lazy_compile(
    r"^(?:cd\s+(?:\"[^\"]+\"|'[^']+'|[^&;\n]+?)\s*(?:&&|;)\s*)+",
    re.IGNORECASE,
)
_SHELL_ENV_ASSIGN_RE = lazy_compile(
    r"^(?:(?:env|export)\s+)?(?:[A-Za-z_][A-Za-z0-9_]*=(?:\"(?:[^\"\\]|\\.)*\"|'[^']*'|[^\s;&|]+)\s*(?:(?:&&|;)\s*)?)+"
)
_SHELL_UV_RUN_RE = lazy_compile(
    r"^(?:(?:[^\s/]+/)*uv)\s+run\s+"
    r"(?:(?:"
    r"--quiet|-q|--no-sync|--frozen|--offline|--locked|--no-dev|--all-extras|-s|--no-project|--active|"
    r"(?:--with|--python|--directory|--project|--extra)(?:=[^\s]+|\s+[^\s]+)"
    r")\s+)*"
)
_SHELL_PY_MOD_RE = lazy_compile(r"^(?:(?:[^\s/]+/)*python3?(?:\.\d+)?)\s+-m\s+")
_SHELL_CMD_RUFF_RE = lazy_compile(r"^(?:(?:[^\s/]+/)*ruff)\b")
_SHELL_CMD_PY_INLINE_RE = lazy_compile(r"^(?:(?:[^\s/]+/)*python3?(?:\.\d+)?)\s+-(?:[A-Za-z]*c)\b")
_SHELL_CMD_SWIFT_RE = lazy_compile(r"^(?:(?:[^\s/]+/)*swift)\s+(?:build|test|run)\b")
_SHELL_CMD_PYTEST_RE = lazy_compile(r"^(?:(?:[^\s/]+/)*pytest)\b")
_SHELL_CMD_RG_RE = lazy_compile(r"^(?:(?:[^\s/]+/)*(?:rg|grep|egrep|fgrep))\b")
_SHELL_CMD_GIT_DIFF_RE = lazy_compile(r"^(?:(?:[^\s/]+/)*git)\s+(?:-[A-Za-z]\s+\S+\s+)*(?:diff|status|show)\b")
_SHELL_CMD_LS_RE = lazy_compile(r"^(?:(?:[^\s/]+/)*ls)\b")

_RUFF_CRITICAL_CODE_RE = lazy_compile(
    r"^(?:E9\d*|F82[123]|F831|F63[1234]|F404|F70\d|PLE\d+|SyntaxError|error)$"
)
_SWIFT_PROGRESS_RE = lazy_compile(
    r"^\s*(?:\[\d+/\d+\]\s+(?:Compiling|Planning|Linking|Emitting|Merging|Copying|Applying|Write|Building)\b|"
    r"(?:Fetching|Cloning|Computing version|Creating working copy|Working copy of|Compiling |Linking |Building for ))"
)
_SWIFT_DIAG_RE = lazy_compile(
    r"(?:^[^:\s]+:\d+(?::\d+)?:\s*(?:fatal\s+)?(?:error|warning|note):|^\s*(?:fatal\s+)?(?:error|warning):)"
)
_SWIFT_SUMMARY_RE = lazy_compile(
    r"(?:Build complete!|Build of product\s+.+\s+complete!|Build failed|Command exited with code \d+|"
    r"Test Suite\s+'.+'\s+(?:passed|failed)|Executed \d+ tests?)"
)
_PY_ERROR_LINE_RE = lazy_compile(
    r"^(?:[A-Za-z_][\w.]*(?:Error|Exception):|SyntaxError:|Command exited with code \d+)"
)


def _unwrap_shell_command_prefix(cmd: str) -> str:
    """
    Strip leading `cd <dir> &&` / `cd <dir>;` chains, `KEY=VAL` env-var assignments
    (including quoted values like `FOO="bar baz"`), `uv run [flags]`, and `python3 -m`
    wrappers so inner commands route cleanly to their appropriate compactors.
    """
    s = (cmd or "").strip()
    if not s:
        return ""
    for _ in range(6):
        prev = s
        s = _SHELL_CD_CHAIN_RE.sub("", s, count=1).strip()
        s = _SHELL_ENV_ASSIGN_RE.sub("", s, count=1).strip()
        s = _SHELL_UV_RUN_RE.sub("", s, count=1).strip()
        s = _SHELL_ENV_ASSIGN_RE.sub("", s, count=1).strip()
        if s == prev:
            break
    if _SHELL_PY_MOD_RE.match(s):
        unwrapped = _SHELL_PY_MOD_RE.sub("", s, count=1).strip()
        if unwrapped.startswith(("pytest", "ruff")):
            s = unwrapped
    return s


def _classify_shell_command_compactor(cmd: str) -> Optional[str]:
    """Classify an unwrapped shell command into a specialized output compactor family."""
    inner = _unwrap_shell_command_prefix(cmd)
    if not inner:
        return None
    if _SHELL_CMD_RUFF_RE.match(inner):
        return "ruff"
    if _SHELL_CMD_PY_INLINE_RE.match(inner):
        return "python_inline"
    if _SHELL_CMD_SWIFT_RE.match(inner):
        return "swift_build"
    if _SHELL_CMD_PYTEST_RE.match(inner):
        return "pytest"
    if _SHELL_CMD_RG_RE.match(inner):
        return "rg"
    if _SHELL_CMD_GIT_DIFF_RE.match(inner):
        return "git_diff_status"
    if _SHELL_CMD_LS_RE.match(inner):
        return "ls"
    return None


def _strip_harness_shell_wrapper_lines(lines: List[str]) -> List[str]:
    """Strip leading IDE shell envelope metadata lines so schema detection sees actual stdout."""
    idx = 0
    limit = min(len(lines), 8)
    while idx < limit:
        s = lines[idx].strip()
        if not s or s.startswith(_HARNESS_SHELL_WRAPPER_PREFIXES):
            idx += 1
        else:
            break
    return lines[idx:]


def _looks_like_grep_file_token(token: str) -> bool:
    if not token or token.startswith(("-", "[")):
        return False
    if "/" in token or "\\" in token:
        return True
    dot_idx = token.rfind(".")
    return 0 < dot_idx < len(token) - 1 and token[dot_idx + 1 :].isalnum()


def _detect_cli_stdout_schema(raw_text: str) -> Optional[Tuple[str, Path]]:
    """Fast O(1)-head/tail check for git diff/status, test suite logs, linter diagnostics, rg/grep, and ls -la stdout."""
    if not raw_text:
        return None

    head_chunk = raw_text[:8192]
    tail_chunk = raw_text[-4096:] if len(raw_text) > 4096 else raw_text
    raw_head_lines = head_chunk.splitlines()[:45]
    unwrapped_lines = _strip_harness_shell_wrapper_lines(raw_head_lines)
    sample_lines = [ln for ln in unwrapped_lines[:35] if ln.strip()]
    if not sample_lines:
        return None

    first_ln = sample_lines[0]

    # 1. git diff / git show / git status
    if (
        first_ln.startswith("diff --git ")
        or "\ndiff --git a/" in head_chunk
        or ("\n--- a/" in head_chunk and "\n+++ b/" in head_chunk and "\n@@ -" in head_chunk)
        or (first_ln.startswith("commit ") and "\ndiff --git " in raw_text)
        or first_ln.startswith(("On branch ", "HEAD detached at ", "Changes to be committed:", "Changes not staged for commit:"))
    ):
        return ("git_diff_status", Path("git_diff.patch"))

    if len(sample_lines) >= 8:
        porcelain_hits = sum(1 for ln in sample_lines[:20] if _GIT_PORCELAIN_LINE_RE.match(ln))
        if porcelain_hits >= max(6, int(len(sample_lines[:20]) * 0.75)):
            return ("git_diff_status", Path("git_status.txt"))

    # 1b. ls -la / ls -lt / ls -lh directory listings
    if len(sample_lines) >= 6:
        ls_probe = sample_lines[1:22] if first_ln.startswith("total ") else sample_lines[:21]
        ls_hits = sum(1 for ln in ls_probe if _LS_LONG_LINE_RE.match(ln))
        if ls_hits >= max(5, int(len(ls_probe) * 0.70)):
            return ("dir_listing_stdout", Path("ls_listing.txt"))

    # 2. Test suite stdout (pytest, cargo test, go test, jest/vitest)
    if (
        "test session starts" in head_chunk
        or "=== FAILURES ===" in raw_text
        or "=== ERRORS ===" in raw_text
        or "short test summary info" in tail_chunk
        or "test result: " in tail_chunk
        or ("Test Suites:" in tail_chunk and "Tests:" in tail_chunk)
    ):
        return ("test_suite_stdout", Path("test_suite.log"))

    pytest_hits = 0
    cargo_hits = 0
    go_hits = 0
    jest_hits = 0
    for ln in sample_lines[:25]:
        if _PYTEST_ITEM_RE.match(ln):
            pytest_hits += 1
        elif _CARGO_ITEM_RE.match(ln) or (ln.startswith("running ") and ln.endswith((" test", " tests"))):
            cargo_hits += 1
        elif _GO_RUN_RE.match(ln) or _GO_RESULT_RE.match(ln):
            go_hits += 1
        elif _JEST_PASS_RE.match(ln) or _JEST_FAIL_RE.match(ln):
            jest_hits += 1

    if pytest_hits >= 3 or cargo_hits >= 2 or go_hits >= 2 or jest_hits >= 3:
        return ("test_suite_stdout", Path("test_suite.log"))

    # 3. Linter / typechecker diagnostics (ruff check concise/full, flake8, mypy, eslint, tsc)
    linter_hits = 0
    ruff_art_hits = 0
    pending_ruff_head = False
    for ln in sample_lines[:35]:
        m_lin = _LINTER_DIAG_RE.match(ln)
        if m_lin and _looks_like_grep_file_token(m_lin.group("file")):
            linter_hits += 1
            pending_ruff_head = False
            continue
        m_arr = _LINTER_ARROW_RE.match(ln)
        if m_arr and pending_ruff_head and _looks_like_grep_file_token(m_arr.group("file")):
            linter_hits += 1
            pending_ruff_head = False
            continue
        if _RUFF_FULL_HEAD_RE.match(ln):
            pending_ruff_head = True
            continue
        pending_ruff_head = False
        if ln.lstrip().startswith("|") or re.match(r"^\s*\d+\s*\|", ln):
            ruff_art_hits += 1
    if linter_hits >= 4 or (linter_hits >= 2 and (ruff_art_hits >= 3 or "Found " in tail_chunk)):
        return ("linter_diagnostics_stdout", Path("linter_diagnostics.txt"))

    # 4. rg / grep file:line:text stdout (both --no-heading, PTY --heading, and single-file -n forms)
    if len(sample_lines) >= 5:
        probe = sample_lines[:25]
        grep_hits = 0
        heading_files = 0
        heading_matches = 0
        bare_line_matches = 0
        saw_file_hdr = False
        for ln in probe:
            m = _GREP_LINE_RE.match(ln)
            if m and _looks_like_grep_file_token(m.group("file")):
                grep_hits += 1
                continue
            s_ln = ln.strip()
            if s_ln == "--":
                continue
            if not ln[:1].isspace() and _looks_like_grep_file_token(s_ln) and not _RG_HEADING_LINE_RE.match(s_ln):
                saw_file_hdr = True
                heading_files += 1
            elif _RG_HEADING_LINE_RE.match(s_ln):
                if saw_file_hdr:
                    heading_matches += 1
                else:
                    bare_line_matches += 1
        if grep_hits >= max(5, int(len(probe) * 0.65)):
            return ("grep_grouped_stdout", Path("grep_results.txt"))
        if heading_files >= 1 and heading_matches >= 5:
            return ("grep_grouped_stdout", Path("grep_results.txt"))
        if bare_line_matches >= max(5, int(len(probe) * 0.65)):
            return ("grep_grouped_stdout", Path("grep_results.txt"))

    # 5. SwiftPM / swiftc build & compiler progress stdout
    swift_progress_hits = sum(1 for ln in sample_lines[:35] if _SWIFT_PROGRESS_RE.match(ln))
    if swift_progress_hits >= 5 or (
        swift_progress_hits >= 2 and ("Build complete!" in tail_chunk or "Building for " in head_chunk)
    ):
        return ("swift_build_stdout", Path("swift_build.log"))

    return None


def _build_git_diff_status_digest(lines: List[str], max_bytes: int = 8000) -> str:
    """
    Deterministic `git_diff_status` digest: preserves 100% of modified file paths,
    per-file `+added / -removed` counts, and `@@ ... @@` hunk headers with raw line coordinates.
    """
    has_diff_headers = any(ln.startswith("diff --git ") for ln in lines[:200]) or any(
        ln.startswith("diff --git ") for ln in lines
    )
    if not has_diff_headers:
        # git status (verbose or porcelain)
        branch_hdr: List[str] = []
        grouped: Dict[str, List[str]] = {
            "modified": [],
            "added": [],
            "deleted": [],
            "renamed": [],
            "untracked": [],
            "other": [],
        }
        in_untracked = False
        for ln in lines:
            s = ln.strip()
            if not s:
                continue
            if s.startswith(("On branch ", "HEAD detached at ", "Your branch is ")):
                branch_hdr.append(s)
                continue
            if s.startswith("Untracked files:"):
                in_untracked = True
                continue
            if s.startswith(("Changes to be committed:", "Changes not staged for commit:")):
                in_untracked = False
                continue
            if s.startswith("(use \"git "):
                continue
            m_porc = _GIT_PORCELAIN_LINE_RE.match(ln)
            if m_porc:
                code = ln[:2]
                fpath = ln[2:].strip()
                if "?" in code:
                    grouped["untracked"].append(fpath)
                elif "D" in code:
                    grouped["deleted"].append(fpath)
                elif "A" in code:
                    grouped["added"].append(fpath)
                elif "R" in code:
                    grouped["renamed"].append(fpath)
                elif "M" in code:
                    grouped["modified"].append(fpath)
                else:
                    grouped["other"].append(f"{code.strip()} {fpath}")
            elif s.startswith("modified:"):
                grouped["modified"].append(s.split(":", 1)[1].strip())
            elif s.startswith("new file:"):
                grouped["added"].append(s.split(":", 1)[1].strip())
            elif s.startswith("deleted:"):
                grouped["deleted"].append(s.split(":", 1)[1].strip())
            elif s.startswith("renamed:"):
                grouped["renamed"].append(s.split(":", 1)[1].strip())
            elif in_untracked and ln.startswith(("\t", "  ")):
                grouped["untracked"].append(s)

        out = ["[Git Working Tree Status Digest]:"]
        out.extend(branch_hdr[:3])
        for bucket, items in grouped.items():
            if items:
                out.append(f"  {bucket} ({len(items)}): " + ", ".join(items))
        return "\n".join(out)

    # Full `git diff` / `git show` parser
    commit_preamble: List[str] = []
    files: List[Dict[str, Any]] = []
    cur_file: Optional[Dict[str, Any]] = None
    cur_hunk: Optional[Dict[str, Any]] = None

    for idx, ln in enumerate(lines, start=1):
        if ln.startswith("diff --git "):
            if cur_file is not None:
                files.append(cur_file)
            # Parse `diff --git a/foo b/bar`
            path_part = ln[len("diff --git ") :].strip()
            b_idx = path_part.rfind(" b/")
            if b_idx != -1:
                a_path = path_part[2:b_idx] if path_part.startswith("a/") else path_part[:b_idx]
                b_path = path_part[b_idx + 3 :]
                display_path = b_path if a_path == b_path else f"{a_path} -> {b_path}"
            else:
                display_path = path_part
            cur_file = {
                "path": display_path,
                "status": "modified",
                "added": 0,
                "removed": 0,
                "start_line": idx,
                "hunks": [],
            }
            cur_hunk = None
            continue

        if cur_file is None:
            if len(commit_preamble) < 8 and ln.strip():
                commit_preamble.append(ln[:160])
            continue

        if ln.startswith("new file mode"):
            cur_file["status"] = "added"
        elif ln.startswith("deleted file mode"):
            cur_file["status"] = "deleted"
        elif ln.startswith("rename to "):
            cur_file["status"] = "renamed"
        elif ln.startswith("Binary files "):
            cur_file["status"] = "binary"
        elif ln.startswith("@@ "):
            cur_hunk = {
                "line_no": idx,
                "header": ln[:160],
                "samples": [],
            }
            cur_file["hunks"].append(cur_hunk)
        elif ln.startswith("+") and not ln.startswith("+++"):
            cur_file["added"] += 1
            if cur_hunk is not None and len(cur_hunk["samples"]) < 2 and ln[1:].strip():
                cur_hunk["samples"].append(ln[:110])
        elif ln.startswith("-") and not ln.startswith("---"):
            cur_file["removed"] += 1
            if cur_hunk is not None and len(cur_hunk["samples"]) < 2 and ln[1:].strip():
                cur_hunk["samples"].append(ln[:110])

    if cur_file is not None:
        files.append(cur_file)

    total_add = sum(f["added"] for f in files)
    total_rem = sum(f["removed"] for f in files)
    parts: List[str] = []
    if commit_preamble:
        parts.append("[Commit Header]:")
        parts.extend(commit_preamble)
    parts.append(
        f"[Git Diff File Manifest ({len(files)} file(s), +{total_add} / -{total_rem} lines)]:"
    )
    # 100% file path recall guaranteed first
    for f in files:
        tag = f" [{f['status']}]" if f["status"] != "modified" else ""
        parts.append(
            f"  • {f['path']}{tag} (+{f['added']} / -{f['removed']}, {len(f['hunks'])} hunk(s), raw L{f['start_line']})"
        )

    manifest_str = "\n".join(parts)
    budget = max(2400, max_bytes)
    hunk_lines: List[str] = ["[Modified Hunk Headers]:"]
    used_bytes = len(manifest_str.encode("utf-8", errors="replace")) + 32

    for f in files:
        if not f["hunks"]:
            continue
        file_hdr = f"  {f['path']}:"
        hdr_cost = len(file_hdr) + 1
        if used_bytes + hdr_cost > budget:
            break
        hunk_lines.append(file_hdr)
        used_bytes += hdr_cost
        for hk in f["hunks"]:
            hk_line = f"    L{hk['line_no']}: {hk['header']}"
            if used_bytes + len(hk_line) + 1 > budget:
                break
            hunk_lines.append(hk_line)
            used_bytes += len(hk_line) + 1
            for smp in hk["samples"]:
                smp_line = f"      {smp}"
                if used_bytes + len(smp_line) + 1 <= budget:
                    hunk_lines.append(smp_line)
                    used_bytes += len(smp_line) + 1

    if len(hunk_lines) > 1:
        return manifest_str + "\n" + "\n".join(hunk_lines)
    return manifest_str


def _build_test_suite_stdout_digest(
    lines: List[str],
    max_bytes: int = 8000,
    preserve_fuller_tail: bool = False,
) -> str:
    """
    Deterministic `test_suite_stdout` digest across `pytest`, `cargo test`, `go test`, and `jest`:
    collapses passing progress noise into summary counters while preserving 100.0% of
    middle-of-log and section-grouped `FAILED` / `ERROR` / `AssertionError` blocks.
    When `preserve_fuller_tail=True` (`stdout_compaction` graduated_escalate), retains fuller
    warning/tail lines so the agent does not need a verbose retry turn.
    """
    passed_count = 0
    failed_count = 0
    skipped_count = 0
    error_count = 0

    in_failure_section = False
    in_inline_failure = False
    in_noise_section = False
    warning_lines_collapsed = 0
    retained_warning_tail: List[str] = []
    pending_run_header: Optional[Tuple[int, str]] = None
    recent_context_buf: List[Tuple[int, str]] = []
    failure_lines: List[str] = []
    summary_lines: List[str] = []
    emitted_line_nos: set[int] = set()

    def _emit_failure_line(lno: int, text: str) -> None:
        if lno not in emitted_line_nos:
            emitted_line_nos.add(lno)
            failure_lines.append(f"L{lno}: {text}")

    for idx, ln in enumerate(lines, start=1):
        stripped = ln.strip()

        if _FINAL_TEST_SUMMARY_RE.match(stripped) or re.match(
            r"^(?:Command exited with code|Exit code:?|exit status)\s+\d+\.?$",
            stripped,
            re.IGNORECASE,
        ):
            in_failure_section = False
            in_inline_failure = False
            in_noise_section = False
            summary_lines.append(f"L{idx}: {ln}")
            continue

        if _FAILURE_SECTION_START_RE.match(stripped):
            in_failure_section = True
            in_inline_failure = False
            in_noise_section = False
            _emit_failure_line(idx, ln)
            continue

        if _FAILURE_SECTION_STOP_RE.match(stripped):
            in_failure_section = False
            in_inline_failure = False
            in_noise_section = True
            if preserve_fuller_tail and stripped:
                retained_warning_tail.append(f"L{idx}: {ln}")
            continue

        if in_noise_section:
            if stripped:
                warning_lines_collapsed += 1
                if preserve_fuller_tail:
                    retained_warning_tail.append(f"L{idx}: {ln}")
            continue

        if in_failure_section:
            _emit_failure_line(idx, ln)
            continue

        # Classify explicit passing / skipped / running progress lines
        m_py = _PYTEST_ITEM_RE.match(stripped)
        if m_py:
            outcome = m_py.group(1) or m_py.group(2)
            if outcome in ("PASSED", "XPASS"):
                passed_count += 1
                in_inline_failure = False
                pending_run_header = None
                recent_context_buf.clear()
                continue
            if outcome in ("SKIPPED", "XFAIL"):
                skipped_count += 1
                in_inline_failure = False
                pending_run_header = None
                recent_context_buf.clear()
                continue
            if outcome == "FAILED":
                failed_count += 1
                in_inline_failure = True
                _emit_failure_line(idx, ln)
                continue
            if outcome == "ERROR":
                error_count += 1
                in_inline_failure = True
                _emit_failure_line(idx, ln)
                continue

        if _PYTEST_DOT_PROGRESS_RE.match(stripped):
            passed_count += stripped.count(".")
            skipped_count += stripped.count("s")
            failed_count += stripped.count("F")
            error_count += stripped.count("E")
            continue

        m_cargo = _CARGO_ITEM_RE.match(stripped)
        if m_cargo:
            outcome = m_cargo.group(2)
            if outcome == "ok":
                passed_count += 1
                in_inline_failure = False
                pending_run_header = None
                recent_context_buf.clear()
                continue
            if outcome == "ignored":
                skipped_count += 1
                in_inline_failure = False
                continue
            if outcome == "FAILED":
                failed_count += 1
                in_inline_failure = True
                _emit_failure_line(idx, ln)
                continue

        m_go_run = _GO_RUN_RE.match(stripped)
        if m_go_run:
            in_inline_failure = False
            pending_run_header = (idx, ln)
            recent_context_buf.clear()
            continue

        m_go_res = _GO_RESULT_RE.match(stripped)
        if m_go_res:
            outcome = m_go_res.group(1)
            if outcome == "PASS":
                passed_count += 1
                in_inline_failure = False
                pending_run_header = None
                recent_context_buf.clear()
                continue
            if outcome == "SKIP":
                skipped_count += 1
                in_inline_failure = False
                pending_run_header = None
                recent_context_buf.clear()
                continue
            if outcome == "FAIL":
                failed_count += 1
                if pending_run_header is not None:
                    _emit_failure_line(*pending_run_header)
                    pending_run_header = None
                for ctx_lno, ctx_txt in recent_context_buf:
                    _emit_failure_line(ctx_lno, ctx_txt)
                recent_context_buf.clear()
                _emit_failure_line(idx, ln)
                in_inline_failure = True
                continue

        if _GO_PKG_OK_RE.match(stripped):
            in_inline_failure = False
            pending_run_header = None
            recent_context_buf.clear()
            continue

        if _JEST_PASS_RE.match(ln):
            passed_count += 1
            in_inline_failure = False
            pending_run_header = None
            recent_context_buf.clear()
            continue

        if stripped.startswith(("running ", "Running unittests", "Doc-tests ", "collecting ...")) or (
            stripped.startswith("platform ") and "pytest-" in stripped
        ) or stripped.startswith(("rootdir:", "configfile:", "plugins:", "collected ")):
            if stripped.startswith("collected "):
                summary_lines.insert(0, f"L{idx}: {ln}")
            continue

        # Detect inline / middle-of-log failure blocks
        is_inline_fail_trigger = bool(
            _JEST_FAIL_RE.match(ln)
            or "AssertionError" in ln
            or ln.startswith("E   ")
            or ln.startswith("E\t")
            or "Traceback (most recent call last):" in ln
            or "panicked at " in ln
            or stripped.startswith(("FAIL\t", "FAIL ", "FAILED ", "ERROR ", "--- FAIL:"))
            or re.search(r"\b(?:FAILED|AssertionError|TypeError|ValueError|KeyError|RuntimeError|ImportError|SyntaxError)\b", ln)
        )

        if is_inline_fail_trigger:
            if pending_run_header is not None:
                _emit_failure_line(*pending_run_header)
                pending_run_header = None
            for ctx_lno, ctx_txt in recent_context_buf[-4:]:
                _emit_failure_line(ctx_lno, ctx_txt)
            recent_context_buf.clear()
            in_inline_failure = True
            _emit_failure_line(idx, ln)
            continue

        if in_inline_failure:
            if not stripped:
                _emit_failure_line(idx, ln)
            elif ln.startswith((" ", "\t", ">", "E ", "+", "-")) or ":" in stripped or stripped.startswith("_"):
                _emit_failure_line(idx, ln)
            else:
                in_inline_failure = False
                recent_context_buf.append((idx, ln))
                if len(recent_context_buf) > 6:
                    recent_context_buf.pop(0)
        else:
            if stripped:
                recent_context_buf.append((idx, ln))
                if len(recent_context_buf) > 6:
                    recent_context_buf.pop(0)

    if not summary_lines and lines:
        for idx in range(max(1, len(lines) - 4), len(lines) + 1):
            if lines[idx - 1].strip():
                summary_lines.append(f"L{idx}: {lines[idx - 1]}")

    warn_suffix = (
        f" | {warning_lines_collapsed:,} warning-lines collapsed" if warning_lines_collapsed > 0 else ""
    )
    header = (
        f"[Test Suite Semantic Digest: {passed_count:,} passed collapsed | "
        f"{failed_count} failed | {error_count} error(s) | {skipped_count} skipped{warn_suffix}]"
    )
    out_parts: List[str] = [header]
    if failure_lines:
        out_parts.append(f"[Retained Failure & Assertion Blocks ({len(failure_lines)} lines, 100% recall)]:")
        # Guarantee 100% retention of failure signal lines up to generous safety ceiling
        hard_cap_chars = max(16000, max_bytes * 2)
        joined_failures = "\n".join(failure_lines)
        if len(joined_failures) <= hard_cap_chars:
            out_parts.append(joined_failures)
        else:
            # Even on massive 50-test failure cascades, retain every FAILED/ERROR/E-assert line + top context
            critical_only = [
                fl
                for fl in failure_lines
                if any(k in fl for k in ("FAILED", "FAIL", "ERROR", "AssertionError", ": E   ", "panicked at", "Error:"))
            ]
            out_parts.append("\n".join(failure_lines[:120]))
            out_parts.append("...[additional verbose stack frames condensed; all failure assertions retained below]...")
            out_parts.extend(critical_only[:120])
    else:
        out_parts.append("[All Passing - 0 Failure / Error Blocks Detected]")

    if preserve_fuller_tail:
        if retained_warning_tail:
            tail_budget_lines = retained_warning_tail[-120:]
            out_parts.append(
                f"[Retained Warnings & Diagnostics Tail ({len(tail_budget_lines)} lines, reflex graduated_escalate)]:"
            )
            out_parts.extend(tail_budget_lines)
        elif lines:
            tail_start = max(1, len(lines) - 119)
            raw_tail = [f"L{i}: {lines[i - 1]}" for i in range(tail_start, len(lines) + 1) if lines[i - 1].strip()]
            if raw_tail:
                out_parts.append(
                    f"[Retained Fuller Tail ({len(raw_tail)} lines, reflex graduated_escalate)]:"
                )
                out_parts.extend(raw_tail)

    if summary_lines:
        out_parts.append("[Summary]:")
        out_parts.extend(summary_lines[-6:])

    return "\n".join(out_parts)


def _build_grep_grouped_stdout_digest(lines: List[str], max_bytes: int = 8000) -> str:
    """
    Deterministic `grep_grouped_stdout` digest: groups `rg` / `grep` matches by file path
    (`file.py (N matches): L12, L45...`) preserving 100% of matched files + compact snippets
    for both `--no-heading` (`file:line:text`) and PTY `--heading` (`file\nline:text`) formats.
    """
    grouped: Dict[str, List[Tuple[int, str]]] = {}
    unparsed: List[str] = []
    total_matches = 0
    current_heading_file: Optional[str] = None

    for ln in lines:
        s_ln = ln.strip()
        if not s_ln:
            current_heading_file = None
            continue
        if s_ln == "--":
            continue
        m = _GREP_LINE_RE.match(ln)
        if m and _looks_like_grep_file_token(m.group("file")):
            fpath = m.group("file")
            lno = int(m.group("line"))
            txt = m.group("text").strip()
            grouped.setdefault(fpath, []).append((lno, txt))
            total_matches += 1
            current_heading_file = None
            continue
        m_hd = _RG_HEADING_LINE_RE.match(s_ln)
        if m_hd:
            lno = int(m_hd.group("line"))
            txt = m_hd.group("text").strip()
            target_f = current_heading_file if current_heading_file is not None else "<single-file>"
            grouped.setdefault(target_f, []).append((lno, txt))
            total_matches += 1
            continue
        if not ln[:1].isspace() and _looks_like_grep_file_token(s_ln) and not m_hd:
            current_heading_file = s_ln
            grouped.setdefault(current_heading_file, [])
            continue
        if len(unparsed) < 5:
            unparsed.append(ln[:120])

    grouped = {k: v for k, v in grouped.items() if v}

    out_lines: List[str] = [
        f"[Grouped Search Digest: {total_matches:,} match(es) across {len(grouped):,} file(s)]:"
    ]
    # Guarantee 100% file path + line coordinate visibility first
    file_summaries: List[str] = []
    for fpath, hits in grouped.items():
        line_refs = ", ".join(f"L{lno}" for lno, _ in hits[:18])
        if len(hits) > 18:
            line_refs += f", ... (+{len(hits) - 18} more matches in {fpath})"
        file_summaries.append(f"  • {fpath} ({len(hits)} match{'es' if len(hits) != 1 else ''}): {line_refs}")

    base_text = "\n".join(out_lines + file_summaries)
    budget = max(2400, max_bytes)
    if len(base_text.encode("utf-8", errors="replace")) >= budget:
        return base_text

    # Enrich with up to 2 sample match snippets per file (with file:line anchors) while within byte budget
    enriched: List[str] = list(out_lines)
    used = len(out_lines[0]) + 1
    remaining_summary_cost = sum(len(s) + 1 for s in file_summaries)

    for idx, (fpath, hits) in enumerate(grouped.items()):
        summary_line = file_summaries[idx]
        enriched.append(summary_line)
        used += len(summary_line) + 1
        remaining_summary_cost -= len(summary_line) + 1

        preview_shown = 0
        for lno, txt in hits[:2]:
            if not txt:
                continue
            anchor = f"{fpath}:{lno}" if fpath != "<single-file>" else f"L{lno}"
            snippet = f"      {anchor}: {txt[:96] + '...' if len(txt) > 96 else txt}"
            if used + len(snippet) + 1 + remaining_summary_cost <= budget:
                enriched.append(snippet)
                used += len(snippet) + 1
                preview_shown += 1
        if preview_shown > 0 and len(hits) > preview_shown:
            more_line = f"      ... (+{len(hits) - preview_shown} more matches in {fpath})"
            if used + len(more_line) + 1 + remaining_summary_cost <= budget:
                enriched.append(more_line)
                used += len(more_line) + 1

    if unparsed and used + 120 <= budget:
        enriched.extend(f"  [note] {u}" for u in unparsed[:2])

    return "\n".join(enriched)


def _build_linter_diagnostics_digest(lines: List[str], max_bytes: int = 8000) -> str:
    """
    Deterministic `linter_diagnostics_stdout` digest (`ruff check`, `mypy`, `flake8`, `eslint`, `tsc`):
    collapses multi-line source/caret frames while retaining 100% of affected files,
    100% of critical error/syntax lines (`E9*`, `F821`, etc.), grouped/capped warnings per rule/file,
    and the final `Found N errors.` summary line.
    """
    by_file: Dict[str, List[Tuple[int, int, str, str]]] = {}
    critical_errors: List[Tuple[str, int, int, str, str]] = []
    code_counts: Dict[str, int] = {}
    summary_tail: List[str] = []
    total_diags = 0

    pending_head: Optional[Tuple[str, str]] = None

    def _is_critical_diag(code: str, msg: str) -> bool:
        return bool(_RUFF_CRITICAL_CODE_RE.match(code)) or "syntaxerror" in msg.lower()

    for ln in lines:
        s_ln = ln.strip()
        if not s_ln:
            pending_head = None
            continue
        m = _LINTER_DIAG_RE.match(ln)
        if m and _looks_like_grep_file_token(m.group("file")):
            fpath = m.group("file")
            lno = int(m.group("line"))
            col = int(m.group("col"))
            code = m.group("code")
            msg = m.group("msg").strip()
            by_file.setdefault(fpath, []).append((lno, col, code, msg))
            if _is_critical_diag(code, msg):
                critical_errors.append((fpath, lno, col, code, msg))
            code_counts[code] = code_counts.get(code, 0) + 1
            total_diags += 1
            pending_head = None
            continue
        m_arr = _LINTER_ARROW_RE.match(ln)
        if m_arr and pending_head is not None and _looks_like_grep_file_token(m_arr.group("file")):
            fpath = m_arr.group("file")
            lno = int(m_arr.group("line"))
            col = int(m_arr.group("col"))
            code, msg = pending_head
            by_file.setdefault(fpath, []).append((lno, col, code, msg))
            if _is_critical_diag(code, msg):
                critical_errors.append((fpath, lno, col, code, msg))
            code_counts[code] = code_counts.get(code, 0) + 1
            total_diags += 1
            pending_head = None
            continue
        m_head = _RUFF_FULL_HEAD_RE.match(ln)
        if m_head:
            pending_head = (m_head.group("code"), m_head.group("msg").strip())
            continue
        pending_head = None
        if s_ln.startswith(("Found ", "Checked ", "All checks passed", "Command exited with code ")) or re.match(
            r"^\[\*\]\s+\d+\s+fixable", s_ln
        ):
            summary_tail.append(s_ln[:140])

    top_codes = ", ".join(
        f"{code} x{cnt}" for code, cnt in sorted(code_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:8]
    )
    header = (
        f"[Linter Diagnostics Digest: {total_diags:,} issue(s) across {len(by_file):,} file(s)"
        + (f" | {top_codes}" if top_codes else "")
        + "]:"
    )
    critical_lines: List[str] = []
    if critical_errors:
        critical_lines.append(f"[Critical Errors ({len(critical_errors)}) - preserved verbatim]:")
        for fpath, lno, col, code, msg in critical_errors:
            critical_lines.append(f"  ! {fpath}:{lno}:{col}: {code} {msg}".rstrip())

    file_summaries: List[str] = []
    for fpath, entries in by_file.items():
        file_codes: Dict[str, int] = {}
        for _, _, code, _ in entries:
            file_codes[code] = file_codes.get(code, 0) + 1
        fc_str = ", ".join(
            f"{c}x{n}" if n > 1 else c for c, n in sorted(file_codes.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
        )
        loc_refs = ", ".join(f"L{lno}" for lno, _, _, _ in entries[:12])
        if len(entries) > 12:
            loc_refs += f", +{len(entries) - 12}"
        file_summaries.append(f"  • {fpath} ({len(entries)}: {fc_str}): {loc_refs}")

    summary_str = " | ".join(summary_tail[-2:]) if summary_tail else ""
    budget = max(2400, max_bytes)
    base_parts = [header, *critical_lines, *file_summaries]
    if summary_str:
        base_parts.append(f"[Summary]: {summary_str}")
    base_text = "\n".join(base_parts)
    if len(base_text.encode("utf-8", errors="replace")) >= budget:
        return base_text

    enriched: List[str] = [header, *critical_lines]
    used = sum(len(x) + 1 for x in enriched)
    rem_cost = sum(len(s) + 1 for s in file_summaries) + (len(summary_str) + 16 if summary_str else 0)
    for idx, (_fpath, entries) in enumerate(by_file.items()):
        s_line = file_summaries[idx]
        enriched.append(s_line)
        used += len(s_line) + 1
        rem_cost -= len(s_line) + 1
        # Group/cap repetitive warnings per rule within each file (max 2 samples per code, max 4 total per file)
        rule_seen: Dict[str, int] = {}
        emitted_for_file = 0
        for lno, col, code, msg in entries:
            if _is_critical_diag(code, msg):
                continue  # Already preserved verbatim in [Critical Errors]
            if rule_seen.get(code, 0) >= 2 or emitted_for_file >= 4:
                continue
            msg_short = msg[:96] + "..." if len(msg) > 96 else msg
            d_line = f"      L{lno}:{col} {code} {msg_short}".rstrip()
            if used + len(d_line) + 1 + rem_cost <= budget:
                enriched.append(d_line)
                used += len(d_line) + 1
                rule_seen[code] = rule_seen.get(code, 0) + 1
                emitted_for_file += 1
    if summary_str:
        enriched.append(f"[Summary]: {summary_str}")
    return "\n".join(enriched)


def _build_python_inline_digest(lines: List[str], raw_text: str, max_bytes: int = 8000) -> str:
    """
    Deterministic `python_inline_stdout` digest for `python3 -c` / `uv run python -c`:
    preserves all `Traceback` / error blocks verbatim; otherwise compacts middle lines
    keeping head + tail + line-count marker.
    """
    total_lines = len(lines)
    total_chars = len(raw_text)
    if total_lines <= 1 and total_chars > 6000:
        head_chars = min(1200, max(400, max_bytes // 4))
        tail_chars = min(800, max(300, max_bytes // 6))
        omitted_chars = max(0, total_chars - head_chars - tail_chars)
        return (
            f"{raw_text[:head_chars]}\n"
            f"... [{omitted_chars:,} middle chars omitted; 1 line, {total_chars:,} chars total] ...\n"
            f"{raw_text[-tail_chars:]}"
        )

    # Locate Traceback blocks and preserve them verbatim
    tb_ranges: List[Tuple[int, int]] = []
    idx = 0
    while idx < total_lines:
        if lines[idx].strip().startswith("Traceback (most recent call last):"):
            start = idx
            end = idx + 1
            while end < total_lines:
                s = lines[end].strip()
                if not s:
                    end += 1
                    continue
                if lines[end].startswith((" ", "\t")):
                    end += 1
                    continue
                if s.startswith(
                    (
                        "During handling of the above exception",
                        "The above exception was the direct cause",
                        "Traceback (most recent call last):",
                    )
                ):
                    end += 1
                    continue
                # Exception line ends this traceback frame
                end += 1
                if end < total_lines and lines[end].strip().startswith(
                    (
                        "During handling of the above exception",
                        "The above exception was the direct cause",
                    )
                ):
                    continue
                break
            tb_ranges.append((start, end))
            idx = end
        else:
            idx += 1

    if tb_ranges:
        first_tb_start = tb_ranges[0][0]
        head_n = min(10, first_tb_start)
        parts: List[str] = [ln[:240] for ln in lines[:head_n]]
        if first_tb_start > head_n:
            parts.append(f"... [{first_tb_start - head_n:,} preceding lines omitted] ...")
        prev_end = first_tb_start
        for t_start, t_end in tb_ranges:
            if t_start > prev_end:
                parts.append(f"... [{t_start - prev_end:,} intermediate lines omitted] ...")
            parts.extend(lines[t_start:t_end])
            prev_end = t_end
        if prev_end < total_lines:
            rem = total_lines - prev_end
            if rem <= 8:
                parts.extend(ln[:240] for ln in lines[prev_end:])
            else:
                parts.append(f"... [{rem - 5:,} trailing lines omitted] ...")
                parts.extend(ln[:240] for ln in lines[-5:])
        return "\n".join(parts)

    # No traceback: keep head + any standalone error lines in middle + tail + line-count marker
    head_n = min(20, max(8, total_lines // 5))
    tail_n = min(15, max(6, total_lines // 6))
    if head_n + tail_n >= total_lines:
        head_n = max(1, total_lines // 2)
        tail_n = max(0, total_lines - head_n)

    mid_start = head_n
    mid_end = max(mid_start, total_lines - tail_n)
    mid_errors = [
        f"  [L{i + 1}] {lines[i][:240]}"
        for i in range(mid_start, mid_end)
        if _PY_ERROR_LINE_RE.match(lines[i].strip())
    ]
    omitted_lines = max(0, mid_end - mid_start - len(mid_errors))
    out_parts: List[str] = [ln[:240] for ln in lines[:head_n]]
    if omitted_lines > 0:
        out_parts.append(
            f"... [{omitted_lines:,} middle lines omitted; {total_lines:,} lines, {total_chars:,} chars total] ..."
        )
    if mid_errors:
        out_parts.extend(mid_errors[:12])
        if len(mid_errors) > 12:
            out_parts.append(f"... (+{len(mid_errors) - 12} more error lines omitted)")
    if tail_n > 0:
        out_parts.extend(ln[:240] for ln in lines[-tail_n:])
    return "\n".join(out_parts)


def _build_swift_build_digest(lines: List[str], max_bytes: int = 8000) -> str:
    """
    Deterministic `swift_build_stdout` digest for `swift build` / `swift test` / compiler logs:
    preserves all `error:` / `warning:` lines and final `Build complete!` / failure summary
    while eliding intermediate `[12/45] Compiling ...` progress lines.
    """
    errors: List[str] = []
    warnings: List[str] = []
    summaries: List[str] = []
    other_head: List[str] = []
    elided_progress = 0

    clean_lines = _strip_harness_shell_wrapper_lines(lines)
    for idx, ln in enumerate(clean_lines):
        s = ln.strip()
        if not s:
            continue
        if _SWIFT_SUMMARY_RE.search(s):
            summaries.append(ln[:240])
            continue
        if _SWIFT_DIAG_RE.search(ln):
            is_err = "error:" in s.lower()
            target_list = errors if is_err else warnings
            target_list.append(ln[:240])
            # Attach up to 2 immediate source/caret lines if present
            for off in (1, 2):
                if idx + off < len(clean_lines):
                    nxt = clean_lines[idx + off]
                    nxt_s = nxt.strip()
                    if nxt_s and (nxt.startswith((" ", "\t")) or "^" in nxt_s or nxt_s.startswith("|")):
                        if not _SWIFT_PROGRESS_RE.match(nxt) and not _SWIFT_DIAG_RE.search(nxt):
                            target_list.append(nxt[:240])
                            continue
                break
            continue
        if _SWIFT_PROGRESS_RE.match(ln):
            elided_progress += 1
            continue
        if len(other_head) < 4:
            other_head.append(ln[:200])

    err_count = sum(1 for ln in errors if _SWIFT_DIAG_RE.search(ln))
    warn_count = sum(1 for ln in warnings if _SWIFT_DIAG_RE.search(ln))
    parts: List[str] = [
        f"[Swift Build Digest: {elided_progress:,} compile/progress lines elided | "
        f"{err_count} error(s), {warn_count} warning(s)]:"
    ]
    if errors:
        parts.append("[Errors - preserved verbatim]:")
        parts.extend(f"  {ln}" for ln in errors)
    if warnings:
        parts.append("[Warnings]:")
        max_warn_lines = 40
        parts.extend(f"  {ln}" for ln in warnings[:max_warn_lines])
        if len(warnings) > max_warn_lines:
            parts.append(f"  ... (+{len(warnings) - max_warn_lines} more warning lines omitted)")
    if not errors and not warnings and other_head:
        parts.extend(f"  {ln}" for ln in other_head[:3])
    if summaries:
        parts.append("[Build Summary]:")
        parts.extend(f"  {ln}" for ln in summaries[-5:])
    digest = "\n".join(parts)
    if len(digest.encode("utf-8", errors="replace")) > max(2400, max_bytes) and not errors:
        return digest[: max(2400, max_bytes)]
    return digest


def _extract_defaultdict_body(stripped: str) -> Optional[str]:
    """Extract the dict literal argument from a `defaultdict(<factory>, {...})` repr."""
    inner = stripped[len("defaultdict(") : -1]
    depth = 0
    angle_depth = 0
    in_quote: Optional[str] = None
    escaped = False
    for idx, ch in enumerate(inner):
        if escaped:
            escaped = False
            continue
        if in_quote is not None:
            if ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
            continue
        if ch in ("'", '"'):
            in_quote = ch
        elif ch in ("(", "[", "{"):
            depth += 1
        elif ch in (")", "]", "}"):
            depth = max(0, depth - 1)
        elif ch == "<":
            angle_depth += 1
        elif ch == ">":
            angle_depth = max(0, angle_depth - 1)
        elif ch == "," and depth == 0 and angle_depth == 0:
            return inner[idx + 1 :].strip()
    return None


def _build_python_repr_outline(raw_text: str, max_items: int = 24) -> str:
    """Summarize large Python `repr()` dumps (dict, list, Counter, defaultdict) from `python3 -c`."""
    stripped = raw_text.strip()
    items: List[str] = []
    eval_src = stripped
    wrapper_name = ""
    m_wrap = re.match(r"^(Counter|OrderedDict)\((.*)\)$", stripped, re.DOTALL)
    if m_wrap:
        wrapper_name = m_wrap.group(1)
        eval_src = m_wrap.group(2).strip()
    elif stripped.startswith("defaultdict(") and stripped.endswith(")"):
        body = _extract_defaultdict_body(stripped)
        if body is not None:
            wrapper_name = "defaultdict"
            eval_src = body

    if len(eval_src) <= 524_288:
        try:
            obj = ast.literal_eval(eval_src)
            kind = wrapper_name or type(obj).__name__
            if isinstance(obj, dict):
                items.append(f"  - Python {kind}: {len(obj):,} key(s)")
                for k in list(obj.keys())[:max_items]:
                    v = obj[k]
                    v_desc = f"{type(v).__name__}({len(v)})" if isinstance(v, (dict, list, tuple, set)) else repr(v)[:48]
                    items.append(f"  - key {repr(k)[:48]} -> {v_desc}")
            elif isinstance(obj, (list, tuple, set)):
                items.append(f"  - Python {kind}: {len(obj):,} element(s)")
                for idx, elem in enumerate(list(obj)[: min(8, max_items)]):
                    items.append(f"  - [{idx}]: {repr(elem)[:90]}")
        except Exception:
            pass

    if not items:
        seen_keys: set[str] = set()
        for m_k in re.finditer(r"['\"]([A-Za-z0-9_.\-:]{1,64})['\"]\s*:", raw_text[:65536]):
            k_str = m_k.group(1)
            if k_str not in seen_keys:
                seen_keys.add(k_str)
                items.append(f"  - key '{k_str}'")
                if len(items) >= max_items:
                    break
    return "\n".join(items) if items else "  (Python literal/repr collection output)"


def _detect_buffer_schema_format(
    raw_text: str,
    target_path: Optional[str | Path] = None,
    tool_name: str = "tool_output",
) -> Tuple[str, Path]:
    """
    Deterministically detect the structural schema format of an arbitrary tool output buffer
    (Semantic CLI stdout digests, AST Python, Tree-sitter/CST/regex source, JSON, CSV, SQL, Markdown, or YAML).
    """
    is_shell_tool = str(tool_name or "").strip().lower() in _SHELL_OUTPUT_TOOL_NAMES
    has_real_file_target = False
    if target_path:
        p = Path(str(target_path))
        if not is_shell_tool or p.is_file():
            has_real_file_target = True

    if not has_real_file_target or is_shell_tool:
        cli_schema = _detect_cli_stdout_schema(raw_text)
        if cli_schema is not None:
            return cli_schema

    if target_path:
        p = Path(str(target_path))
        ext = p.suffix.lower()
        if ext == ".py":
            return "python_ast", p
        if ext in (*POLYGLOT_EXTENSIONS, ".c", ".cpp", ".h", ".hpp"):
            return "treesitter_cst_regex", p
        if ext in (".json", ".jsonl"):
            return "json_schema", p
        if ext == ".csv":
            return "csv_schema", p
        if ext == ".sql":
            return "sql_schema", p
        if ext in MARKDOWN_EXTENSIONS:
            return "markdown_outline", p
        if ext in (".yaml", ".yml"):
            return "yaml_schema", p

    cli_fallback = _detect_cli_stdout_schema(raw_text)
    if cli_fallback is not None:
        return cli_fallback

    stripped = raw_text.lstrip()
    if stripped.startswith(("{", "[", "(")):
        if stripped.startswith(("{", "[")):
            try:
                json.loads(stripped)
                return "json_schema", Path("buffer.json")
            except Exception:
                non_empty = [ln.strip() for ln in stripped.splitlines()[:8] if ln.strip()]
                if len(non_empty) >= 3 and all(ln.startswith(("{", "[")) for ln in non_empty[:3]):
                    jsonl_ok = 0
                    for ln in non_empty[:3]:
                        try:
                            json.loads(ln)
                            jsonl_ok += 1
                        except Exception:
                            break
                    if jsonl_ok == 3:
                        return "json_schema", Path("buffer.jsonl")
        head_probe = raw_text[:2048]
        has_py_dict_key = bool(re.search(r"'[A-Za-z0-9_.\-:]+'\s*:", head_probe))
        has_py_literal = bool(re.search(r"\b(?:True|False|None)\b", head_probe))
        if (
            has_py_dict_key
            or stripped.startswith(("[{", "[("))
            or (stripped.startswith(("[", "(")) and ("'" in head_probe or has_py_literal))
            or (stripped.startswith("{") and has_py_literal)
        ):
            return "python_repr", Path("buffer_repr.py")
        if re.search(r'"[A-Za-z0-9_.\-:]+"\s*:', raw_text):
            return "json_schema", Path("buffer.json")
    elif stripped.startswith(("Counter({", "OrderedDict(", "defaultdict(")):
        return "python_repr", Path("buffer_repr.py")

    if re.search(
        r"^\s*(?:CREATE\s+(?:OR\s+REPLACE\s+)?(?:TEMP(?:ORARY)?\s+|UNIQUE\s+)?(?:TABLE|INDEX|VIEW)|ALTER\s+TABLE|DROP\s+TABLE|INSERT\s+INTO|SELECT\s+.+\s+FROM)\b",
        raw_text,
        re.IGNORECASE | re.MULTILINE,
    ):
        return "sql_schema", Path("buffer.sql")

    lines = [ln for ln in raw_text.splitlines()[:10] if ln.strip()]
    if len(lines) >= 2 and "," in lines[0]:
        c0 = lines[0].count(",")
        if c0 >= 2 and all(abs(ln.count(",") - c0) <= 1 for ln in lines[1:5]):
            return "csv_schema", Path("buffer.csv")

    if re.search(r"^\s*(?:def|class|async\s+def)\s+[A-Za-z0-9_]+\s*[\(:]", raw_text, re.MULTILINE):
        return "python_ast", Path("buffer.py")

    if re.search(
        r"^\s*(?:export\s+)?(?:interface|type|struct|enum|fn|func|function|class)\s+[A-Za-z0-9_]+",
        raw_text,
        re.MULTILINE,
    ):
        return "treesitter_cst_regex", Path("buffer.ts")

    return "text_outline", Path(str(target_path) if target_path else "buffer.txt")


def slice_post_tool_output_buffer(
    raw_output: Any,
    tool_name: str = "tool_output",
    target_path: Optional[str | Path] = None,
    max_lines: int = 250,
    max_bytes: int = 8000,
    step_idx: int = 0,
    head_lines: int = 30,
    tail_lines: int = 15,
    preserve_fuller_tail: bool = False,
    command: Optional[str] = None,
) -> Dict[str, Any]:
    """
    PostToolOutput / Pre-Context-Ingestion Buffer Slicer (Blood-Brain Barrier).
    """
    if raw_output is None:
        return {
            "sliced": False,
            "tool_name": tool_name,
            "target_path": str(target_path or ""),
            "format_detected": "empty",
            "original_lines": 0,
            "original_bytes": 0,
            "structural_map": "",
            "content": "",
            "direct_tokens_saved": 0,
            "quadratic_tokens_saved": 0,
            "airlock_blob_id": "",
            "airlock_receipt": "",
        }

    if isinstance(raw_output, dict) and str(tool_name or "").strip().lower() in _SHELL_OUTPUT_TOOL_NAMES:
        # Unwrap shell response envelopes (`{"output": "..."}` / `{"stdout": "..."}`) so
        # multi-line CLI stdout schemas (`pytest`, `git diff`, `rg`) are not escaped into a 3-line JSON string.
        unwrapped_shell_str: Optional[str] = None
        for k in ("output", "stdout", "result", "content", "stderr"):
            v = raw_output.get(k)
            if isinstance(v, str) and v.strip():
                unwrapped_shell_str = (
                    f"{unwrapped_shell_str}\n{v}" if unwrapped_shell_str else v
                )
        if unwrapped_shell_str is not None:
            raw_text = unwrapped_shell_str
            default_path = target_path
        else:
            raw_text = json.dumps(raw_output, indent=2)
            default_path = target_path or "payload.json"
    elif isinstance(raw_output, (dict, list)):
        raw_text = json.dumps(raw_output, indent=2)
        default_path = target_path or "payload.json"
    elif isinstance(raw_output, (bytes, bytearray)):
        raw_text = bytes(raw_output).decode("utf-8", errors="replace")
        default_path = target_path
    else:
        raw_text = str(raw_output)
        default_path = target_path

    byte_len = len(raw_text.encode("utf-8", errors="replace"))
    lines = raw_text.splitlines()
    total_lines = len(lines)
    fmt_name, virtual_path = _detect_buffer_schema_format(raw_text, default_path, tool_name=tool_name)

    is_shell_tool = str(tool_name or "").strip().lower() in _SHELL_OUTPUT_TOOL_NAMES
    effective_cmd = (command or (str(target_path) if is_shell_tool and target_path else "")).strip()
    cmd_compactor = _classify_shell_command_compactor(effective_cmd) if effective_cmd else None
    force_cmd_compact = bool(
        (cmd_compactor == "ruff" and total_lines > 25)
        or (cmd_compactor == "python_inline" and (total_lines > 80 or len(raw_text) > 6000))
        or (cmd_compactor == "swift_build" and total_lines > 40)
    )

    if not force_cmd_compact and total_lines <= max_lines and byte_len <= max_bytes:
        return {
            "sliced": False,
            "tool_name": tool_name,
            "target_path": str(target_path or virtual_path),
            "format_detected": fmt_name,
            "original_lines": total_lines,
            "original_bytes": byte_len,
            "structural_map": "",
            "content": raw_text if isinstance(raw_output, (bytes, bytearray)) else raw_output,
            "direct_tokens_saved": 0,
            "quadratic_tokens_saved": 0,
            "airlock_blob_id": "",
            "airlock_receipt": "",
        }

    if cmd_compactor == "swift_build" and fmt_name not in (
        "swift_build_stdout",
        "test_suite_stdout",
        "git_diff_status",
    ):
        fmt_name = "swift_build_stdout"
    elif cmd_compactor == "python_inline" and fmt_name == "text_outline":
        fmt_name = "python_inline_stdout"
    elif cmd_compactor == "ruff" and fmt_name not in (
        "linter_diagnostics_stdout",
        "test_suite_stdout",
        "git_diff_status",
    ):
        if any(_LINTER_DIAG_RE.match(ln) or _RUFF_FULL_HEAD_RE.match(ln) for ln in lines[:40]):
            fmt_name = "linter_diagnostics_stdout"

    digest_byte_budget = min(max_bytes, max(1024, int(byte_len * 0.78)))
    exit_code_line = ""
    for _hdr_ln in lines[:8]:
        _s_hdr = _hdr_ln.strip()
        if _s_hdr.startswith("Command exited with code "):
            exit_code_line = f"{_s_hdr}\n"
            break
    if fmt_name == "git_diff_status":
        outline = _build_git_diff_status_digest(lines, max_bytes=digest_byte_budget)
        compressed_str = (
            f"🛡️ Blood-Brain Barrier PostToolOutput Semantic CLI Digest ({fmt_name}):\n"
            f"{exit_code_line}"
            f"Tool `{tool_name}` stdout ({total_lines:,} lines, {byte_len / 1024:.1f} KB) "
            f"compacted with 100% modified-file recall:\n"
            f"{outline}\n"
        )
    elif fmt_name == "test_suite_stdout":
        outline = _build_test_suite_stdout_digest(
            lines,
            max_bytes=digest_byte_budget,
            preserve_fuller_tail=preserve_fuller_tail,
        )
        compressed_str = (
            f"🛡️ Blood-Brain Barrier PostToolOutput Semantic CLI Digest ({fmt_name}):\n"
            f"{exit_code_line}"
            f"Tool `{tool_name}` test log ({total_lines:,} lines, {byte_len / 1024:.1f} KB) "
            f"compacted with 100% failure & assertion recall:\n"
            f"{outline}\n"
        )
    elif fmt_name == "linter_diagnostics_stdout":
        outline = _build_linter_diagnostics_digest(lines, max_bytes=digest_byte_budget)
        compressed_str = (
            f"🛡️ Blood-Brain Barrier PostToolOutput Semantic CLI Digest ({fmt_name}):\n"
            f"{exit_code_line}"
            f"Tool `{tool_name}` linter stdout ({total_lines:,} lines, {byte_len / 1024:.1f} KB) "
            f"compacted by file & rule:\n"
            f"{outline}\n"
        )
    elif fmt_name == "swift_build_stdout":
        outline = _build_swift_build_digest(lines, max_bytes=digest_byte_budget)
        compressed_str = (
            f"🛡️ Blood-Brain Barrier PostToolOutput Semantic CLI Digest ({fmt_name}):\n"
            f"{exit_code_line}"
            f"Tool `{tool_name}` build log ({total_lines:,} lines, {byte_len / 1024:.1f} KB) "
            f"compacted with 100% error/warning recall:\n"
            f"{outline}\n"
        )
    elif fmt_name == "python_inline_stdout":
        outline = _build_python_inline_digest(lines, raw_text, max_bytes=digest_byte_budget)
        compressed_str = (
            f"🛡️ Blood-Brain Barrier PostToolOutput Semantic CLI Digest ({fmt_name}):\n"
            f"{exit_code_line}"
            f"Tool `{tool_name}` python -c stdout ({total_lines:,} lines, {byte_len / 1024:.1f} KB) "
            f"compacted with traceback/error recall:\n"
            f"{outline}\n"
        )
    elif fmt_name == "grep_grouped_stdout":
        outline = _build_grep_grouped_stdout_digest(lines, max_bytes=digest_byte_budget)
        compressed_str = (
            f"🛡️ Blood-Brain Barrier PostToolOutput Semantic CLI Digest ({fmt_name}):\n"
            f"{exit_code_line}"
            f"Tool `{tool_name}` search stdout ({total_lines:,} lines, {byte_len / 1024:.1f} KB) "
            f"grouped by file:\n"
            f"{outline}\n"
        )
    elif fmt_name == "dir_listing_stdout":
        clean_ls = [ln for ln in _strip_harness_shell_wrapper_lines(lines) if ln.strip()]
        total_hdr = next((ln for ln in clean_ls if ln.startswith("total ")), "")
        dirs_cnt = sum(1 for ln in clean_ls if ln.startswith("d"))
        files_cnt = sum(1 for ln in clean_ls if ln.startswith("-"))
        links_cnt = sum(1 for ln in clean_ls if ln.startswith("l"))
        entry_lines = [ln for ln in clean_ls if not ln.startswith("total ")]
        head_n = min(20, len(entry_lines))
        tail_n = min(15, max(0, len(entry_lines) - head_n))
        ls_parts = [
            f"[Directory Listing Digest: {len(entry_lines):,} entries ({dirs_cnt} dirs, {files_cnt} files, {links_cnt} symlinks)]:"
        ]
        if total_hdr:
            ls_parts.append(f"  {total_hdr}")
        ls_parts.extend(f"  {ln[:160]}" for ln in entry_lines[:head_n])
        if len(entry_lines) > head_n + tail_n:
            ls_parts.append(f"  ... [{len(entry_lines) - head_n - tail_n:,} middle entries omitted] ...")
        if tail_n > 0:
            ls_parts.extend(f"  {ln[:160]}" for ln in entry_lines[-tail_n:])
        outline = "\n".join(ls_parts)[: max(800, digest_byte_budget)]
        compressed_str = (
            f"🛡️ Blood-Brain Barrier PostToolOutput Semantic CLI Digest ({fmt_name}):\n"
            f"{exit_code_line}"
            f"Tool `{tool_name}` directory listing ({total_lines:,} lines, {byte_len / 1024:.1f} KB) "
            f"compacted with head/tail + entry summary:\n"
            f"{outline}\n"
        )
    else:
        _cmd_trimmed_body = ""
        _cmd_family = ""
        if command and fmt_name == "text_outline" and not preserve_fuller_tail:
            try:
                from whole_body_compute.organs.command_reflex import trim_command_output

                _trim_res = trim_command_output(
                    command,
                    raw_text,
                    max_lines=max(20, min(max_lines, 55)),
                    max_chars=max(1200, digest_byte_budget),
                )
                if _trim_res.get("trimmed") and _trim_res.get("output"):
                    _cmd_trimmed_body = str(_trim_res["output"])
                    _cmd_family = str(_trim_res.get("family") or "shell")
            except Exception:
                _cmd_trimmed_body = ""
        if _cmd_trimmed_body:
            fmt_name = f"command_reflex_{_cmd_family}"
            outline = _cmd_trimmed_body[: max(800, digest_byte_budget)]
            compressed_str = (
                f"🛡️ Blood-Brain Barrier PostToolOutput Semantic CLI Digest ({fmt_name}):\n"
                f"{exit_code_line}"
                f"Tool `{tool_name}` stdout ({total_lines:,} lines, {byte_len / 1024:.1f} KB) "
                f"compacted via command_reflex ({_cmd_family}):\n"
                f"{outline}\n"
            )
        else:
            outline = (
                _build_python_repr_outline(raw_text, max_items=30)
                if fmt_name == "python_repr"
                else _build_fast_file_symbol_outline(virtual_path, raw_text, max_items=30)
            )
            eff_tail_lines = max(tail_lines, 120) if preserve_fuller_tail else tail_lines
            max_head_chars = min(max(300, min(2000, max_bytes // 4)), max(300, int(byte_len * 0.20)))
            max_tail_chars = (
                min(max(6000, min(16000, max_bytes * 2)), max(1200, int(byte_len * 0.60)))
                if preserve_fuller_tail
                else max_head_chars
            )
            line_trunc_limit = 500 if preserve_fuller_tail else 200
            head_slice_lines = [
                (ln[:200] + "...[line truncated]") if len(ln) > 200 else ln
                for ln in lines[: max(1, head_lines)]
            ]
            head_preview = "\n".join(head_slice_lines)[:max_head_chars]
            tail_preview = ""
            if total_lines > head_lines:
                tail_slice_lines = [
                    (ln[:line_trunc_limit] + "...[line truncated]") if len(ln) > line_trunc_limit else ln
                    for ln in lines[-max(1, eff_tail_lines) :]
                ]
                tail_preview = "\n".join(tail_slice_lines)[:max_tail_chars]
            elif total_lines == 1 and len(raw_text) > 400:
                tail_preview = "..." + raw_text[-min(200, max_tail_chars // 2) :]

            compressed_str = (
                f"🛡️ Blood-Brain Barrier PostToolOutput Pre-Ingestion Context Shield ({fmt_name}):\n"
                f"{exit_code_line}"
                f"Tool `{tool_name}` output on `{virtual_path.name}` was {total_lines:,} lines "
                f"({byte_len / 1024:.1f} KB). Replaced prior to LLM context ingestion with "
                f"Structural Index + Head/Tail Slice:\n"
                f"--- [STRUCTURAL SYMBOL / SCHEMA MAP ({fmt_name})] ---\n"
                f"{outline}\n"
                f"--- [HEAD SLICE (L1-L{min(total_lines, head_lines)})] ---\n"
                f"{head_preview}\n"
            )
            if tail_preview:
                compressed_str += (
                    f"--- [TAIL SLICE (L{max(1, total_lines - eff_tail_lines + 1)}-L{total_lines})] ---\n"
                    f"{tail_preview}\n"
                )
            if fmt_name == "markdown_outline":
                compressed_str += (
                    "👉 Re-read only the needed `Lstart-Lend` line range or query Foveal Memory (`body memory recall`).\n"
                )

    # Strict Monotonicity Guard: never inflate or waste Airlock vault writes on buffers that
    # are already >=92% pure failure tracebacks / dense signal.
    airlock_enabled = os.environ.get("WBC_AIRLOCK_VAULT_DISABLED") != "1"
    est_receipt_bytes = 210 if airlock_enabled else 0
    candidate_bytes = len(compressed_str.encode("utf-8", errors="replace")) + est_receipt_bytes
    if candidate_bytes >= int(byte_len * 0.92):
        return {
            "sliced": False,
            "tool_name": tool_name,
            "target_path": str(target_path or virtual_path),
            "format_detected": fmt_name,
            "original_lines": total_lines,
            "original_bytes": byte_len,
            "structural_map": "",
            "content": raw_text if isinstance(raw_output, (bytes, bytearray)) else raw_output,
            "direct_tokens_saved": 0,
            "quadratic_tokens_saved": 0,
            "airlock_blob_id": "",
            "airlock_receipt": "",
        }

    airlock_blob_id = ""
    airlock_receipt = ""
    if airlock_enabled:
        try:
            from whole_body_compute.organs.immune_vault import store_airlock_blob

            vault_info = store_airlock_blob(raw_text)
            airlock_blob_id = str(vault_info.get("blob_id") or "")
            airlock_receipt = str(vault_info.get("receipt") or "")
        except Exception:
            airlock_blob_id = ""
            airlock_receipt = ""

    if airlock_receipt:
        compressed_str += f"{airlock_receipt}\n"

    sliced_byte_len = len(compressed_str.encode("utf-8", errors="replace"))
    full_tokens_est = max(1, byte_len // 4)
    sliced_tokens_est = max(1, sliced_byte_len // 4)
    direct_tokens_saved = max(0, full_tokens_est - sliced_tokens_est)
    remaining_turns = max(1, 25 - int(step_idx or 0))
    quadratic_tokens_saved = direct_tokens_saved * remaining_turns

    return {
        "sliced": True,
        "tool_name": tool_name,
        "target_path": str(target_path or virtual_path),
        "format_detected": fmt_name,
        "original_lines": total_lines,
        "original_bytes": byte_len,
        "structural_map": outline,
        "content": compressed_str,
        "direct_tokens_saved": direct_tokens_saved,
        "quadratic_tokens_saved": quadratic_tokens_saved,
        "airlock_blob_id": airlock_blob_id,
        "airlock_receipt": airlock_receipt,
    }
