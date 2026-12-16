# ruff: noqa: BLE001, SIM102, SIM103, UP006, UP035, UP045
"""
Blood-Brain Barrier (Organ 05): 3-Stage Python AST SecGate and AST Summary Slicer.
"""

from __future__ import annotations

import ast
import hashlib
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from whole_body_compute.organs.immune_polyglot import (
    POLYGLOT_EXTENSIONS,
    run_polyglot_three_stage_secgate,
)
from whole_body_compute.organs.immune_vascular import AntibodyRegistry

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


def _facade_ast() -> Any:
    facade = sys.modules.get("whole_body_compute.organs.immune_slicers")
    if facade is not None:
        mod_ast = facade.__dict__.get("ast")
        if mod_ast is not None:
            return mod_ast
    return ast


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
    ast_mod = _facade_ast()
    if candidate_tree is not None:
        cand_tree = candidate_tree
    else:
        try:
            cand_tree = ast_mod.parse(candidate_code)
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
                    parent_summary = _fast_extract_ast_summary(ast_mod.parse(parent_code), parent_code)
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
