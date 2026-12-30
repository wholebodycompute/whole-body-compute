"""Zero-dependency Spectrum-Based Fault Localization (SBFL) engine.

Runs a failing test/reproducer alongside passing runs (``$0.00``), collects
per-run execution line spectra via Python 3.12+ ``sys.monitoring`` (or
``sys.settrace`` fallback) and Bash ``BASH_ENV`` + ``BASH_XTRACEFD`` / ``DEBUG``
trap, and ranks user-project symbols using Ochiai + branch-divergence /
state-mutation / git-modified tie-breakers.
"""

from __future__ import annotations

import ast
import json
import math
import os
import re
import runpy
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from whole_body_compute.local.sbfl_pytest_plugin import _LineTracer
from whole_body_compute.local.trace_parser import is_user_project_path
from whole_body_compute.organs.immune_polyglot import (
    POLYGLOT_EXTENSIONS,
    extract_polyglot_symbols,
)

_WBC_SRC_ROOT = Path(__file__).resolve().parents[2]

_BASH_MUTATE_EXPORT_RE = re.compile(r"^\s*(?:export|readonly)\s+([A-Za-z_][A-Za-z0-9_]*)=")
_BASH_DECLARE_GLOBAL_RE = re.compile(r"^\s*declare\s+-[A-Za-z]*g[A-Za-z]*\s+([A-Za-z_][A-Za-z0-9_]*)")
_BASH_LOCAL_RE = re.compile(r"^\s*local(?:\s+-[A-Za-z]+)*\s+(.*)")
_BASH_ASSIGN_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\+?=")
_BASH_FUNC_SAME_LINE_RE = re.compile(
    r"^\s*(?:function\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*(?:\(\s*\))?\s*\{"
)
_BASH_FUNC_NEXT_LINE_RE = re.compile(
    r"^\s*(?:function\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*\(\s*\)\s*(?:#.*)?$"
)
_BASH_TRACE_RECORD_RE = re.compile(r"\x1e([^\x1e\x1f\n]+):(\d+):([^\x1e\x1f\n]*)\x1f")
_GIT_DIFF_FILE_RE = re.compile(r"^\+\+\+\s+b/(.+)$")
_GIT_DIFF_HUNK_RE = re.compile(r"^@@\s+-\d+(?:,\d+)?\s+\+(\d+)(?:,(\d+))?\s+@@")
_ENV_ASSIGN_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$")

_MUTATING_METHODS = frozenset(
    {"append", "extend", "insert", "pop", "remove", "clear", "update", "setdefault", "add", "discard"}
)

_BLOCKED_SBFL_ENV_PREFIXES: tuple[str, ...] = (
    "DYLD_",
    "LD_",
    "BASH_FUNC_",
)

_BLOCKED_SBFL_ENV_KEYS: frozenset[str] = frozenset(
    {
        "PYTHONSTARTUP",
        "PYTHONINSPECT",
        "PYTHONHOME",
        "PYTHONPATH",
        "PYTHONPLATLIBDIR",
        "PYTHONEXECUTABLE",
        "BASH_ENV",
        "ENV",
        "PROMPT_COMMAND",
        "SHELLOPTS",
        "BASHOPTS",
        "PS4",
        "IFS",
        "CDPATH",
        "GLOBIGNORE",
        "PATH",
        "GIT_SSH_COMMAND",
        "GIT_EXEC_PATH",
        "CURL_CA_BUNDLE",
        "SSL_CERT_FILE",
        "REQUESTS_CA_BUNDLE",
        "NODE_OPTIONS",
        "PERL5OPT",
        "RUBYOPT",
    }
)


def _is_blocked_sbfl_env_key(key: str) -> bool:
    """Return True if ``key`` is an injection-prone environment variable name."""
    norm = (key or "").strip().upper()
    if not norm:
        return False
    return norm.startswith(_BLOCKED_SBFL_ENV_PREFIXES) or norm in _BLOCKED_SBFL_ENV_KEYS


@dataclass
class SBFLSuspect:
    """Ranked suspicious symbol produced by SBFL spectrum analysis."""

    rank: int
    symbol_id: str
    slice_spec: str
    file_path: str
    symbol_name: str
    start_line: int
    end_line: int
    ochiai: float
    score: float
    ef: int
    nf: int
    ep: int
    np: int
    exclusive_lines: list[int] = field(default_factory=list)
    mutates_state: bool = False
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize suspect to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass
class SBFLReport:
    """Full SBFL localization report across failing and passing execution spectra."""

    localize_cmd: str
    pass_cmd: str | None
    mode: str
    total_failing: int
    total_passing: int
    elapsed_ms: float
    suspects: list[SBFLSuspect]
    total_executed_symbols: int
    slice_specs: list[str]
    error_summary: str
    timed_out: bool = False
    confidence: str = "medium"

    def to_dict(self) -> dict[str, Any]:
        """Serialize report and suspects to a JSON-compatible dictionary."""
        return {
            "localize_cmd": self.localize_cmd,
            "pass_cmd": self.pass_cmd,
            "mode": self.mode,
            "total_failing": self.total_failing,
            "total_passing": self.total_passing,
            "elapsed_ms": self.elapsed_ms,
            "suspects": [s.to_dict() for s in self.suspects],
            "total_executed_symbols": self.total_executed_symbols,
            "slice_specs": list(self.slice_specs),
            "error_summary": self.error_summary,
            "timed_out": self.timed_out,
            "confidence": self.confidence,
        }

    def format_header(self) -> str:
        """Render concise compact header and ranked suspect lines."""
        conf_tag = (
            "confidence=high (sharp target)"
            if self.confidence == "high"
            else f"confidence={self.confidence}"
        )
        lines = [
            (
                f"WBC Spectrum Localization "
                f"({self.total_failing} failing, {self.total_passing} passing | "
                f"{self.elapsed_ms:.0f}ms | $0.00 | mode={self.mode} | {conf_tag})"
            )
        ]
        visible = self.suspects[:2] if self.confidence == "low" else self.suspects
        for s in visible:
            reasons_suffix = f" | {', '.join(s.reasons)}" if s.reasons else ""
            lines.append(
                f"#{s.rank} [score={s.score:.2f} ochiai={s.ochiai:.2f}] {s.symbol_id} "
                f"(f={s.ef}/{self.total_failing}, p={s.ep}/{self.total_passing}{reasons_suffix})"
            )
        if self.confidence == "low" and len(self.suspects) > 2:
            lines.append(
                f"[WARN] Low specificity (broad/tied trace; {len(self.suspects) - 2} lower-ranked plumbing suspect(s) omitted)."
            )
        return "\n".join(lines)


def compute_ochiai(ef: int, nf: int, ep: int) -> float:
    """Compute the Ochiai suspiciousness coefficient in ``[0.0, 1.0]``."""
    if ef <= 0 or (ef + nf) <= 0 or (ef + ep) <= 0:
        return 0.0
    return ef / math.sqrt((ef + nf) * (ef + ep))


def _split_cmd(cmd: str) -> list[str]:
    try:
        tokens = shlex.split(cmd)
    except ValueError:
        tokens = cmd.split()
    if len(tokens) <= 1:
        return tokens
    # Coalesce unquoted leading executable path containing spaces (e.g. macOS workspace `.venv/bin/python`)
    idx = 0
    while idx < len(tokens):
        m = _ENV_ASSIGN_RE.match(tokens[idx])
        if not m or "/" in m.group(1):
            break
        idx += 1
    if idx < len(tokens) and ("/" in tokens[idx] or "\\" in tokens[idx]) and not os.path.isfile(tokens[idx]):
        for end in range(idx + 2, len(tokens) + 1):
            cand = " ".join(tokens[idx:end])
            if os.path.isfile(cand):
                return [*tokens[:idx], cand, *tokens[end:]]
    return tokens


def _strip_env_and_uv(tokens: list[str]) -> tuple[dict[str, str], list[str]]:
    """Strip leading ``KEY=VAL`` env vars and optional ``uv run`` wrapper."""
    extra_env: dict[str, str] = {}
    idx = 0
    while idx < len(tokens):
        m = _ENV_ASSIGN_RE.match(tokens[idx])
        if not m or "/" in m.group(1):
            break
        key = m.group(1)
        if not _is_blocked_sbfl_env_key(key):
            extra_env[key] = m.group(2)
        idx += 1
    rest = tokens[idx:]
    if len(rest) >= 2 and Path(rest[0]).name == "uv" and rest[1] == "run":
        rest = rest[2:]
        while rest and rest[0].startswith("-"):
            flag = rest.pop(0)
            if flag in {"--directory", "--project", "--python", "--with"} and rest:
                rest.pop(0)
    return extra_env, rest


def _is_test_basename(name: str) -> bool:
    return (
        name.startswith("test_")
        or name.endswith(("_test.py", "_test.sh"))
        or name == "conftest.py"
    )


def _is_test_file(rel_path: str) -> bool:
    p = Path(rel_path)
    if _is_test_basename(p.name):
        return True
    return any(part in {"tests", "testing"} for part in p.parts[:-1])


def _is_pytest_invocation(tokens: list[str], repo_root: Path) -> bool:
    if not tokens:
        return False
    head = tokens[0]
    head_base = Path(head).name
    if head_base in {"pytest", "py.test"}:
        return True
    if head_base.startswith("python") and len(tokens) >= 3 and tokens[1] == "-m" and tokens[2] == "pytest":
        return True
    if "::" in head:
        file_part = head.split("::", 1)[0]
        if file_part.endswith(".py"):
            return True
    if head.endswith(".py"):
        name = Path(head).name
        if name.startswith("test_") or name.endswith("_test.py"):
            cand = (repo_root / head) if not Path(head).is_absolute() else Path(head)
            if cand.is_file() or "tests" in Path(head).parts:
                return True
    return False


def _is_python_invocation(tokens: list[str]) -> bool:
    if not tokens:
        return False
    head = tokens[0]
    head_base = Path(head).name
    if head_base == "python" or re.match(r"^python3(?:\.\d+)?$", head_base):
        return True
    return head.endswith(".py")


def _detect_mode_kind(tokens: list[str], repo_root: Path) -> str:
    if _is_pytest_invocation(tokens, repo_root):
        return "pytest"
    if _is_python_invocation(tokens):
        return "python"
    return "shell"


def _build_subprocess_env(
    repo_root: Path,
    extra_env: dict[str, str] | None = None,
) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "WBC_HEADLESS": "1",
            "WBC_TESTING": "1",
            "VOICEFI_HEADLESS": "1",
            "VOICEFI_MOCK_AUDIO": "1",
            "WBC_SBFL_ACTIVE": "1",
            "WBC_SBFL_INLINE": "0",
        }
    )
    if extra_env:
        env.update({k: v for k, v in extra_env.items() if not _is_blocked_sbfl_env_key(k)})

    desired_paths = [str(repo_root), str(repo_root / "src"), str(_WBC_SRC_ROOT)]
    existing = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    merged: list[str] = []
    seen: set[str] = set()
    for p in [*desired_paths, *existing]:
        if p not in seen:
            seen.add(p)
            merged.append(p)
    env["PYTHONPATH"] = os.pathsep.join(merged)
    return env


def _compact_output_error(stdout: str, stderr: str, limit: int = 240) -> str:
    combined = "\n".join(part.strip() for part in (stderr, stdout) if part and part.strip())
    if not combined:
        return ""
    lines = [ln.strip() for ln in combined.splitlines() if ln.strip()]
    summary = lines[-1] if lines else ""
    for ln in reversed(lines):
        if "Error" in ln or "Exception" in ln or ln.startswith("E   ") or "FAILED" in ln:
            summary = ln
            break
    if len(summary) <= limit:
        return summary
    return summary[: limit - 3] + "..."


def _normalize_rel_path(raw_file: str, repo_root: Path) -> str | None:
    if not raw_file or raw_file.startswith("<"):
        return None
    p = Path(raw_file)
    if not p.is_absolute():
        p = repo_root / p
    try:
        resolved = p.resolve()
    except OSError:
        return None
    if not is_user_project_path(str(resolved)):
        return None
    try:
        return resolved.relative_to(repo_root).as_posix()
    except ValueError:
        return None


_QUERY_STOP_WORDS = frozenset(
    {
        "test",
        "tests",
        "testing",
        "unit",
        "unittest",
        "case",
        "issue",
        "bug",
        "fix",
        "regression",
        "check",
        "verify",
        "with",
        "without",
        "from",
        "into",
        "does",
        "not",
        "and",
        "for",
        "the",
        "that",
        "this",
        "when",
        "should",
        "error",
        "fail",
        "fails",
        "failing",
        "pass",
        "passing",
        "data",
        "value",
        "values",
        "init",
        "new",
        "self",
        "none",
        "true",
        "false",
        "build",
    }
)


def _split_ident_tokens(text: str) -> set[str]:
    """Split snake_case and CamelCase identifiers into lowercase tokens (len >= 3)."""
    if not text:
        return set()
    # Insert space before CamelCase transitions
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    spaced = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", spaced)
    raw = re.findall(r"[A-Za-z][A-Za-z0-9]{2,}", spaced)
    out: set[str] = set()
    for tok in raw:
        low = tok.lower()
        if low in _QUERY_STOP_WORDS:
            continue
        out.add(low)
        # Light plural normalization (e.g. subfigures -> subfigure, chunks -> chunk)
        if len(low) >= 5 and low.endswith("s") and not low.endswith("ss"):
            out.add(low[:-1])
    return out


def _discover_sibling_nodeids(
    test_file: Path,
    rel_test_file: str,
    exclude_nodeids: set[str],
    max_passing: int,
) -> list[str]:
    if max_passing <= 0 or not test_file.is_file():
        return []
    try:
        source = test_file.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(source, filename=str(test_file))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return []

    # Extract failing test class(es) and identifier tokens for nearest-neighbor selection
    target_classes: set[str] = set()
    target_tokens: set[str] = set()
    for ex in exclude_nodeids:
        base_ex = ex.split("[", 1)[0]
        parts = base_ex.split("::")
        if len(parts) >= 3:
            target_classes.add(parts[1])
            target_tokens.update(_split_ident_tokens(parts[1]))
            target_tokens.update(_split_ident_tokens(parts[-1]))
        elif len(parts) == 2:
            target_tokens.update(_split_ident_tokens(parts[1]))

    candidates: list[tuple[int, int, str]] = []
    order = 0
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            nid = f"{rel_test_file}::{node.name}"
            if nid not in exclude_nodeids:
                overlap = len(_split_ident_tokens(node.name) & target_tokens)
                candidates.append((overlap * 2, order, nid))
                order += 1
        elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            same_cls = 3 if node.name in target_classes else 0
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name.startswith("test_"):
                    nid = f"{rel_test_file}::{node.name}::{item.name}"
                    if nid not in exclude_nodeids:
                        overlap = len(_split_ident_tokens(item.name) & target_tokens)
                        candidates.append((same_cls + overlap * 2, order, nid))
                        order += 1

    candidates.sort(key=lambda row: (-row[0], row[1]))
    return [nid for _, _, nid in candidates[:max_passing]]


def _discover_neighbor_file_nodeids(
    test_files: list[tuple[Path, str]],
    repo_root: Path,
    exclude_nodeids: set[str],
    max_candidates: int,
) -> list[str]:
    """Discover up to ``max_candidates`` test nodeids from neighboring test files."""
    if max_candidates <= 0 or not test_files:
        return []

    target_paths = {abs_f.resolve() for abs_f, _ in test_files}
    target_tokens: set[str] = set()
    search_dirs: list[Path] = []
    seen_dirs: set[Path] = set()
    for abs_f, _ in test_files:
        target_tokens.update(_split_ident_tokens(abs_f.stem))
        pdir = abs_f.parent.resolve()
        if pdir not in seen_dirs and pdir.is_dir():
            seen_dirs.add(pdir)
            search_dirs.append(pdir)
    tests_root = (repo_root / "tests").resolve()
    if tests_root.is_dir() and tests_root not in seen_dirs:
        seen_dirs.add(tests_root)
        search_dirs.append(tests_root)

    neighbor_files: list[tuple[int, int, Path, str]] = []
    seen_files: set[Path] = set(target_paths)
    for sdir in search_dirs:
        try:
            entries = sorted(sdir.iterdir())
        except OSError:
            continue
        for entry in entries:
            if not entry.is_file():
                continue
            name = entry.name
            if not ((name.startswith(("test_", "tests_")) or name.endswith("_test.py")) and name.endswith(".py")):
                continue
            stem_tokens = _split_ident_tokens(entry.stem)
            if stem_tokens & {"perf", "bench", "benchmark", "stress", "slow"}:
                continue
            resolved = entry.resolve()
            if resolved in seen_files:
                continue
            seen_files.add(resolved)
            rel = _normalize_rel_path(str(resolved), repo_root)
            if not rel:
                continue
            overlap = len(stem_tokens & target_tokens)
            neighbor_files.append((overlap, len(name), resolved, rel))
            if len(neighbor_files) >= 30:
                break
        if len(neighbor_files) >= 30:
            break

    neighbor_files.sort(key=lambda row: (-row[0], row[1], row[3]))
    collected: list[str] = []
    seen_nids = set(exclude_nodeids)
    for _, _, abs_f, rel_f in neighbor_files[:6]:
        per_file_cap = min(3, max_candidates - len(collected))
        if per_file_cap <= 0:
            break
        nids = _discover_sibling_nodeids(abs_f, rel_f, seen_nids, per_file_cap)
        collected.extend(nids)
        seen_nids.update(nids)
        if len(collected) >= max_candidates:
            break
    return collected[:max_candidates]


def _extract_pytest_args(tokens: list[str]) -> list[str]:
    if not tokens:
        return []
    head_base = Path(tokens[0]).name
    if head_base in {"pytest", "py.test"}:
        return list(tokens[1:])
    if head_base.startswith("python") and len(tokens) >= 3 and tokens[1] == "-m" and tokens[2] == "pytest":
        return list(tokens[3:])
    return list(tokens)


def _strip_fail_fast_flags(args: list[str]) -> list[str]:
    cleaned: list[str] = []
    i = 0
    while i < len(args):
        arg = args[i]
        if arg in {"-x", "--exitfirst"}:
            i += 1
            continue
        if arg == "--maxfail":
            i += 2
            continue
        if arg.startswith("--maxfail="):
            i += 1
            continue
        cleaned.append(arg)
        i += 1
    return cleaned


def _find_pytest_target_info(
    pytest_args: list[str], repo_root: Path
) -> tuple[list[str], list[tuple[Path, str]], bool]:
    """Return ``(nodeids, [(abs_file, rel_file)], has_k_expr)`` from pytest args."""
    nodeids: list[str] = []
    test_files: list[tuple[Path, str]] = []
    has_k = False
    flags_with_values = {
        "-k",
        "-m",
        "-c",
        "-o",
        "-p",
        "--maxfail",
        "--tb",
        "--rootdir",
        "--confcutdir",
        "--basetemp",
        "--junitxml",
        "-W",
    }
    i = 0
    while i < len(pytest_args):
        arg = pytest_args[i]
        if arg == "-k" or arg.startswith("-k="):
            has_k = True
        if arg in flags_with_values:
            i += 2
            continue
        if arg.startswith("-"):
            i += 1
            continue
        if "::" in arg:
            file_part, rest = arg.split("::", 1)
            rel = _normalize_rel_path(file_part, repo_root)
            if rel is not None:
                norm_nid = f"{rel}::{rest}"
                nodeids.append(norm_nid)
                abs_p = (repo_root / rel).resolve()
                if abs_p.is_file():
                    test_files.append((abs_p, rel))
        elif arg.endswith(".py"):
            rel = _normalize_rel_path(arg, repo_root)
            if rel is not None:
                abs_p = (repo_root / rel).resolve()
                if abs_p.is_file():
                    test_files.append((abs_p, rel))
        i += 1
    return nodeids, test_files, has_k


def _resolve_pytest_runner(tokens: list[str], repo_root: Path) -> list[str]:
    """Return the ``[python, -m, pytest]`` or ``[pytest]`` prefix for ``tokens``."""
    if tokens:
        head = tokens[0]
        if "/" in head or "\\" in head:
            head_path = Path(head)
            resolved = head_path if head_path.is_absolute() else (repo_root / head_path)
            if resolved.is_file():
                head_base = resolved.name
                if head_base == "python" or re.match(r"^python3(?:\.\d+)?$", head_base):
                    return [str(resolved), "-m", "pytest"]
                if head_base in {"pytest", "py.test"}:
                    return [str(resolved)]
    import importlib.util

    if importlib.util.find_spec("pytest") is not None:
        return [sys.executable, "-m", "pytest"]
    venv_py = repo_root / ".venv" / "bin" / "python"
    if venv_py.is_file():
        return [str(venv_py), "-m", "pytest"]
    venv_pytest = repo_root / ".venv" / "bin" / "pytest"
    if venv_pytest.is_file():
        return [str(venv_pytest)]
    which_pytest = shutil.which(tokens[0]) if tokens and tokens[0] in {"pytest", "py.test"} else None
    if which_pytest:
        return [which_pytest]
    which_default = shutil.which("pytest")
    if which_default:
        return [which_default]
    return [sys.executable, "-m", "pytest"]


def _run_pytest_with_plugin(
    pytest_args: list[str],
    repo_root: Path,
    env: dict[str, str],
    out_path: Path,
    timeout_sec: float,
    runner_prefix: list[str] | None = None,
) -> tuple[dict[str, Any], str, bool]:
    prefix = runner_prefix or [sys.executable, "-m", "pytest"]
    base_flags = [
        *prefix,
        "-q",
        "--tb=short",
    ]
    plugin_flags = [
        "-p",
        "whole_body_compute.local.sbfl_pytest_plugin",
        *pytest_args,
    ]
    run_env = dict(env)
    run_env["WBC_SBFL_OUT"] = str(out_path)
    run_env["WBC_SBFL_REPO_ROOT"] = str(repo_root)
    wbc_src = str(Path(__file__).resolve().parents[2])
    existing_pp = run_env.get("PYTHONPATH", "")
    if wbc_src not in existing_pp.split(os.pathsep):
        run_env["PYTHONPATH"] = f"{existing_pp}{os.pathsep}{wbc_src}" if existing_pp else wbc_src

    proc: subprocess.CompletedProcess[str] | None = None
    for use_empty_addopts in (True, False):
        cmd = [*base_flags, *(["-o", "addopts="] if use_empty_addopts else []), *plugin_flags]
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(repo_root),
                env=run_env,
                capture_output=True,
                text=True,
                timeout=max(0.5, timeout_sec),
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {}, "pytest timed out", True
        combined_out = f"{proc.stdout}\n{proc.stderr}"
        if use_empty_addopts and proc.returncode in (3, 4) and "Unknown config option" in combined_out:
            continue
        break

    assert proc is not None
    tests_data: dict[str, Any] = {}
    if out_path.is_file():
        try:
            payload = json.loads(out_path.read_text(encoding="utf-8"))
            raw_tests = payload.get("tests")
            if isinstance(raw_tests, dict):
                tests_data = raw_tests
        except (OSError, json.JSONDecodeError, ValueError):
            tests_data = {}
    err_summary = _compact_output_error(proc.stdout, proc.stderr)
    return tests_data, err_summary, False


def _normalize_returns_map(
    raw_returns: Any,
    repo_root: Path,
) -> dict[str, dict[int, set[str]]]:
    """Normalize raw JSON ``{file: {lineno_str: [shape|exact, ...]}}`` to repo-relative keys."""
    out: dict[str, dict[int, set[str]]] = {}
    if not isinstance(raw_returns, dict):
        return out
    for fp, ln_map in raw_returns.items():
        rel = _normalize_rel_path(fp, repo_root)
        if not rel or not isinstance(ln_map, dict):
            continue
        parsed_lines: dict[int, set[str]] = {}
        for ln_key, sigs in ln_map.items():
            try:
                ln_int = int(ln_key)
            except (TypeError, ValueError):
                continue
            if ln_int > 0 and isinstance(sigs, list) and sigs:
                parsed_lines[ln_int] = {str(s) for s in sigs if isinstance(s, str)}
        if parsed_lines:
            out[rel] = parsed_lines
    return out


def _collect_pytest_spectra(
    localize_cmd: str,
    tokens: list[str],
    extra_env: dict[str, str],
    pass_cmd: str | list[str] | None,
    repo_root: Path,
    max_passing: int,
    timeout_sec: float,
) -> tuple[
    list[dict[str, set[int]]],
    list[dict[str, set[int]]],
    list[dict[str, dict[int, set[str]]]],
    list[dict[str, dict[int, set[str]]]],
    str,
    str,
    bool,
]:
    del localize_cmd
    env = _build_subprocess_env(repo_root, extra_env)
    runner_prefix = _resolve_pytest_runner(tokens, repo_root)
    pytest_args = _extract_pytest_args(tokens)
    nodeids, test_files, has_k = _find_pytest_target_info(pytest_args, repo_root)

    failing_runs: list[dict[str, set[int]]] = []
    passing_runs: list[dict[str, set[int]]] = []
    failing_returns: list[dict[str, dict[int, set[str]]]] = []
    passing_returns: list[dict[str, dict[int, set[str]]]] = []
    error_messages: list[str] = []
    timed_out = False

    def _ingest_tests(tests_dict: dict[str, Any], *, allow_fail: bool, allow_pass: bool) -> None:
        for info in tests_dict.values():
            if not isinstance(info, dict):
                continue
            outcome = info.get("outcome")
            raw_files = info.get("files") or {}
            line_map: dict[str, set[int]] = {}
            for fp, lines in raw_files.items():
                rel = _normalize_rel_path(fp, repo_root)
                if rel and isinstance(lines, list) and lines:
                    line_map[rel] = {int(ln) for ln in lines if int(ln) > 0}
            ret_map = _normalize_returns_map(info.get("returns"), repo_root)
            if outcome == "failed" and allow_fail:
                failing_runs.append(line_map)
                failing_returns.append(ret_map)
                err = str(info.get("error") or "").strip()
                if err:
                    error_messages.append(err)
            elif outcome == "passed" and allow_pass:
                passing_runs.append(line_map)
                passing_returns.append(ret_map)

    with tempfile.TemporaryDirectory(prefix="wbc_sbfl_pytest_") as td:
        td_path = Path(td)
        out_main = td_path / "main.json"

        run_args = list(pytest_args)
        if pass_cmd is None and nodeids and not has_k and max_passing > 0:
            siblings: list[str] = []
            seen_nids = set(nodeids)
            for abs_f, rel_f in test_files:
                siblings.extend(
                    _discover_sibling_nodeids(abs_f, rel_f, seen_nids, max_passing - len(siblings))
                )
                seen_nids.update(siblings)
                if len(siblings) >= max_passing:
                    break
            if siblings:
                cleaned = _strip_fail_fast_flags(run_args)
                # Place passing siblings BEFORE failing target nodeids so one-time lazy
                # imports/backend init warm up during passing runs instead of biasing ef=1,ep=0.
                flags: list[str] = []
                targets: list[str] = []
                skip_next = False
                for idx_arg, tok in enumerate(cleaned):
                    if skip_next:
                        flags.append(tok)
                        skip_next = False
                        continue
                    if tok.startswith("-"):
                        flags.append(tok)
                        if tok in {"-k", "-m", "-c", "-o", "--rootdir", "--confcutdir"} and idx_arg + 1 < len(cleaned):
                            skip_next = True
                    else:
                        targets.append(tok)
                run_args = [*flags, *siblings, *targets]

        main_tests, main_err, main_to = _run_pytest_with_plugin(
            run_args, repo_root, env, out_main, timeout_sec, runner_prefix=runner_prefix
        )
        if main_to:
            timed_out = True
        if main_err:
            error_messages.append(main_err)
        _ingest_tests(main_tests, allow_fail=True, allow_pass=(pass_cmd is None))

        if pass_cmd is None and has_k and not passing_runs and test_files and max_passing > 0 and not timed_out:
            seen_nids = set(main_tests.keys()) | set(nodeids)
            siblings = []
            for abs_f, rel_f in test_files:
                siblings.extend(
                    _discover_sibling_nodeids(abs_f, rel_f, seen_nids, max_passing - len(siblings))
                )
                seen_nids.update(siblings)
                if len(siblings) >= max_passing:
                    break
            if siblings:
                out_sib = td_path / "siblings.json"
                sib_tests, _, sib_to = _run_pytest_with_plugin(
                    siblings, repo_root, env, out_sib, timeout_sec, runner_prefix=runner_prefix
                )
                if sib_to:
                    timed_out = True
                _ingest_tests(sib_tests, allow_fail=False, allow_pass=True)

        if (
            pass_cmd is None
            and len(passing_runs) <= 1
            and failing_runs
            and test_files
            and max_passing > len(passing_runs)
            and not timed_out
        ):
            seen_nids = set(main_tests.keys()) | set(nodeids)
            neigh_cap = min(6, max_passing - len(passing_runs))
            neighbors = _discover_neighbor_file_nodeids(test_files, repo_root, seen_nids, neigh_cap)
            if neighbors:
                out_neigh = td_path / "neighbors.json"
                neigh_tests, _, neigh_to = _run_pytest_with_plugin(
                    neighbors, repo_root, env, out_neigh, timeout_sec, runner_prefix=runner_prefix
                )
                if neigh_to:
                    timed_out = True
                _ingest_tests(neigh_tests, allow_fail=False, allow_pass=True)

        if pass_cmd is not None and not timed_out:
            pass_list = [pass_cmd] if isinstance(pass_cmd, str) else list(pass_cmd)
            for idx, pcmd in enumerate(pass_list[:max_passing]):
                p_tokens_raw = _split_cmd(pcmd)
                p_env_extra, p_tokens = _strip_env_and_uv(p_tokens_raw)
                p_kind = _detect_mode_kind(p_tokens, repo_root)
                if p_kind == "pytest":
                    p_env = _build_subprocess_env(repo_root, p_env_extra)
                    p_out = td_path / f"pass_{idx}.json"
                    p_tests, _, p_to = _run_pytest_with_plugin(
                        _extract_pytest_args(p_tokens),
                        repo_root,
                        p_env,
                        p_out,
                        timeout_sec,
                        runner_prefix=_resolve_pytest_runner(p_tokens, repo_root),
                    )
                    if p_to:
                        timed_out = True
                        break
                    _ingest_tests(p_tests, allow_fail=False, allow_pass=True)
                elif p_kind == "python":
                    lmap, rmap, _, p_rc, p_to = _run_single_python_cmd(
                        p_tokens, p_env_extra, repo_root, timeout_sec
                    )
                    if p_to:
                        timed_out = True
                        break
                    if p_rc == 0:
                        passing_runs.append(lmap)
                        passing_returns.append(rmap)
                else:
                    lmap, _, p_rc, p_to = _run_single_shell_cmd(
                        pcmd, p_tokens, p_env_extra, repo_root, timeout_sec
                    )
                    if p_to:
                        timed_out = True
                        break
                    if p_rc == 0:
                        passing_runs.append(lmap)
                        passing_returns.append({})

    if max_passing >= 0:
        passing_runs = passing_runs[:max_passing]
        passing_returns = passing_returns[:max_passing]
    mode = "pytest_spectrum" if passing_runs else "dynamic_slice"
    error_summary = error_messages[0] if error_messages else ""
    return failing_runs, passing_runs, failing_returns, passing_returns, mode, error_summary, timed_out


def _resolve_python_executable(tokens: list[str], repo_root: Path) -> str:
    """Resolve the Python interpreter for ``tokens`` (preserving repo ``.venv`` interpreters)."""
    if tokens:
        head = tokens[0]
        if "/" in head or "\\" in head:
            head_path = Path(head)
            resolved = head_path if head_path.is_absolute() else (repo_root / head_path)
            if resolved.is_file():
                head_base = resolved.name
                if head_base == "python" or re.match(r"^python3(?:\.\d+)?$", head_base):
                    return str(resolved)
    venv_py = repo_root / ".venv" / "bin" / "python"
    if venv_py.is_file():
        return str(venv_py)
    return sys.executable


def _run_single_python_cmd(
    tokens: list[str],
    extra_env: dict[str, str],
    repo_root: Path,
    timeout_sec: float,
) -> tuple[dict[str, set[int]], dict[str, dict[int, set[str]]], str, int, bool]:
    """Execute one Python invocation under ``sbfl --trace-py``."""
    env = _build_subprocess_env(repo_root, extra_env)
    head_base = Path(tokens[0]).name if tokens else ""
    py_args = list(tokens[1:]) if (head_base == "python" or head_base.startswith("python3")) else list(tokens)
    py_exe = _resolve_python_executable(tokens, repo_root)

    trace_flag = "--trace-py"
    target_args = py_args
    if len(py_args) >= 2 and py_args[0] == "-c":
        trace_flag = "--trace-py-code"
        target_args = py_args[1:]
    elif len(py_args) >= 2 and py_args[0] == "-m":
        trace_flag = "--trace-py-mod"
        target_args = py_args[1:]

    with tempfile.TemporaryDirectory(prefix="wbc_sbfl_py_") as td:
        out_path = Path(td) / "py_trace.json"
        cmd = [
            py_exe,
            "-m",
            "whole_body_compute.local.sbfl",
            trace_flag,
            str(out_path),
            str(repo_root),
            "--",
            *target_args,
        ]
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(repo_root),
                env=env,
                capture_output=True,
                text=True,
                timeout=max(0.5, timeout_sec),
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {}, {}, "python command timed out", 124, True

        line_map: dict[str, set[int]] = {}
        ret_map: dict[str, dict[int, set[str]]] = {}
        err_msg = ""
        if out_path.is_file():
            try:
                payload = json.loads(out_path.read_text(encoding="utf-8"))
                raw_files = payload.get("files") or {}
                for fp, lines in raw_files.items():
                    rel = _normalize_rel_path(fp, repo_root)
                    if rel and isinstance(lines, list) and lines:
                        line_map[rel] = {int(ln) for ln in lines if int(ln) > 0}
                ret_map = _normalize_returns_map(payload.get("returns"), repo_root)
                err_msg = str(payload.get("error") or "").strip()
            except (OSError, json.JSONDecodeError, ValueError, TypeError):
                line_map = {}
                ret_map = {}
        if not err_msg:
            err_msg = _compact_output_error(proc.stdout, proc.stderr)
        return line_map, ret_map, err_msg, proc.returncode, False


def _build_bash_init_snippet(trace_file: Path) -> str:
    quoted_trace = shlex.quote(str(trace_file))
    return (
        f"exec 9>>{quoted_trace}\n"
        'if [ "${BASH_VERSINFO[0]:-3}" -ge 4 ]; then\n'
        "  export BASH_XTRACEFD=9\n"
        '  export PS4=$\'\\x1e\'"\\${BASH_SOURCE[0]:-\\$0}:\\${LINENO}:\\${FUNCNAME[0]:-main}"$\'\\x1f\'\n'
        "  set -x\n"
        "else\n"
        "  set -T\n"
        '  trap \'printf "\\036%s:%s:%s\\037\\n" "${BASH_SOURCE[0]:-$0}" "$LINENO" "${FUNCNAME[0]:-main}" >&9 2>/dev/null\' DEBUG\n'
        "fi\n"
    )


def _parse_bash_trace(trace_path: Path, init_sh: Path, repo_root: Path) -> dict[str, set[int]]:
    if not trace_path.is_file():
        return {}
    raw = trace_path.read_text(encoding="utf-8", errors="replace")
    init_resolved = init_sh.resolve()
    line_map: dict[str, set[int]] = {}
    for match in _BASH_TRACE_RECORD_RE.finditer(raw):
        file_str = match.group(1).strip()
        lineno = int(match.group(2))
        if lineno <= 0 or not file_str:
            continue
        cand = Path(file_str)
        if not cand.is_absolute():
            cand = repo_root / cand
        try:
            resolved = cand.resolve()
        except OSError:
            continue
        if resolved == init_resolved:
            continue
        rel = _normalize_rel_path(str(resolved), repo_root)
        if rel is None:
            continue
        bucket = line_map.get(rel)
        if bucket is None:
            line_map[rel] = {lineno}
        else:
            bucket.add(lineno)
    return line_map


def _run_single_shell_cmd(
    raw_cmd: str,
    tokens: list[str],
    extra_env: dict[str, str],
    repo_root: Path,
    timeout_sec: float,
) -> tuple[dict[str, set[int]], str, int, bool]:
    """Execute one Bash/shell command with clean stdout/stderr via ``BASH_ENV``."""
    env = _build_subprocess_env(repo_root, extra_env)

    shell_meta = any(op in raw_cmd for op in ("|", "&&", "||", ";", ">", "<", "$(", "`"))
    sub_cmd: list[str]
    if not shell_meta and tokens:
        head = tokens[0]
        head_base = Path(head).name
        if head_base in {"bash", "sh"} and len(tokens) >= 2:
            sub_cmd = ["bash", *tokens[1:]]
        elif head.endswith((".sh", ".bash")):
            sub_cmd = ["bash", *tokens]
        else:
            sub_cmd = ["bash", "-c", raw_cmd]
    else:
        sub_cmd = ["bash", "-c", raw_cmd]

    with tempfile.TemporaryDirectory(prefix="wbc_sbfl_sh_") as td:
        td_path = Path(td)
        trace_file = td_path / "xtrace.dat"
        init_sh = td_path / "init.sh"
        init_sh.write_text(_build_bash_init_snippet(trace_file), encoding="utf-8")
        env["BASH_ENV"] = str(init_sh)

        try:
            proc = subprocess.run(
                sub_cmd,
                cwd=str(repo_root),
                env=env,
                capture_output=True,
                text=True,
                timeout=max(0.5, timeout_sec),
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {}, "shell command timed out", 124, True

        line_map = _parse_bash_trace(trace_file, init_sh, repo_root)
        err_msg = _compact_output_error(proc.stdout, proc.stderr)
        return line_map, err_msg, proc.returncode, False


def _probe_cli_pass_cmd(
    probe_tokens: list[str],
    repo_root: Path,
    env: dict[str, str],
    timeout_sec: float = 2.0,
) -> bool:
    """Return True if a read-only CLI probe exits 0 within ``timeout_sec``."""
    try:
        proc = subprocess.run(
            probe_tokens,
            cwd=str(repo_root),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        return proc.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _auto_discover_cli_pass_cmds(localize_cmd: str, repo_root: Path) -> list[str]:
    """Discover safe read-only passing contrast commands for a non-pytest CLI/Bash command."""
    raw_tokens = _split_cmd(localize_cmd)
    extra_env, tokens = _strip_env_and_uv(raw_tokens)
    env = _build_subprocess_env(repo_root, extra_env)
    env_prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in extra_env.items())

    shell_meta = any(op in localize_cmd for op in ("|", "&&", "||", ";", ">", "<", "$(", "`"))
    entrypoint_tokens: list[str] = []
    probe_prefix: list[str] = []

    if not shell_meta and tokens:
        head = tokens[0]
        head_base = Path(head).name
        if head_base in {"bash", "sh"}:
            if len(tokens) >= 2 and not tokens[1].startswith("-"):
                entrypoint_tokens = tokens[:2]
                probe_prefix = ["bash", tokens[1]]
        elif head_base == "python" or re.match(r"^python3(?:\.\d+)?$", head_base):
            if len(tokens) >= 3 and tokens[1] == "-m":
                entrypoint_tokens = tokens[:3]
                probe_prefix = tokens[:3]
            elif len(tokens) >= 2 and not tokens[1].startswith("-"):
                entrypoint_tokens = tokens[:2]
                probe_prefix = tokens[:2]
        else:
            entrypoint_tokens = [head]
            probe_prefix = ["bash", head] if head.endswith((".sh", ".bash")) else [head]

    discovered: list[str] = []
    seen: set[str] = set()
    loc_stripped = localize_cmd.strip()

    def _maybe_add(cmd_tokens: list[str], probe_tokens: list[str]) -> None:
        cmd_str = shlex.join(cmd_tokens)
        if env_prefix:
            cmd_str = f"{env_prefix} {cmd_str}"
        if cmd_str == loc_stripped or _split_cmd(cmd_str) == raw_tokens or cmd_str in seen:
            return
        if _probe_cli_pass_cmd(probe_tokens, repo_root, env):
            seen.add(cmd_str)
            discovered.append(cmd_str)

    if entrypoint_tokens:
        for flag in ("-h", "--help"):
            if len(discovered) >= 2:
                break
            _maybe_add([*entrypoint_tokens, flag], [*probe_prefix, flag])

    tests_dir = repo_root / "tests"
    if tests_dir.is_dir():
        test_scripts = [p for p in sorted(tests_dir.glob("*test*.sh")) if p.is_file()][:2]
        for test_sh in test_scripts:
            rel_sh = test_sh.relative_to(repo_root).as_posix()
            _maybe_add(["bash", rel_sh], ["bash", rel_sh])

    return discovered


def _collect_cmd_or_shell_spectra(
    mode_kind: str,
    localize_cmd: str,
    tokens: list[str],
    extra_env: dict[str, str],
    pass_cmd: str | list[str] | None,
    repo_root: Path,
    max_passing: int,
    timeout_sec: float,
) -> tuple[
    list[dict[str, set[int]]],
    list[dict[str, set[int]]],
    list[dict[str, dict[int, set[str]]]],
    list[dict[str, dict[int, set[str]]]],
    str,
    str,
    bool,
]:
    failing_runs: list[dict[str, set[int]]] = []
    passing_runs: list[dict[str, set[int]]] = []
    failing_returns: list[dict[str, dict[int, set[str]]]] = []
    passing_returns: list[dict[str, dict[int, set[str]]]] = []
    timed_out = False

    if mode_kind == "python":
        f_map, f_ret, err_msg, _, f_to = _run_single_python_cmd(tokens, extra_env, repo_root, timeout_sec)
        base_mode = "cmd_spectrum"
    else:
        f_map, err_msg, _, f_to = _run_single_shell_cmd(
            localize_cmd, tokens, extra_env, repo_root, timeout_sec
        )
        f_ret = {}
        base_mode = "shell_spectrum"

    if f_to:
        timed_out = True
    # Non-crash oracle rule: localize_cmd ALWAYS counts as ef=1 even when returncode == 0.
    failing_runs.append(f_map)
    failing_returns.append(f_ret)

    if pass_cmd is not None and not timed_out and max_passing > 0:
        raw_pass_list = [pass_cmd] if isinstance(pass_cmd, str) else list(pass_cmd)
        pass_list = [str(c) for c in raw_pass_list if str(c).strip()]
        for pcmd in pass_list[:max_passing]:
            p_raw_tokens = _split_cmd(pcmd)
            p_extra_env, p_tokens = _strip_env_and_uv(p_raw_tokens)
            p_kind = _detect_mode_kind(p_tokens, repo_root)
            p_ret: dict[str, dict[int, set[str]]] = {}
            if p_kind == "python":
                p_map, p_ret, _, p_rc, p_to = _run_single_python_cmd(
                    p_tokens, p_extra_env, repo_root, timeout_sec
                )
            elif p_kind == "pytest":
                with tempfile.TemporaryDirectory(prefix="wbc_sbfl_pass_pt_") as td:
                    p_out = Path(td) / "pass.json"
                    p_env = _build_subprocess_env(repo_root, p_extra_env)
                    p_tests, _, p_to = _run_pytest_with_plugin(
                        _extract_pytest_args(p_tokens),
                        repo_root,
                        p_env,
                        p_out,
                        timeout_sec,
                        runner_prefix=_resolve_pytest_runner(p_tokens, repo_root),
                    )
                    if p_to:
                        timed_out = True
                        break
                    for info in p_tests.values():
                        if isinstance(info, dict) and info.get("outcome") == "passed":
                            lmap: dict[str, set[int]] = {}
                            for fp, lines in (info.get("files") or {}).items():
                                rel = _normalize_rel_path(fp, repo_root)
                                if rel and lines:
                                    lmap[rel] = {int(ln) for ln in lines if int(ln) > 0}
                            passing_runs.append(lmap)
                            passing_returns.append(_normalize_returns_map(info.get("returns"), repo_root))
                continue
            else:
                p_map, _, p_rc, p_to = _run_single_shell_cmd(
                    pcmd, p_tokens, p_extra_env, repo_root, timeout_sec
                )

            if p_to:
                timed_out = True
                break
            if p_rc == 0:
                passing_runs.append(p_map)
                passing_returns.append(p_ret)

    passing_runs = passing_runs[:max_passing]
    passing_returns = passing_returns[:max_passing]
    mode = base_mode if passing_runs else "dynamic_slice"
    return failing_runs, passing_runs, failing_returns, passing_returns, mode, err_msg, timed_out


@dataclass
class _SymbolSpan:
    file_path: str
    symbol_name: str
    symbol_id: str
    slice_spec: str
    start_line: int
    end_line: int
    mutates_state: bool


def _collect_target_names(target: ast.AST, out: set[str]) -> None:
    if isinstance(target, ast.Name):
        out.add(target.id)
    elif isinstance(target, (ast.Tuple, ast.List, ast.Starred)):
        for elt in ast.iter_child_nodes(target):
            _collect_target_names(elt, out)


def _root_name(node: ast.AST) -> str | None:
    cur = node
    while isinstance(cur, (ast.Attribute, ast.Subscript)):
        cur = cur.value
    if isinstance(cur, ast.Name):
        return cur.id
    return None


def _is_self_attr(node: ast.AST) -> bool:
    return isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self"


def _detect_python_mutates_state(
    func_node: ast.FunctionDef | ast.AsyncFunctionDef,
    module_globals: set[str],
) -> bool:
    local_names: set[str] = set()
    args = func_node.args
    for a in [*args.posonlyargs, *args.args, *args.kwonlyargs]:
        local_names.add(a.arg)
    if args.vararg:
        local_names.add(args.vararg.arg)
    if args.kwarg:
        local_names.add(args.kwarg.arg)

    for node in ast.walk(func_node):
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                _collect_target_names(tgt, local_names)
        elif isinstance(node, (ast.AnnAssign, ast.For, ast.AsyncFor)):
            _collect_target_names(node.target, local_names)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    _collect_target_names(item.optional_vars, local_names)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            local_names.add(node.name)
        elif isinstance(node, ast.NamedExpr):
            local_names.add(node.target.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                local_names.add(alias.asname or alias.name.split(".", 1)[0])

    for node in ast.walk(func_node):
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            return True
        if isinstance(node, (ast.Assign, ast.Delete)):
            for tgt in node.targets:
                if _is_self_attr(tgt):
                    return True
                if isinstance(tgt, (ast.Attribute, ast.Subscript)):
                    root = _root_name(tgt)
                    if root and root not in local_names:
                        return True
        elif isinstance(node, ast.AugAssign) or (
            isinstance(node, ast.AnnAssign) and node.value is not None
        ):
            tgt = node.target
            if _is_self_attr(tgt):
                return True
            if isinstance(tgt, (ast.Attribute, ast.Subscript)):
                root = _root_name(tgt)
                if root and root not in local_names:
                    return True
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in _MUTATING_METHODS
        ):
            root = _root_name(node.func.value)
            if root and root in module_globals and root not in local_names:
                return True
    return False


def _group_uncovered_windows(
    uncovered: list[int],
    covered_ranges: list[tuple[int, int]],
    *,
    max_span: int = 35,
) -> list[tuple[int, int]]:
    """Partition uncovered top-level lines into windows strictly disjoint from ``covered_ranges``."""
    if not uncovered:
        return []
    windows: list[tuple[int, int]] = []
    w_start = uncovered[0]
    w_end = uncovered[0]
    for ln in uncovered[1:]:
        crosses_symbol = any(cs <= ln and ce >= w_end for cs, ce in covered_ranges)
        if not crosses_symbol and (ln - w_start) < max_span:
            w_end = ln
        else:
            windows.append((w_start, w_end))
            w_start = ln
            w_end = ln
    windows.append((w_start, w_end))
    return windows


def _extract_python_symbols(
    rel_path: str,
    source: str,
    executed_lines: set[int],
) -> list[_SymbolSpan]:
    try:
        tree = ast.parse(source, filename=rel_path)
    except SyntaxError:
        if not executed_lines:
            return []
        min_l, max_l = min(executed_lines), max(executed_lines)
        return [
            _SymbolSpan(
                file_path=rel_path,
                symbol_name="<module>",
                symbol_id=f"{rel_path}:{min_l}-{max_l}",
                slice_spec=f"{rel_path}:{min_l}-{max_l}",
                start_line=min_l,
                end_line=max_l,
                mutates_state=False,
            )
        ]

    module_globals: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                _collect_target_names(tgt, module_globals)
        elif isinstance(node, ast.AnnAssign):
            _collect_target_names(node.target, module_globals)

    spans: list[_SymbolSpan] = []
    covered_ranges: list[tuple[int, int]] = []

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            end_l = getattr(node, "end_lineno", node.lineno) or node.lineno
            covered_ranges.append((node.lineno, end_l))
            if any(node.lineno <= ln <= end_l for ln in executed_lines):
                spans.append(
                    _SymbolSpan(
                        file_path=rel_path,
                        symbol_name=node.name,
                        symbol_id=f"{rel_path}:{node.name}",
                        slice_spec=f"{rel_path}:{node.name}",
                        start_line=node.lineno,
                        end_line=end_l,
                        mutates_state=_detect_python_mutates_state(node, module_globals),
                    )
                )
        elif isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    end_l = getattr(item, "end_lineno", item.lineno) or item.lineno
                    covered_ranges.append((item.lineno, end_l))
                    if any(item.lineno <= ln <= end_l for ln in executed_lines):
                        qual = f"{node.name}.{item.name}"
                        spans.append(
                            _SymbolSpan(
                                file_path=rel_path,
                                symbol_name=qual,
                                symbol_id=f"{rel_path}:{qual}",
                                slice_spec=f"{rel_path}:{qual}",
                                start_line=item.lineno,
                                end_line=end_l,
                                mutates_state=_detect_python_mutates_state(item, module_globals),
                            )
                        )

    uncovered = sorted(
        ln for ln in executed_lines if not any(s <= ln <= e for s, e in covered_ranges)
    )
    for min_l, max_l in _group_uncovered_windows(uncovered, covered_ranges):
        mod_mutates = False
        for node in tree.body:
            if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Delete)):
                n_start = node.lineno
                n_end = getattr(node, "end_lineno", n_start) or n_start
                if any(n_start <= ln <= n_end for ln in range(min_l, max_l + 1)) and (
                    isinstance(node, ast.AugAssign)
                    or (
                        isinstance(node, ast.Assign)
                        and any(isinstance(t, (ast.Attribute, ast.Subscript)) for t in node.targets)
                    )
                ):
                    mod_mutates = True
                    break
        spans.append(
            _SymbolSpan(
                file_path=rel_path,
                symbol_name="<module>",
                symbol_id=f"{rel_path}:{min_l}-{max_l}",
                slice_spec=f"{rel_path}:{min_l}-{max_l}",
                start_line=min_l,
                end_line=max_l,
                mutates_state=mod_mutates,
            )
        )
    return spans


def _strip_bash_comment(line: str) -> str:
    in_sq = False
    in_dq = False
    escaped = False
    brace_param_depth = 0
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and not in_sq:
            escaped = True
            continue
        if ch == "'" and not in_dq:
            in_sq = not in_sq
        elif ch == '"' and not in_sq:
            in_dq = not in_dq
        elif not in_sq and not in_dq:
            if ch == "{" and idx > 0 and line[idx - 1] == "$":
                brace_param_depth += 1
            elif ch == "}" and brace_param_depth > 0:
                brace_param_depth -= 1
            elif (
                ch == "#"
                and brace_param_depth == 0
                and (idx == 0 or line[idx - 1] in (" ", "\t", ";", "&", "|", "(", ")"))
            ):
                return line[:idx]
    return line


def _bash_brace_delta(line: str) -> int:
    clean = _strip_bash_comment(line)
    delta = 0
    in_sq = False
    in_dq = False
    escaped = False
    for ch in clean:
        if escaped:
            escaped = False
            continue
        if ch == "\\" and not in_sq:
            escaped = True
            continue
        if ch == "'" and not in_dq:
            in_sq = not in_sq
        elif ch == '"' and not in_sq:
            in_dq = not in_dq
        elif not in_sq and not in_dq:
            if ch == "{":
                delta += 1
            elif ch == "}":
                delta -= 1
    return delta


def _detect_bash_mutates_state(lines: list[str], *, inside_function: bool) -> bool:
    local_vars: set[str] = set()
    for raw_line in lines:
        line = _strip_bash_comment(raw_line).strip()
        if not line:
            continue
        if _BASH_MUTATE_EXPORT_RE.match(line) or _BASH_DECLARE_GLOBAL_RE.match(line):
            return True
        loc_m = _BASH_LOCAL_RE.match(line)
        if loc_m:
            for part in loc_m.group(1).split():
                var_name = part.split("=", 1)[0].strip()
                if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", var_name):
                    local_vars.add(var_name)
            continue
        assign_m = _BASH_ASSIGN_RE.match(line)
        if assign_m:
            var_name = assign_m.group(1)
            if not inside_function or var_name not in local_vars:
                return True
    return False


def _extract_bash_symbols(
    rel_path: str,
    source: str,
    executed_lines: set[int],
) -> list[_SymbolSpan]:
    lines = source.splitlines()
    total_lines = len(lines)
    funcs: list[tuple[str, int, int]] = []

    idx = 0
    while idx < total_lines:
        line = lines[idx]
        m_same = _BASH_FUNC_SAME_LINE_RE.match(line)
        func_name: str | None = None
        start_idx = idx
        if m_same:
            func_name = m_same.group(1)
        else:
            m_next = _BASH_FUNC_NEXT_LINE_RE.match(line)
            if m_next and idx + 1 < total_lines and lines[idx + 1].lstrip().startswith("{"):
                func_name = m_next.group(1)
                idx += 1
        if func_name is not None:
            depth = _bash_brace_delta(lines[idx])
            end_idx = idx
            while depth > 0 and end_idx + 1 < total_lines:
                end_idx += 1
                depth += _bash_brace_delta(lines[end_idx])
            funcs.append((func_name, start_idx + 1, end_idx + 1))
            idx = end_idx + 1
            continue
        idx += 1

    spans: list[_SymbolSpan] = []
    covered: list[tuple[int, int]] = []
    for fname, s_line, e_line in funcs:
        covered.append((s_line, e_line))
        if any(s_line <= ln <= e_line for ln in executed_lines):
            body_lines = lines[s_line - 1 : e_line]
            spans.append(
                _SymbolSpan(
                    file_path=rel_path,
                    symbol_name=fname,
                    symbol_id=f"{rel_path}:{fname}",
                    slice_spec=f"{rel_path}:{s_line}-{e_line}",
                    start_line=s_line,
                    end_line=e_line,
                    mutates_state=_detect_bash_mutates_state(body_lines, inside_function=True),
                )
            )

    uncovered = sorted(ln for ln in executed_lines if not any(s <= ln <= e for s, e in covered))
    for ws, we in _group_uncovered_windows(uncovered, covered):
        win_lines = lines[ws - 1 : we]
        spans.append(
            _SymbolSpan(
                file_path=rel_path,
                symbol_name=f"{ws}-{we}",
                symbol_id=f"{rel_path}:{ws}-{we}",
                slice_spec=f"{rel_path}:{ws}-{we}",
                start_line=ws,
                end_line=we,
                mutates_state=_detect_bash_mutates_state(win_lines, inside_function=False),
            )
        )
    return spans


def _extract_file_symbols(
    repo_root: Path,
    rel_path: str,
    executed_lines: set[int],
) -> list[_SymbolSpan]:
    fpath = repo_root / rel_path
    if not fpath.is_file() or not executed_lines:
        return []
    try:
        source = fpath.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []

    ext = fpath.suffix.lower()
    if ext == ".py":
        return _extract_python_symbols(rel_path, source, executed_lines)
    if ext in {".sh", ".bash", ".zsh"}:
        return _extract_bash_symbols(rel_path, source, executed_lines)
    if ext in POLYGLOT_EXTENSIONS:
        poly_syms, _ = extract_polyglot_symbols(fpath, source, prefer_treesitter=False)
        spans: list[_SymbolSpan] = []
        for ps in poly_syms:
            if any(ps.start_line <= ln <= ps.end_line for ln in executed_lines):
                qual = f"{ps.parent_class}.{ps.name}" if ps.parent_class else ps.name
                spans.append(
                    _SymbolSpan(
                        file_path=rel_path,
                        symbol_name=qual,
                        symbol_id=f"{rel_path}:{qual}",
                        slice_spec=f"{rel_path}:{qual}",
                        start_line=ps.start_line,
                        end_line=ps.end_line,
                        mutates_state=False,
                    )
                )
        if spans:
            return spans

    min_l, max_l = min(executed_lines), max(executed_lines)
    return [
        _SymbolSpan(
            file_path=rel_path,
            symbol_name=f"{min_l}-{max_l}",
            symbol_id=f"{rel_path}:{min_l}-{max_l}",
            slice_spec=f"{rel_path}:{min_l}-{max_l}",
            start_line=min_l,
            end_line=max_l,
            mutates_state=False,
        )
    ]


def _get_git_modified_lines(repo_root: Path) -> dict[str, set[int]]:
    """Return ``{rel_path: {modified_line_numbers}}`` from ``git diff -U0`` (<0.25s)."""
    try:
        proc = subprocess.run(
            ["git", "diff", "-U0", "--no-color"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=0.25,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    if proc.returncode != 0 or not proc.stdout:
        return {}

    modified: dict[str, set[int]] = {}
    current_file: str | None = None
    for line in proc.stdout.splitlines():
        fm = _GIT_DIFF_FILE_RE.match(line)
        if fm:
            current_file = Path(fm.group(1).strip()).as_posix()
            continue
        hm = _GIT_DIFF_HUNK_RE.match(line)
        if hm and current_file is not None:
            start = int(hm.group(1))
            count = int(hm.group(2)) if hm.group(2) is not None else 1
            bucket = modified.setdefault(current_file, set())
            if count <= 0:
                bucket.add(max(1, start))
            else:
                bucket.update(range(start, start + count))
    return modified


_MODULE_SPAN_RE = re.compile(r"^\d+-\d+$")
_DIAGNOSTIC_PATH_TOKENS = (
    "/pytester.py",
    "/outcomes.py",
    "/exceptions.py",
    "/deprecation.py",
    "/util/logging.py",
    "/locale/__init__.py",
)
_DIAGNOSTIC_SYMBOL_TOKENS = (
    "OutcomeException",
    "_no_match_line",
    "._fail",
    "deprecated",
)


def _resolve_module_to_rel_path(
    repo_root: Path,
    module_name: str | None,
    *,
    level: int = 0,
    importer_rel_path: str = "",
) -> Path | None:
    """Resolve a Python module import to an existing non-test file inside ``repo_root``."""
    parts: list[str] = []
    if level > 0 and importer_rel_path:
        pkg_parts = list(Path(importer_rel_path).parts[:-1])
        if level - 1 <= len(pkg_parts):
            parts.extend(pkg_parts[: len(pkg_parts) - (level - 1)])
    if module_name:
        parts.extend(p for p in module_name.split(".") if p)
    if not parts:
        return None

    rel_mod = Path(*parts)
    candidates = [
        repo_root / rel_mod.with_suffix(".py"),
        repo_root / "src" / rel_mod.with_suffix(".py"),
        repo_root / rel_mod / "__init__.py",
        repo_root / "src" / rel_mod / "__init__.py",
    ]
    for cand in candidates:
        if cand.is_file():
            try:
                cand.resolve().relative_to(repo_root.resolve())
                return cand
            except ValueError:
                continue
    return None


def _parse_import_from_map(tree: ast.AST) -> dict[str, tuple[str | None, str, int]]:
    """Map imported local alias -> ``(module, orig_name, level)`` from ``ast.ImportFrom``."""
    out: dict[str, tuple[str | None, str, int]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "*":
                    continue
                local = alias.asname or alias.name
                out[local] = (node.module, alias.name, node.level or 0)
    return out


def _infer_test_imported_suspects(
    failing_union: dict[str, set[int]],
    repo_root: Path,
    *,
    total_failing: int,
    total_passing: int,
    top_k: int,
) -> list[SBFLSuspect]:
    """Fallback when 0 non-test symbols executed (e.g., C-level ``TypeError`` on call).

    Inspects AST ``Name`` references on the failing test's executed lines and
    resolves matching ``ImportFrom`` targets (with 1-hop ``__init__.py`` re-export
    following) to non-test project symbols.
    """
    inferred: list[SBFLSuspect] = []
    seen_ids: set[str] = set()

    for fp, exec_lines in sorted(failing_union.items()):
        if not _is_test_file(fp) or not fp.endswith(".py") or not exec_lines:
            continue
        test_abs = repo_root / fp
        try:
            src = test_abs.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src, filename=fp)
        except (OSError, SyntaxError):
            continue

        imp_map = _parse_import_from_map(tree)
        if not imp_map:
            continue

        # Collect imported names referenced on executed lines (latest lines first).
        line_names: list[tuple[int, str]] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in imp_map:
                ln = getattr(node, "lineno", 0)
                if ln in exec_lines:
                    line_names.append((ln, node.id))
        line_names.sort(key=lambda item: -item[0])

        ordered_names: list[str] = []
        seen_names: set[str] = set()
        for _, nm in line_names:
            if nm not in seen_names:
                seen_names.add(nm)
                ordered_names.append(nm)

        for nm in ordered_names:
            mod, orig, lvl = imp_map[nm]
            target_file = _resolve_module_to_rel_path(
                repo_root, mod, level=lvl, importer_rel_path=fp
            )
            if target_file is None:
                continue

            # Follow 1-hop re-export inside __init__.py (e.g. sklearn/impute/__init__.py)
            if target_file.name == "__init__.py":
                try:
                    init_rel = target_file.resolve().relative_to(repo_root.resolve()).as_posix()
                    init_src = target_file.read_text(encoding="utf-8", errors="replace")
                    init_tree = ast.parse(init_src, filename=init_rel)
                    init_map = _parse_import_from_map(init_tree)
                    if orig in init_map:
                        r_mod, r_orig, r_lvl = init_map[orig]
                        reexported = _resolve_module_to_rel_path(
                            repo_root, r_mod, level=r_lvl, importer_rel_path=init_rel
                        )
                        if reexported is not None:
                            target_file = reexported
                            orig = r_orig
                except (OSError, SyntaxError, ValueError):
                    pass

            try:
                target_rel = target_file.resolve().relative_to(repo_root.resolve()).as_posix()
            except ValueError:
                continue
            if _is_test_file(target_rel):
                continue

            try:
                t_src = target_file.read_text(encoding="utf-8", errors="replace")
                t_tree = ast.parse(t_src, filename=target_rel)
            except (OSError, SyntaxError):
                continue

            # Find matching class.__init__, class, or function definition
            matched_spans: list[tuple[str, int, int]] = []
            for node in ast.walk(t_tree):
                if isinstance(node, ast.ClassDef) and node.name == orig:
                    init_fn = next(
                        (
                            ch
                            for ch in node.body
                            if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef))
                            and ch.name == "__init__"
                        ),
                        None,
                    )
                    if init_fn is not None:
                        s_ln = init_fn.lineno
                        e_ln = getattr(init_fn, "end_lineno", s_ln) or s_ln
                        matched_spans.append((f"{orig}.__init__", s_ln, e_ln))
                    else:
                        s_ln = node.lineno
                        e_ln = getattr(node, "end_lineno", s_ln) or s_ln
                        matched_spans.append((orig, s_ln, e_ln))
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == orig:
                    s_ln = node.lineno
                    e_ln = getattr(node, "end_lineno", s_ln) or s_ln
                    matched_spans.append((orig, s_ln, e_ln))

            for sym_name, s_ln, e_ln in matched_spans:
                sym_id = f"{target_rel}:{sym_name}"
                if sym_id in seen_ids:
                    continue
                seen_ids.add(sym_id)
                inferred.append(
                    SBFLSuspect(
                        rank=len(inferred) + 1,
                        symbol_id=sym_id,
                        slice_spec=sym_id,
                        file_path=target_rel,
                        symbol_name=sym_name,
                        start_line=s_ln,
                        end_line=e_ln,
                        ochiai=1.0,
                        score=1.0,
                        ef=total_failing,
                        nf=0,
                        ep=0,
                        np=total_passing,
                        exclusive_lines=[],
                        mutates_state=False,
                        reasons=["ast_import_fallback"],
                    )
                )
                if len(inferred) >= max(1, top_k):
                    return inferred
    return inferred


def _extract_query_context(
    localize_cmd: str,
    error_summary: str,
) -> tuple[set[str], list[tuple[str, str]]]:
    """Extract lexical query tokens and ``(parent_pkg_prefix, target_mod_stem)`` pairs
    from ``localize_cmd`` and ``error_summary`` for Hybrid SBFL + IRFL tie-breaking.
    """
    query_tokens: set[str] = set()
    target_mods: list[tuple[str, str]] = []
    seen_mods: set[tuple[str, str]] = set()

    def _ingest_test_path(raw_path: str) -> None:
        clean = raw_path.strip().strip("'\"")
        if not clean.endswith(".py"):
            return
        p = Path(clean)
        stem = p.stem
        mod_stem = ""
        if stem.startswith("test_"):
            mod_stem = stem[5:].lstrip("_").lower()
        elif stem.startswith("unittest_"):
            mod_stem = stem[9:].lstrip("_").lower()
        elif stem.endswith("_test"):
            mod_stem = stem[:-5].lstrip("_").lower()
        if mod_stem and len(mod_stem) >= 3:
            query_tokens.update(_split_ident_tokens(mod_stem))
            # Derive parent package prefix by stripping /tests/ or /testing/ segments
            pkg_parts = [part for part in p.parts[:-1] if part not in {"tests", "testing", "."}]
            pkg_prefix = "/".join(pkg_parts)
            pair = (pkg_prefix, mod_stem)
            if pair not in seen_mods:
                seen_mods.add(pair)
                target_mods.append(pair)

    # Parse localize_cmd tokens
    for tok in _split_cmd(localize_cmd):
        if tok.startswith("-") or "=" in tok.split("::", 1)[0]:
            continue
        if "::" in tok:
            file_part, *rest = tok.split("::")
            _ingest_test_path(file_part)
            for seg in rest:
                query_tokens.update(_split_ident_tokens(seg.split("[", 1)[0]))
        elif tok.endswith(".py"):
            _ingest_test_path(tok)
        elif "." in tok and not tok.startswith(".") and "/" not in tok:
            # Django-style test label: e.g. basic.tests.ManagerTest.test_method
            for seg in tok.split("."):
                query_tokens.update(_split_ident_tokens(seg))

    # Also parse -k expression tokens if present
    raw_toks = _split_cmd(localize_cmd)
    for i, tok in enumerate(raw_toks):
        if tok == "-k" and i + 1 < len(raw_toks):
            query_tokens.update(_split_ident_tokens(raw_toks[i + 1]))

    # Parse failing nodeid in error_summary (e.g. "FAILED path/test_foo.py::TestBar::test_baz - ...")
    if error_summary:
        m = re.search(r"([A-Za-z0-9_./-]+\.py)::([^\s\[]+)", error_summary)
        if m:
            _ingest_test_path(m.group(1))
            for seg in m.group(2).split("::"):
                query_tokens.update(_split_ident_tokens(seg))

    return query_tokens, target_mods


def _is_diagnostic_plumbing(
    file_path: str,
    symbol_name: str,
    query_tokens: set[str] | None = None,
) -> bool:
    norm_fp = "/" + file_path.lstrip("/")
    if any(norm_fp.endswith(tok) for tok in _DIAGNOSTIC_PATH_TOKENS):
        return True
    if any(tok in symbol_name for tok in _DIAGNOSTIC_SYMBOL_TOKENS):
        return True
    # De-bias assertion/diff formatting helpers that only execute when an assertion fails
    # (unless the failing test itself targets formatting/repr).
    if norm_fp.endswith("/formatting.py") and not (
        query_tokens and ({"formatting", "format", "repr", "diff"} & query_tokens)
    ):
        sym_low = symbol_name.lower()
        if any(k in sym_low for k in ("diff", "repr", "format", "summarize")):
            return True
    return False


def _rank_suspects(
    failing_runs: list[dict[str, set[int]]],
    passing_runs: list[dict[str, set[int]]],
    repo_root: Path,
    *,
    top_k: int,
    include_tests: bool,
    localize_cmd: str = "",
    error_summary: str = "",
    failing_returns: list[dict[str, dict[int, set[str]]]] | None = None,
    passing_returns: list[dict[str, dict[int, set[str]]]] | None = None,
) -> tuple[list[SBFLSuspect], int]:
    total_failing = len(failing_runs)
    total_passing = len(passing_runs)
    if total_failing == 0:
        return [], 0

    failing_union: dict[str, set[int]] = {}
    passing_union: dict[str, set[int]] = {}
    for run in failing_runs:
        for fp, lines in run.items():
            failing_union.setdefault(fp, set()).update(lines)
    for run in passing_runs:
        for fp, lines in run.items():
            passing_union.setdefault(fp, set()).update(lines)

    all_symbols: list[_SymbolSpan] = []
    for fp, exec_lines in sorted(failing_union.items()):
        all_symbols.extend(_extract_file_symbols(repo_root, fp, exec_lines))

    if not all_symbols:
        return [], 0

    if include_tests:
        candidate_symbols = all_symbols
    else:
        non_test = [s for s in all_symbols if not _is_test_file(s.file_path)]
        if non_test:
            candidate_symbols = non_test
        else:
            inferred = _infer_test_imported_suspects(
                failing_union,
                repo_root,
                total_failing=total_failing,
                total_passing=total_passing,
                top_k=top_k,
            )
            if inferred:
                return inferred, len(inferred)
            candidate_symbols = all_symbols

    query_tokens, target_mods = _extract_query_context(localize_cmd, error_summary)
    git_modified = _get_git_modified_lines(repo_root)
    has_named_symbol = any(not _MODULE_SPAN_RE.fullmatch(s.symbol_name) for s in candidate_symbols)
    has_non_diag = any(
        not _is_diagnostic_plumbing(s.file_path, s.symbol_name, query_tokens)
        for s in candidate_symbols
    )

    # Pre-aggregate per-symbol return-value signatures for differential value-divergence scoring
    fail_ret_union: dict[str, dict[int, set[str]]] = {}
    pass_ret_union: dict[str, dict[int, set[str]]] = {}
    if failing_returns and passing_returns:
        for rmap in failing_returns:
            for fp, ln_map in rmap.items():
                dst = fail_ret_union.setdefault(fp, {})
                for ln, sigs in ln_map.items():
                    dst.setdefault(ln, set()).update(sigs)
        for rmap in passing_returns:
            for fp, ln_map in rmap.items():
                dst = pass_ret_union.setdefault(fp, {})
                for ln, sigs in ln_map.items():
                    dst.setdefault(ln, set()).update(sigs)

    sym_ret_stats: dict[str, tuple[set[str], set[str], set[str], set[str]]] = {}
    any_identical_return_sym = False
    if fail_ret_union and pass_ret_union:
        for sym in candidate_symbols:
            f_ln_map = fail_ret_union.get(sym.file_path)
            p_ln_map = pass_ret_union.get(sym.file_path)
            if not f_ln_map or not p_ln_map:
                continue
            f_shapes: set[str] = set()
            f_exacts: set[str] = set()
            p_shapes: set[str] = set()
            p_exacts: set[str] = set()
            for ln, sigs in f_ln_map.items():
                if sym.start_line <= ln <= sym.end_line:
                    for sig in sigs:
                        sh, _, ex = sig.partition("|")
                        f_shapes.add(sh)
                        f_exacts.add(ex or sh)
            for ln, sigs in p_ln_map.items():
                if sym.start_line <= ln <= sym.end_line:
                    for sig in sigs:
                        sh, _, ex = sig.partition("|")
                        p_shapes.add(sh)
                        p_exacts.add(ex or sh)
            if f_exacts and p_exacts:
                sym_ret_stats[sym.symbol_id] = (f_shapes, p_shapes, f_exacts, p_exacts)
                if f_exacts == p_exacts:
                    any_identical_return_sym = True

    scored: list[SBFLSuspect] = []

    for sym in candidate_symbols:
        s_line, e_line = sym.start_line, sym.end_line
        fp = sym.file_path

        ef = sum(1 for run in failing_runs if any(s_line <= ln <= e_line for ln in run.get(fp, ())))
        if ef <= 0:
            continue
        nf = total_failing - ef
        ep = sum(1 for run in passing_runs if any(s_line <= ln <= e_line for ln in run.get(fp, ())))
        np = total_passing - ep

        fail_lines = {ln for ln in failing_union.get(fp, ()) if s_line <= ln <= e_line}
        pass_lines = {ln for ln in passing_union.get(fp, ()) if s_line <= ln <= e_line}
        exclusive_lines = sorted(fail_lines - pass_lines)

        raw_ochiai = compute_ochiai(ef, nf, ep)
        ochiai = round(raw_ochiai, 4)

        max_line_ochiai = raw_ochiai
        if fail_lines:
            for ln in fail_lines:
                l_ef = sum(1 for run in failing_runs if ln in run.get(fp, ()))
                l_ep = sum(1 for run in passing_runs if ln in run.get(fp, ()))
                l_och = compute_ochiai(l_ef, total_failing - l_ef, l_ep)
                max_line_ochiai = max(max_line_ochiai, l_och)

        bonuses = 0.0
        reasons: list[str] = []
        if max_line_ochiai > raw_ochiai:
            bonuses += 0.30 * (max_line_ochiai - raw_ochiai)
            reasons.append(f"line_ochiai:{max_line_ochiai:.2f}")
        if ep > 0 and exclusive_lines:
            bonuses += 0.04 + 0.008 * min(len(exclusive_lines), 8)
            reasons.append(f"exclusive_branch:L{exclusive_lines[0]}")
        if sym.mutates_state:
            bonuses += 0.05
            reasons.append("mutates_state")
        mod_lines = git_modified.get(fp)
        if mod_lines and any(s_line <= ln <= e_line for ln in mod_lines):
            bonuses += 0.03
            reasons.append("git_modified")
        if has_named_symbol and _MODULE_SPAN_RE.fullmatch(sym.symbol_name):
            bonuses -= 0.25
            reasons.append("module_span")
        if has_non_diag and _is_diagnostic_plumbing(fp, sym.symbol_name, query_tokens):
            bonuses -= 0.18
            reasons.append("diagnostic_plumbing")

        # Hybrid IRFL / Module-under-test lexical tie-breaker
        if target_mods:
            fp_path = Path(fp)
            fp_stem_norm = fp_path.stem.lstrip("_").lower()
            fp_dir = fp_path.parent.as_posix()
            mod_bonus = 0.0
            for pkg_prefix, mod_stem in target_mods:
                if fp_stem_norm == mod_stem:
                    if pkg_prefix and (fp_dir == pkg_prefix or fp_dir.startswith(pkg_prefix + "/")):
                        mod_bonus = max(mod_bonus, 0.10)
                    else:
                        mod_bonus = max(mod_bonus, 0.06)
            if mod_bonus > 0.0:
                bonuses += mod_bonus
                reasons.append("test_target_module")

        if query_tokens and not _MODULE_SPAN_RE.fullmatch(sym.symbol_name):
            sym_toks = _split_ident_tokens(sym.symbol_name)
            path_toks = _split_ident_tokens(Path(fp).stem)
            sym_hits = sorted(sym_toks & query_tokens)
            path_hits = sorted((path_toks & query_tokens) - set(sym_hits))
            lex_bonus = min(0.12, 0.05 * len(sym_hits)) + min(0.08, 0.04 * len(path_hits))
            lex_bonus = min(0.16, lex_bonus)
            if lex_bonus > 0.0:
                bonuses += lex_bonus
                matched_preview = ",".join((sym_hits + path_hits)[:2])
                reasons.append(f"lexical:{matched_preview}")

        # Return-value divergence signal for same-path / tied suspects
        ret_stat = sym_ret_stats.get(sym.symbol_id)
        if ep > 0 and ret_stat is not None and not _MODULE_SPAN_RE.fullmatch(sym.symbol_name):
            f_shapes, p_shapes, f_exacts, p_exacts = ret_stat
            excl_shapes = sorted(f_shapes - p_shapes)
            excl_exacts = sorted(f_exacts - p_exacts)
            if excl_shapes:
                # Structural/type/sign/emptiness divergence (strong even when test inputs vary)
                bonuses += 0.10 if not exclusive_lines else 0.05
                reasons.append(f"value_shape_div:{excl_shapes[0]}")
            elif excl_exacts and any_identical_return_sym and not exclusive_lines:
                # Exact return-value divergence when other same-path helpers returned identical values
                div_ratio = len(excl_exacts) / max(1, len(f_exacts))
                bonuses += round(0.06 * div_ratio, 4)
                reasons.append(f"value_div:{excl_exacts[0]}")

        score = round(max(0.0, raw_ochiai + bonuses), 4)
        scored.append(
            SBFLSuspect(
                rank=0,
                symbol_id=sym.symbol_id,
                slice_spec=sym.slice_spec,
                file_path=fp,
                symbol_name=sym.symbol_name,
                start_line=s_line,
                end_line=e_line,
                ochiai=ochiai,
                score=score,
                ef=ef,
                nf=nf,
                ep=ep,
                np=np,
                exclusive_lines=exclusive_lines,
                mutates_state=sym.mutates_state,
                reasons=reasons,
            )
        )

    scored.sort(
        key=lambda s: (
            -s.score,
            -s.ochiai,
            -s.ef,
            -len(s.exclusive_lines),
            s.ep,
            s.file_path,
            s.start_line,
        )
    )
    total_executed = len(scored)
    top = scored[: max(0, top_k)]
    for idx, suspect in enumerate(top, start=1):
        suspect.rank = idx
    return top, total_executed


def run_sbfl(
    localize_cmd: str,
    *,
    pass_cmd: str | list[str] | None = None,
    repo_root: str | Path | None = None,
    top_k: int = 6,
    max_passing: int = 12,
    timeout_sec: float = 8.0,
    include_tests: bool = False,
) -> SBFLReport:
    """Run SBFL localization on a failing test or Python/Bash command."""
    t0 = time.perf_counter()
    root = Path(repo_root or Path.cwd()).resolve()
    pass_cmd_str = (
        pass_cmd
        if (pass_cmd is None or isinstance(pass_cmd, str))
        else " ; ".join(str(c) for c in pass_cmd)
    )

    raw_tokens = _split_cmd(localize_cmd)
    extra_env, tokens = _strip_env_and_uv(raw_tokens)
    mode_kind = _detect_mode_kind(tokens, root)

    if mode_kind == "pytest":
        (
            failing_runs,
            passing_runs,
            failing_returns,
            passing_returns,
            mode,
            error_summary,
            timed_out,
        ) = _collect_pytest_spectra(
            localize_cmd,
            tokens,
            extra_env,
            pass_cmd,
            root,
            max_passing,
            timeout_sec,
        )
    else:
        has_explicit_pass = bool(
            (isinstance(pass_cmd, str) and pass_cmd.strip())
            or (isinstance(pass_cmd, list) and any(str(c).strip() for c in pass_cmd))
        )
        effective_pass_cmd: str | list[str] | None = pass_cmd if has_explicit_pass else None
        if not has_explicit_pass and max_passing > 0:
            discovered = _auto_discover_cli_pass_cmds(localize_cmd, root)
            if discovered:
                effective_pass_cmd = discovered
                pass_cmd_str = " ; ".join(discovered)
        (
            failing_runs,
            passing_runs,
            failing_returns,
            passing_returns,
            mode,
            error_summary,
            timed_out,
        ) = _collect_cmd_or_shell_spectra(
            mode_kind,
            localize_cmd,
            tokens,
            extra_env,
            effective_pass_cmd,
            root,
            max_passing,
            timeout_sec,
        )

    suspects, total_executed = _rank_suspects(
        failing_runs,
        passing_runs,
        root,
        top_k=top_k,
        include_tests=include_tests,
        localize_cmd=localize_cmd,
        error_summary=error_summary,
        failing_returns=failing_returns,
        passing_returns=passing_returns,
    )
    confidence = _classify_sbfl_confidence(suspects)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return SBFLReport(
        localize_cmd=localize_cmd,
        pass_cmd=pass_cmd_str,
        mode=mode,
        total_failing=len(failing_runs),
        total_passing=len(passing_runs),
        elapsed_ms=elapsed_ms,
        suspects=suspects,
        total_executed_symbols=total_executed,
        slice_specs=[s.slice_spec for s in suspects],
        error_summary=error_summary,
        timed_out=timed_out,
        confidence=confidence,
    )


def _classify_sbfl_confidence(suspects: list[SBFLSuspect]) -> str:
    """Classify SBFL trace specificity as 'high', 'medium', or 'low'."""
    if not suspects:
        return "low"
    top_has_exclusive = any(bool(s.exclusive_lines) for s in suspects[:2])
    sharp_sep = (
        len(suspects) == 1
        or (len(suspects) >= 2 and (suspects[0].score - suspects[min(2, len(suspects) - 1)].score) >= 0.15)
    )
    if top_has_exclusive or (sharp_sep and suspects[0].ochiai >= 0.5):
        return "high"
    any_exclusive_top3 = any(bool(s.exclusive_lines) for s in suspects[:3])
    flat_sweep = len(suspects) >= 3 and (suspects[0].score - suspects[2].score) < 0.05
    if not any_exclusive_top3 and (flat_sweep or suspects[0].ochiai < 0.35):
        return "low"
    return "medium"


def _write_json_atomic(out_path: Path, payload: dict[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".sbfl_py_", suffix=".json", dir=str(out_path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
        os.replace(tmp_name, out_path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _cli_trace_python(argv: list[str]) -> int:
    """Internal runner: ``--trace-py[-code|-mod] <out.json> <repo_root> -- <target> [args...]``."""
    if len(argv) < 5 or argv[0] not in {"--trace-py", "--trace-py-code", "--trace-py-mod"}:
        sys.stderr.write("Usage: python -m whole_body_compute.local.sbfl --trace-py <out.json> <repo_root> -- <script.py> [args...]\n")
        return 2

    mode_flag = argv[0]
    out_path = Path(argv[1])
    repo_root = Path(argv[2]).resolve()
    try:
        sep_idx = argv.index("--", 3)
    except ValueError:
        sys.stderr.write("Missing '--' separator\n")
        return 2
    target_args = argv[sep_idx + 1 :]
    if not target_args:
        sys.stderr.write("Missing target script/module\n")
        return 2

    tracer = _LineTracer(repo_root)
    exit_code = 0
    error_text = ""

    tracer.start()
    try:
        if mode_flag == "--trace-py":
            script_arg = target_args[0]
            script_path = Path(script_arg)
            if not script_path.is_absolute():
                script_path = (repo_root / script_path).resolve()
            sys.argv = [str(script_path), *target_args[1:]]
            script_dir = str(script_path.parent)
            if script_dir not in sys.path:
                sys.path.insert(0, script_dir)
            runpy.run_path(str(script_path), run_name="__main__")
        elif mode_flag == "--trace-py-mod":
            mod_name = target_args[0]
            sys.argv = [mod_name, *target_args[1:]]
            runpy.run_module(mod_name, run_name="__main__", alter_sys=True)
        else:
            code_str = target_args[0]
            sys.argv = ["-c", *target_args[1:]]
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".py", prefix="wbc_sbfl_inline_", delete=True, encoding="utf-8"
            ) as tmp_py:
                tmp_py.write(code_str)
                tmp_py.flush()
                runpy.run_path(tmp_py.name, run_name="__main__")
    except SystemExit as exc:
        code = exc.code
        if code is None:
            exit_code = 0
        elif isinstance(code, int):
            exit_code = code
        else:
            exit_code = 1
            error_text = str(code)[:240]
    except Exception as exc:  # noqa: BLE001
        exit_code = 1
        tb_lines = traceback.format_exception_only(type(exc), exc)
        error_text = ("".join(tb_lines).strip())[:240]
        traceback.print_exc()
    finally:
        files = tracer.stop()
        _write_json_atomic(
            out_path,
            {"files": files, "returns": tracer.get_returns(), "error": error_text},
        )

    return exit_code


def count_pytest_failures(raw_output: str) -> int:
    """Estimate pytest failure count from stdout/stderr; returns 0 if no failure signal."""
    if not raw_output:
        return 0
    m = re.search(r"\b(\d+)\s+failed\b", raw_output)
    if m:
        return int(m.group(1))
    failed_lines = re.findall(r"(?m)^FAILED\s+", raw_output)
    if failed_lines:
        return len(failed_lines)
    if "AssertionError" in raw_output or re.search(r"Command exited with code [1-9]", raw_output):
        return 1
    return 0


def _format_suspect_ast_slice(root: Path, s: SBFLSuspect, max_lines: int = 12) -> str:
    header = f"#{s.rank} `{s.file_path}:{s.start_line}-{s.end_line}` ({s.symbol_name}, ochiai={s.ochiai:.2f})"
    fpath = root / s.file_path
    if not fpath.is_file():
        return header
    try:
        all_lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return header
    start_idx = max(0, int(s.start_line) - 1)
    end_idx = min(len(all_lines), int(s.end_line), start_idx + max_lines)
    if end_idx <= start_idx:
        return header
    snippet = "\n".join(f"  {i + 1}: {all_lines[i]}" for i in range(start_idx, end_idx))
    if end_idx < min(len(all_lines), int(s.end_line)):
        snippet += f"\n  ... (+{min(len(all_lines), int(s.end_line)) - end_idx} more lines)"
    return f"{header}\n{snippet}"


def _extract_pytest_subcmd(cmd: str, root: Path) -> str:
    """Extract the pytest segment from a compound shell command (e.g. `(echo hi && uv run pytest ...)`)."""
    raw = str(cmd or "").strip()
    if len(raw) >= 2 and raw.startswith("(") and raw.endswith(")"):
        raw = raw[1:-1].strip()
    for seg in re.split(r"\s*(?:&&|\|\||;)\s*", raw):
        cand = seg.strip().lstrip("(").rstrip(")").strip()
        if not cand:
            continue
        raw_toks = _split_cmd(cand)
        _, toks = _strip_env_and_uv(raw_toks)
        if _detect_mode_kind(toks, root) == "pytest":
            return cand
    return cmd


def _rewrite_uv_pytest_to_direct(tokens: list[str], root: Path) -> str | None:
    """Rewrite `uv run pytest ...` to `.venv/bin/python -m pytest -o addopts=\"\" ...` for fast inline SBFL."""
    if not tokens:
        return None
    venv_py = root / ".venv" / "bin" / "python"
    py_exe = str(venv_py) if venv_py.is_file() else sys.executable
    if tokens[0] == "pytest":
        rest = tokens[1:]
    elif len(tokens) >= 3 and Path(tokens[0]).name.startswith("python") and tokens[1] == "-m" and tokens[2] == "pytest":
        rest = tokens[3:]
    else:
        return None
    has_addopts = any(tok.startswith("addopts=") or tok == "addopts" for tok in rest)
    extra = [] if has_addopts else ["-o", "addopts="]
    return " ".join(shlex.quote(x) for x in [py_exe, "-m", "pytest", *extra, *rest])


def run_inline_sbfl_for_pytest_failure(
    cmd: str,
    raw_output: str,
    *,
    repo_root: str | Path | None = None,
    budget_ms: float = 6000.0,
    top_k: int = 3,
) -> dict[str, Any] | None:
    """Run inline SBFL within `budget_ms` on <=5 pytest failures and format top-k AST slices."""
    failures = count_pytest_failures(raw_output)
    if failures <= 0 or failures > 5:
        return None
    root = Path(repo_root or Path.cwd()).resolve()
    subcmd = _extract_pytest_subcmd(cmd, root)
    raw_tokens = _split_cmd(subcmd)
    _, tokens = _strip_env_and_uv(raw_tokens)
    if _detect_mode_kind(tokens, root) != "pytest":
        return None
    direct_cmd = _rewrite_uv_pytest_to_direct(tokens, root) or subcmd

    t0 = time.perf_counter()
    report = run_sbfl(
        direct_cmd,
        repo_root=root,
        top_k=max(1, top_k),
        max_passing=2,
        timeout_sec=max(0.1, float(budget_ms) / 1000.0),
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if not report.suspects:
        return {
            "block": "",
            "suspects_count": 0,
            "elapsed_ms": elapsed_ms,
            "slice_specs": [],
            "skipped_reason": "timeout_or_no_suspects",
        }

    top_suspects = report.suspects[: max(1, top_k)]
    slices_text = "\n".join(_format_suspect_ast_slice(root, s) for s in top_suspects)
    block = (
        f"[WBC Inline SBFL — Top-{len(top_suspects)} Suspicious AST Slices "
        f"({elapsed_ms:.0f}ms, $0.00)]:\n{slices_text}"
    )
    return {
        "block": block,
        "suspects_count": len(top_suspects),
        "elapsed_ms": elapsed_ms,
        "slice_specs": [s.slice_spec for s in top_suspects],
    }


if __name__ == "__main__":
    raise SystemExit(_cli_trace_python(sys.argv[1:]))
