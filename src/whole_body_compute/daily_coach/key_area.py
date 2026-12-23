"""Deterministic $0.00 blast-radius / key-area detector for Daily Active Coach."""

from __future__ import annotations

import ast
import contextlib
import json
import os
import re
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from whole_body_compute.core.env import wbc_data_dir, wbc_env, wbc_is_testing

_KEY_AREA_PATH_RE = re.compile(
    r"(?:^|/)(?:auth|billing|payment|security|migration|schema|config|"
    r"proxy|server|core|deploy|secret|license)(?:/|_|\.|$)",
    re.IGNORECASE,
)
_FIX_REVERT_RE = re.compile(r"\b(?:fix|revert)\b", re.IGNORECASE)

_GIT_LOG_TTL_SEC = 300.0
_AST_FANIN_TTL_SEC = 120.0
_KEY_AREA_THRESHOLD = 0.50
_SKIP_DIRS = frozenset(
    {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", "dist", "build"}
)

_CACHE_LOCK = threading.Lock()
_GIT_LOG_CACHE: dict[str, tuple[int, float, dict[str, int]]] = {}
_AST_FANIN_CACHE: dict[str, tuple[tuple[int, int], float, dict[str, int]]] = {}
# path -> (mtime_ns, size, list of ("import", 0, [names]) or ("from", level, module, [names]))
_FILE_IMPORTS_CACHE: dict[str, tuple[int, int, list[tuple[Any, ...]]]] = {}


def _extract_file_imports(tree: ast.AST) -> list[tuple[Any, ...]]:
    """Collect Import/ImportFrom specs by traversing only statement containers (skips expressions)."""
    specs: list[tuple[Any, ...]] = []
    stack: list[ast.AST] = [tree]
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Import):
            specs.append(("import", [alias.name for alias in node.names]))
        elif isinstance(node, ast.ImportFrom):
            specs.append(("from", int(node.level or 0), node.module or "", [alias.name for alias in node.names]))
        else:
            for attr in ("body", "orelse", "finalbody", "handlers", "cases"):
                children = getattr(node, attr, None)
                if children:
                    stack.extend(children)
    return specs


def resolve_coach_data_dir(data_dir: str | Path | None = None) -> Path:
    """Resolve coach persistence directory, isolating tests into a temp directory."""
    if data_dir is not None:
        return Path(data_dir).expanduser()
    if wbc_env("WBC_DATA_DIR", strip=True) or wbc_env("WBC_HOME", strip=True):
        return wbc_data_dir()
    if wbc_is_testing(include_pytest=True):
        return Path(tempfile.gettempdir()) / "wbc_test_daily_coach"
    return wbc_data_dir()


def _resolve_overrides_path(
    *,
    data_dir: str | Path | None = None,
    overrides_path: str | Path | None = None,
) -> Path:
    if overrides_path is not None:
        return Path(overrides_path).expanduser()
    return resolve_coach_data_dir(data_dir) / "coach_overrides.json"


def normalize_repo_path(
    file_path: str | Path,
    workspace_root: str | Path | None = None,
) -> str:
    """Normalize a file path to a clean repo-relative POSIX string."""
    raw = str(file_path or "").strip()
    if not raw:
        return ""
    ws = Path(workspace_root).expanduser().resolve() if workspace_root else Path.cwd().resolve()
    p = Path(raw).expanduser()
    if p.is_absolute():
        with contextlib.suppress(OSError, ValueError):
            p = p.resolve().relative_to(ws)
    norm = p.as_posix()
    while norm.startswith("./"):
        norm = norm[2:]
    return norm


def load_coach_overrides(
    *,
    data_dir: str | Path | None = None,
    overrides_path: str | Path | None = None,
) -> dict[str, list[str]]:
    """Load `not_key_area`, `force_key_area`, and `ignore_split` manual path overrides."""
    path = _resolve_overrides_path(data_dir=data_dir, overrides_path=overrides_path)
    empty: dict[str, list[str]] = {"not_key_area": [], "force_key_area": [], "ignore_split": []}
    if path.is_symlink() or not path.is_file():
        return empty
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return empty
    if not isinstance(loaded, dict):
        return empty
    out = dict(empty)
    for key in ("not_key_area", "force_key_area", "ignore_split"):
        vals = loaded.get(key)
        if isinstance(vals, list):
            out[key] = [
                normalize_repo_path(str(item))
                for item in vals
                if isinstance(item, str) and item.strip()
            ]
    return out


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    replaced = False
    try:
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
        replaced = True
    finally:
        if not replaced:
            with contextlib.suppress(OSError):
                tmp.unlink()


def set_key_area_override(
    file_path: str | Path,
    kind: str = "not_key_area",
    *,
    workspace_root: str | Path | None = None,
    data_dir: str | Path | None = None,
    overrides_path: str | Path | None = None,
) -> dict[str, list[str]]:
    """Persist a normalized path override (`not_key_area`, `force_key_area`, `ignore_split`, `clear_ignore_split`, or `clear`)."""
    norm = normalize_repo_path(file_path, workspace_root=workspace_root)
    path = _resolve_overrides_path(data_dir=data_dir, overrides_path=overrides_path)
    data = load_coach_overrides(data_dir=data_dir, overrides_path=path)
    if not norm:
        return data
    if kind in ("ignore_split", "clear_ignore_split"):
        data["ignore_split"] = [p for p in data["ignore_split"] if p != norm]
        if kind == "ignore_split":
            data["ignore_split"].append(norm)
    else:
        data["not_key_area"] = [p for p in data["not_key_area"] if p != norm]
        data["force_key_area"] = [p for p in data["force_key_area"] if p != norm]
        if kind in ("not_key_area", "force_key_area"):
            data[kind].append(norm)
        elif kind == "clear":
            data["ignore_split"] = [p for p in data["ignore_split"] if p != norm]
    _atomic_write_json(path, data)
    return data


def _parse_git_log_hotspots(stdout: str) -> dict[str, int]:
    """Weight files touched in multi-file (`>=4` files) or `fix`/`revert` commits."""
    scores: dict[str, int] = {}
    blocks = stdout.strip().split("\n\n") if stdout.strip() else []
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        subject, files = lines[0], lines[1:]
        is_multi = len(files) >= 4
        is_fix = bool(_FIX_REVERT_RE.search(subject))
        if not (is_multi or is_fix):
            continue
        weight = 2 if (is_multi and is_fix) else 1
        for raw_f in files:
            norm_f = raw_f.replace("\\", "/").lstrip("./")
            if norm_f:
                scores[norm_f] = scores.get(norm_f, 0) + weight
    return scores


def _is_unsafe_walk_root(ws_root: Path) -> bool:
    """Return True for broad non-repo roots (`/`, `/Users`, `$HOME`) that must never be walked."""
    try:
        resolved = ws_root.expanduser().resolve()
    except OSError:
        return True
    if resolved == resolved.parent:
        return True
    try:
        home = Path.home().expanduser().resolve()
    except (OSError, RuntimeError):
        return False
    return resolved == home or resolved == home.parent


def _get_git_hotspot_counts(ws_root: Path, *, now_ts: float | None = None) -> dict[str, int]:
    if _is_unsafe_walk_root(ws_root):
        return {}
    now = float(now_ts if now_ts is not None else time.time())
    head_path = ws_root / ".git" / "HEAD"
    try:
        head_mtime_ns = head_path.stat().st_mtime_ns
    except OSError:
        head_mtime_ns = 0
    key = str(ws_root)
    with _CACHE_LOCK:
        cached = _GIT_LOG_CACHE.get(key)
        if cached is not None and cached[0] == head_mtime_ns and (now - cached[1]) < _GIT_LOG_TTL_SEC:
            return cached[2]

    counts: dict[str, int] = {}
    ok = False
    try:
        proc = subprocess.run(
            ["git", "log", "-n", "100", "--pretty=format:%s", "--name-only"],
            cwd=str(ws_root),
            capture_output=True,
            text=True,
            timeout=1.5,
            check=False,
        )
        if proc.returncode == 0:
            ok = True
            if proc.stdout:
                counts = _parse_git_log_hotspots(proc.stdout)
    except (OSError, subprocess.SubprocessError):
        counts = {}

    if ok:
        with _CACHE_LOCK:
            _GIT_LOG_CACHE[key] = (head_mtime_ns, now, counts)
    return counts


def _build_module_index(ws_root: Path) -> tuple[list[tuple[Path, str, str]], dict[str, str]]:
    """Index Python files under `src/` (or repo root) and map dotted module names to repo paths."""
    if _is_unsafe_walk_root(ws_root):
        return [], {}
    scan_root = (ws_root / "src") if (ws_root / "src").is_dir() else ws_root
    files: list[tuple[Path, str, str]] = []
    mod_to_repo: dict[str, str] = {}

    for dirpath, dirnames, filenames in os.walk(scan_root, followlinks=False):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS and not os.path.islink(os.path.join(dirpath, d))]
        for fn in filenames:
            if not fn.endswith(".py"):
                continue
            full_p = Path(dirpath) / fn
            if full_p.is_symlink():
                continue
            repo_rel = full_p.relative_to(ws_root).as_posix()
            mod_rel = full_p.relative_to(scan_root).with_suffix("")
            parts = list(mod_rel.parts)
            if parts and parts[-1] == "__init__":
                parts = parts[:-1]
            mod_name = ".".join(parts)
            files.append((full_p, repo_rel, mod_name))
            if mod_name:
                mod_to_repo[mod_name] = repo_rel
    return files, mod_to_repo


def _scan_py_fingerprint(scan_root: Path) -> tuple[int, int]:
    """Return `(file_count, max_mtime_ns)` across Python files for fast cache validation."""
    if _is_unsafe_walk_root(scan_root):
        return (0, 0)
    count = 0
    max_mtime = 0
    stack = [str(scan_root)]
    while stack:
        cur_dir = stack.pop()
        try:
            with os.scandir(cur_dir) as it:
                for entry in it:
                    name = entry.name
                    if entry.is_symlink():
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        if name not in _SKIP_DIRS:
                            stack.append(entry.path)
                    elif name.endswith(".py"):
                        try:
                            st = entry.stat(follow_symlinks=False)
                        except OSError:
                            continue
                        count += 1
                        max_mtime = max(max_mtime, st.st_mtime_ns)
        except OSError:
            continue
    return (count, max_mtime)


_DISK_FANIN_LOADED: set[str] = set()


def _fanin_disk_cache_path() -> Path:
    return (wbc_data_dir() / "coach_ast_imports_cache.json")


def _load_disk_imports_cache() -> None:
    if wbc_is_testing() or "v1" in _DISK_FANIN_LOADED:
        return
    with _CACHE_LOCK:
        if "v1" in _DISK_FANIN_LOADED:
            return
        _DISK_FANIN_LOADED.add("v1")
        path = _fanin_disk_cache_path()
        try:
            if not path.is_file():
                return
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return
            for p_key, entry in raw.items():
                if (
                    isinstance(entry, list)
                    and len(entry) == 3
                    and isinstance(entry[0], int)
                    and isinstance(entry[1], int)
                    and isinstance(entry[2], list)
                ):
                    specs = [tuple(item) for item in entry[2] if isinstance(item, list)]
                    _FILE_IMPORTS_CACHE.setdefault(str(p_key), (entry[0], entry[1], specs))
        except (OSError, ValueError, TypeError):
            return


def _save_disk_imports_cache() -> None:
    if wbc_is_testing():
        return
    try:
        with _CACHE_LOCK:
            serializable = {
                k: [v[0], v[1], [list(s) for s in v[2]]]
                for k, v in list(_FILE_IMPORTS_CACHE.items())[-1200:]
            }
        _atomic_write_json(_fanin_disk_cache_path(), serializable)
    except OSError:
        return


def _get_ast_fan_in_counts(ws_root: Path, *, now_ts: float | None = None) -> dict[str, int]:
    if _is_unsafe_walk_root(ws_root):
        return {}
    now = float(now_ts if now_ts is not None else time.time())
    key = str(ws_root)
    use_fast_ttl = not wbc_is_testing()
    with _CACHE_LOCK:
        cached = _AST_FANIN_CACHE.get(key)
        if use_fast_ttl and cached is not None and 0.0 <= (now - cached[1]) < 5.0:
            return cached[2]
    scan_root = (ws_root / "src") if (ws_root / "src").is_dir() else ws_root
    fp_sig = _scan_py_fingerprint(scan_root)
    with _CACHE_LOCK:
        cached = _AST_FANIN_CACHE.get(key)
        if cached is not None and cached[0] == fp_sig and (now - cached[1]) < _AST_FANIN_TTL_SEC:
            return cached[2]

    _load_disk_imports_cache()
    files, mod_to_repo = _build_module_index(ws_root)
    importers: dict[str, set[str]] = {}
    cache_dirty = False

    for full_p, repo_rel, mod_name in files:
        try:
            st = full_p.lstat()
        except OSError:
            continue
        p_key = str(full_p)
        sig = (st.st_mtime_ns, st.st_size)
        with _CACHE_LOCK:
            file_cached = _FILE_IMPORTS_CACHE.get(p_key)
        if file_cached is not None and file_cached[0] == sig[0] and file_cached[1] == sig[1]:
            specs = file_cached[2]
        else:
            try:
                src = full_p.read_text(encoding="utf-8", errors="replace")
                tree = ast.parse(src, filename=p_key)
                specs = _extract_file_imports(tree)
            except (OSError, SyntaxError):
                continue
            with _CACHE_LOCK:
                _FILE_IMPORTS_CACHE[p_key] = (sig[0], sig[1], specs)
            cache_dirty = True

        pkg_parts = mod_name.split(".")[:-1] if full_p.name != "__init__.py" else (mod_name.split(".") if mod_name else [])
        targets: set[str] = set()
        for spec in specs:
            if spec[0] == "import":
                for name in spec[1]:
                    tgt = mod_to_repo.get(name)
                    if tgt:
                        targets.add(tgt)
            else:
                _, level, mod_raw, names = spec
                if level > 0:
                    up = level - 1
                    base = pkg_parts[: len(pkg_parts) - up] if up <= len(pkg_parts) else []
                    mod_str = ".".join([*base, *(mod_raw.split(".") if mod_raw else [])])
                else:
                    mod_str = mod_raw
                if mod_str and mod_str in mod_to_repo:
                    targets.add(mod_to_repo[mod_str])
                for name in names:
                    sub = f"{mod_str}.{name}" if mod_str else name
                    if sub in mod_to_repo:
                        targets.add(mod_to_repo[sub])

        for tgt in targets:
            if tgt != repo_rel:
                importers.setdefault(tgt, set()).add(repo_rel)

    fan_in = {tgt: len(srcs) for tgt, srcs in importers.items()}
    with _CACHE_LOCK:
        _AST_FANIN_CACHE[key] = (fp_sig, now, fan_in)
    if cache_dirty:
        _save_disk_imports_cache()
    return fan_in


def evaluate_key_area(
    file_path: str | Path,
    *,
    workspace_root: str | Path | None = None,
    no_test_run: bool = False,
    data_dir: str | Path | None = None,
    overrides_path: str | Path | None = None,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Evaluate blast-radius risk (`score >= 0.50` -> key area) with override precedence."""
    ws_root = Path(workspace_root).expanduser().resolve() if workspace_root else Path.cwd().resolve()
    norm = normalize_repo_path(file_path, workspace_root=ws_root)
    overrides = load_coach_overrides(data_dir=data_dir, overrides_path=overrides_path)

    if norm and norm in overrides["not_key_area"]:
        return {
            "path": norm,
            "is_key_area": False,
            "score": 0.0,
            "override": "not_key_area",
            "signals": {
                "path_convention": False,
                "git_hotspot": False,
                "git_hits": 0,
                "ast_fan_in": 0,
                "no_test_run": bool(no_test_run),
            },
            "reasons": ["Manual override: marked not a key area"],
        }

    if norm and norm in overrides["force_key_area"]:
        return {
            "path": norm,
            "is_key_area": True,
            "score": 1.0,
            "override": "force_key_area",
            "signals": {
                "path_convention": bool(_KEY_AREA_PATH_RE.search(norm)),
                "git_hotspot": False,
                "git_hits": 0,
                "ast_fan_in": 0,
                "no_test_run": bool(no_test_run),
            },
            "reasons": ["Manual override: forced key area"],
        }

    score = 0.0
    reasons: list[str] = []

    path_hit = bool(norm and _KEY_AREA_PATH_RE.search(norm))
    if path_hit:
        score += 0.50
        reasons.append("Critical path convention match (+0.50)")

    git_counts = _get_git_hotspot_counts(ws_root, now_ts=now_ts) if norm else {}
    git_hits = int(git_counts.get(norm, 0))
    git_hotspot = git_hits >= 4
    if git_hotspot:
        score += 0.25
        reasons.append(f"High git blast radius ({git_hits} weighted touches, +0.25)")

    fan_in_counts = _get_ast_fan_in_counts(ws_root, now_ts=now_ts) if norm.endswith(".py") else {}
    ast_fan_in = int(fan_in_counts.get(norm, 0))
    if ast_fan_in >= 5:
        score += 0.25
        reasons.append(f"High import fan-in ({ast_fan_in} internal importers, +0.25)")

    if no_test_run:
        score += 0.15
        reasons.append("Edited without a subsequent passing test (+0.15)")

    clamped = round(min(1.0, score), 3)
    return {
        "path": norm,
        "is_key_area": clamped >= _KEY_AREA_THRESHOLD,
        "score": clamped,
        "override": None,
        "signals": {
            "path_convention": path_hit,
            "git_hotspot": git_hotspot,
            "git_hits": git_hits,
            "ast_fan_in": ast_fan_in,
            "no_test_run": bool(no_test_run),
        },
        "reasons": reasons,
    }
