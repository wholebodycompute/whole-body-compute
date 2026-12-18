"""Lightweight pytest spectrum collector for WBC Spectrum Scout (SBFL).

Enabled when ``-p whole_body_compute.local.sbfl_pytest_plugin`` is passed and
``WBC_SBFL_OUT`` is set to a target JSON file path. Uses Python 3.12+
``sys.monitoring`` (``PY_START | LINE``) with automatic fallback to
``sys.settrace`` when unavailable or when tool IDs 4 and 3 are occupied.
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

try:
    import pytest
except ImportError:  # pragma: no cover - allow importing _LineTracer in non-pytest venvs (e.g. Django)
    pytest = None  # type: ignore[assignment]


def _hookimpl(**kwargs: Any) -> Any:
    if pytest is not None:
        return pytest.hookimpl(**kwargs)
    return lambda fn: fn

from whole_body_compute.local.trace_parser import is_user_project_path

_CANDIDATE_TOOL_IDS = (4, 3)


def _resolve_repo_root(raw_root: str | None) -> Path | None:
    if not raw_root:
        return None
    try:
        return Path(raw_root).resolve()
    except OSError:
        return None


def _compact_error_text(longreprtext: str, limit: int = 240) -> str:
    """Condense pytest failure output to a single-line summary <= ``limit`` chars."""
    text = (longreprtext or "").strip()
    if not text:
        return ""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    e_lines = [ln[2:].strip() for ln in lines if ln.startswith(("E   ", "E\t"))]
    if e_lines:
        summary = " | ".join(e_lines[-2:])
    else:
        summary = lines[-1]
    if len(summary) <= limit:
        return summary
    return summary[: limit - 3] + "..."


_MAX_RETURN_SAMPLES = 6


def _summarize_return_value(val: Any) -> str:
    """Return a side-effect-free ``shape|exact`` signature for ``val``.

    Only inspects exact built-in types (``type(val) is ...``) so custom
    ``__repr__``/``__len__``/lazy properties are never invoked.
    """
    if val is None:
        return "None|None"
    t = type(val)
    if t is bool:
        tag = "bool:True" if val else "bool:False"
        return f"{tag}|{tag}"
    if t is int:
        shape = "int:zero" if val == 0 else ("int:neg" if val < 0 else "int:pos")
        exact = f"int:{val}" if abs(val) <= 10000 else "int:large"
        return f"{shape}|{exact}"
    if t is float:
        if math.isnan(val):
            return "float:nan|float:nan"
        if math.isinf(val):
            tag = "float:inf" if val > 0 else "float:-inf"
            return f"{tag}|{tag}"
        shape = "float:zero" if val == 0.0 else ("float:neg" if val < 0.0 else "float:pos")
        return f"{shape}|float:{val:.4g}"
    if t is str:
        n = len(val)
        shape = "str:empty" if n == 0 else "str:nonempty"
        return f"{shape}|str:{n}:{val[:20]!r}"
    if t is bytes:
        n = len(val)
        shape = "bytes:empty" if n == 0 else "bytes:nonempty"
        return f"{shape}|bytes:{n}"
    if t in (list, tuple, set, frozenset):
        n = len(val)
        tname = t.__name__
        shape = f"{tname}:empty" if n == 0 else f"{tname}:nonempty"
        return f"{shape}|{tname}:len={n}"
    if t is dict:
        n = len(val)
        shape = "dict:empty" if n == 0 else "dict:nonempty"
        if 0 < n <= 4 and all(type(k) is str for k in val):
            keys_str = ",".join(sorted(val.keys()))[:32]
            return f"{shape}|dict:len={n}:keys={keys_str}"
        return f"{shape}|dict:len={n}"
    tname = t.__name__
    return f"obj:{tname}|obj:{tname}"


class _LineTracer:
    """Zero-dependency per-invocation line + return-value tracer (sys.monitoring -> sys.settrace)."""

    def __init__(self, repo_root: Path | None) -> None:
        self.repo_root = repo_root
        self._path_cache: dict[str, str | None] = {}
        self.files: dict[str, set[int]] = {}
        self.returns: dict[str, dict[int, list[str]]] = {}
        self._tool_id: int | None = None
        self._prev_trace: Any = None
        self._prev_threading_trace: Any = None
        self._using_settrace = False

    def resolve_path(self, filename: str) -> str | None:
        cached = self._path_cache.get(filename)
        if filename in self._path_cache:
            return cached

        if not filename or filename.startswith("<"):
            self._path_cache[filename] = None
            return None

        try:
            resolved = Path(filename).resolve()
        except OSError:
            self._path_cache[filename] = None
            return None

        resolved_str = str(resolved)
        if not is_user_project_path(resolved_str):
            self._path_cache[filename] = None
            return None

        if self.repo_root is not None:
            try:
                rel = resolved.relative_to(self.repo_root).as_posix()
            except ValueError:
                self._path_cache[filename] = None
                return None
            self._path_cache[filename] = rel
            return rel

        self._path_cache[filename] = resolved_str
        return resolved_str

    def record_line(self, filename: str, lineno: int) -> bool:
        rel_or_abs = self.resolve_path(filename)
        if rel_or_abs is None:
            return False
        if lineno > 0:
            bucket = self.files.get(rel_or_abs)
            if bucket is None:
                bucket = self.files.setdefault(rel_or_abs, set())
            bucket.add(lineno)
        return True

    def record_return(self, filename: str, firstlineno: int, retval: Any) -> bool:
        rel_or_abs = self.resolve_path(filename)
        if rel_or_abs is None:
            return False
        if firstlineno <= 0:
            return True
        f_bucket = self.returns.get(rel_or_abs)
        if f_bucket is None:
            f_bucket = {}
            self.returns[rel_or_abs] = f_bucket
        samples = f_bucket.get(firstlineno)
        if samples is None:
            samples = []
            f_bucket[firstlineno] = samples
        elif len(samples) >= _MAX_RETURN_SAMPLES:
            return True
        sig = _summarize_return_value(retval)
        if sig not in samples:
            samples.append(sig)
        return True

    def get_returns(self) -> dict[str, dict[str, list[str]]]:
        return {
            fp: {str(ln): list(sigs) for ln, sigs in ln_map.items() if sigs}
            for fp, ln_map in self.returns.items()
            if ln_map
        }

    def start(self) -> None:
        mon = getattr(sys, "monitoring", None)
        if mon is not None and hasattr(mon, "use_tool_id"):
            selected_tid: int | None = None
            for tid in _CANDIDATE_TOOL_IDS:
                try:
                    mon.use_tool_id(tid, "wbc_sbfl")
                    selected_tid = tid
                    break
                except ValueError:
                    continue
            if selected_tid is not None:
                self._tool_id = selected_tid
                events = mon.events
                disable = mon.DISABLE
                resolve = self.resolve_path
                record = self.record_line
                record_ret = self.record_return

                def _on_py_start(code: Any, _offset: int) -> Any:
                    if resolve(code.co_filename) is None:
                        return disable
                    return None

                def _on_line(code: Any, line_number: int) -> Any:
                    if not record(code.co_filename, line_number):
                        return disable
                    return None

                def _on_py_return(code: Any, _offset: int, retval: Any) -> Any:
                    if not record_ret(code.co_filename, code.co_firstlineno, retval):
                        return disable
                    return None

                mon.register_callback(selected_tid, events.PY_START, _on_py_start)
                mon.register_callback(selected_tid, events.LINE, _on_line)
                mon.register_callback(selected_tid, events.PY_RETURN, _on_py_return)
                mon.set_events(selected_tid, events.PY_START | events.LINE | events.PY_RETURN)
                return

        self._using_settrace = True
        self._prev_trace = sys.gettrace()
        self._prev_threading_trace = threading.gettrace() if hasattr(threading, "gettrace") else None
        resolve = self.resolve_path
        record = self.record_line
        record_ret = self.record_return

        def _trace_fn(frame: Any, event: str, arg: Any) -> Any:
            if event == "call":
                if resolve(frame.f_code.co_filename) is None:
                    return None
                return _trace_fn
            if event == "line":
                record(frame.f_code.co_filename, frame.f_lineno)
            elif event == "return":
                record_ret(frame.f_code.co_filename, frame.f_code.co_firstlineno, arg)
            return _trace_fn

        sys.settrace(_trace_fn)
        threading.settrace(_trace_fn)

    def stop(self) -> dict[str, list[int]]:
        try:
            if self._tool_id is not None:
                mon = getattr(sys, "monitoring", None)
                if mon is not None:
                    tid = self._tool_id
                    try:
                        mon.set_events(tid, 0)
                    finally:
                        try:
                            mon.register_callback(tid, mon.events.PY_RETURN, None)
                            mon.register_callback(tid, mon.events.LINE, None)
                            mon.register_callback(tid, mon.events.PY_START, None)
                        finally:
                            mon.free_tool_id(tid)
                self._tool_id = None
            elif self._using_settrace:
                sys.settrace(self._prev_trace)
                threading.settrace(self._prev_threading_trace)
                self._prev_trace = None
                self._prev_threading_trace = None
                self._using_settrace = False
        except (RuntimeError, ValueError, OSError):
            self._tool_id = None
            self._using_settrace = False
        return {fp: sorted(lines) for fp, lines in self.files.items() if lines}


class _SBFLCollector:
    """Pytest plugin collecting per-test outcomes and executed line spectra."""

    def __init__(self, out_path: Path, repo_root: Path | None) -> None:
        self.out_path = out_path
        self.repo_root = repo_root
        self._tests: dict[str, dict[str, Any]] = {}

    def _entry(self, nodeid: str) -> dict[str, Any]:
        entry = self._tests.get(nodeid)
        if entry is None:
            entry = {"outcome": "passed", "files": {}, "error": ""}
            self._tests[nodeid] = entry
        return entry

    @_hookimpl(hookwrapper=True)
    def pytest_runtest_call(self, item: pytest.Item) -> Any:
        tracer = _LineTracer(self.repo_root)
        tracer.start()
        try:
            yield
        finally:
            files = tracer.stop()
            entry = self._entry(item.nodeid)
            entry["files"] = files
            entry["returns"] = tracer.get_returns()

    @_hookimpl(hookwrapper=True)
    def pytest_runtest_makereport(self, item: pytest.Item, call: pytest.CallInfo[Any]) -> Any:
        outcome = yield
        report = outcome.get_result()
        if report.when == "call":
            entry = self._entry(item.nodeid)
            if report.passed:
                entry["outcome"] = "passed"
                entry["error"] = ""
            elif report.skipped:
                entry["outcome"] = "skipped"
                entry["error"] = _compact_error_text(getattr(report, "longreprtext", ""))
            else:
                entry["outcome"] = "failed"
                entry["error"] = _compact_error_text(getattr(report, "longreprtext", ""))
        elif report.when == "setup" and report.failed:
            entry = self._entry(item.nodeid)
            entry["outcome"] = "failed"
            entry["error"] = _compact_error_text(getattr(report, "longreprtext", ""))

    def pytest_sessionfinish(self, session: pytest.Session, exitstatus: int) -> None:
        del session, exitstatus
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"tests": self._tests}
        fd, tmp_name = tempfile.mkstemp(
            prefix=".sbfl_", suffix=".json", dir=str(self.out_path.parent)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh)
            os.replace(tmp_name, self.out_path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise


def pytest_configure(config: pytest.Config) -> None:
    """Register the SBFL collector only when ``WBC_SBFL_OUT`` is configured."""
    out_raw = os.environ.get("WBC_SBFL_OUT", "").strip()
    if not out_raw:
        return
    repo_root = _resolve_repo_root(os.environ.get("WBC_SBFL_REPO_ROOT", "").strip() or None)
    collector = _SBFLCollector(Path(out_raw), repo_root)
    config.pluginmanager.register(collector, name="wbc_sbfl_collector")
