"""Hardened SQLite connection factory with WAL, busy_timeout, and FD-safe context exit."""

from __future__ import annotations

import contextlib
import os
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from types import TracebackType
from typing import Any

__all__ = [
    "ManagedSQLiteConnection",
    "connect_sqlite",
    "sqlite_session",
]


class ManagedSQLiteConnection(sqlite3.Connection):
    """`sqlite3.Connection` subclass that commits/rolls back AND closes on `with` exit."""

    _wbc_readonly: bool = False
    _wbc_close_on_exit: bool = True

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> bool:
        if not self._wbc_close_on_exit:
            return bool(super().__exit__(exc_type, exc_val, exc_tb))
        try:
            if not self._wbc_readonly:
                try:
                    iso = self.isolation_level
                except sqlite3.ProgrammingError:
                    return False
                if iso is not None:
                    return bool(super().__exit__(exc_type, exc_val, exc_tb))
            return False
        finally:
            self.close()


def _is_memory_target(raw: str, is_uri: bool) -> bool:
    if raw == ":memory:":
        return True
    if is_uri or raw.startswith("file:"):
        return raw.startswith("file::memory:") or "mode=memory" in raw
    return False


def connect_sqlite(
    path: Path | str,
    *,
    readonly: bool = False,
    busy_timeout_ms: int = 5000,
    row_factory: Any = None,
    check_same_thread: bool = True,
    isolation_level: str | None = "",
    foreign_keys: bool = True,
    immutable: bool = False,
    persistent: bool = False,
    uri: bool = False,
    detect_types: int = 0,
) -> sqlite3.Connection:
    """Open a SQLite connection with safe WAL/timeout defaults and context-exit closing."""
    raw_str = str(path)
    is_file_uri = isinstance(path, str) and (uri or raw_str.startswith("file:"))
    is_mem = isinstance(path, str) and _is_memory_target(raw_str, is_file_uri)
    timeout_s = max(0.01, busy_timeout_ms / 1000.0)
    busy_ms = max(0, int(busy_timeout_ms))
    db_path: Path | None = None

    if is_mem:
        target = raw_str
        use_uri = is_file_uri
        effective_ro = readonly or ("mode=ro" in raw_str if is_file_uri else False)
    elif is_file_uri:
        target = raw_str
        if readonly and "mode=ro" not in target:
            sep = "&" if "?" in target else "?"
            suffix = "mode=ro&immutable=1" if immutable else "mode=ro"
            target = f"{target}{sep}{suffix}"
        use_uri = True
        effective_ro = readonly or ("mode=ro" in target)
    elif readonly:
        resolved_uri = Path(path).expanduser().resolve().as_uri()
        suffix = "?mode=ro&immutable=1" if immutable else "?mode=ro"
        target = resolved_uri + suffix
        use_uri = True
        effective_ro = True
    else:
        db_path = Path(path).expanduser()
        if db_path.is_symlink():
            raise PermissionError(f"Refusing to open symlinked SQLite database: {db_path}")
        db_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        target = str(db_path)
        use_uri = False
        effective_ro = False

    conn = sqlite3.connect(
        target,
        timeout=timeout_s,
        detect_types=detect_types,
        isolation_level=isolation_level,
        check_same_thread=check_same_thread,
        factory=ManagedSQLiteConnection,
        uri=use_uri,
    )
    try:
        with contextlib.suppress(AttributeError):
            conn._wbc_readonly = effective_ro  # type: ignore[attr-defined]
            conn._wbc_close_on_exit = not persistent  # type: ignore[attr-defined]

        if effective_ro:
            with contextlib.suppress(sqlite3.OperationalError):
                conn.execute(f"PRAGMA busy_timeout={busy_ms};")
            with contextlib.suppress(sqlite3.OperationalError):
                conn.execute("PRAGMA query_only=ON;")
        else:
            if db_path is not None and os.name == "posix" and db_path.is_file() and not db_path.is_symlink():
                with contextlib.suppress(OSError):
                    os.chmod(db_path, 0o600)
            conn.execute(f"PRAGMA busy_timeout={busy_ms};")
            with contextlib.suppress(sqlite3.OperationalError):
                conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            fk_state = "ON" if foreign_keys else "OFF"
            conn.execute(f"PRAGMA foreign_keys={fk_state};")

        if row_factory is not None:
            conn.row_factory = row_factory
    except BaseException:
        conn.close()
        raise

    return conn


@contextlib.contextmanager
def sqlite_session(
    path: Path | str,
    *,
    readonly: bool = False,
    busy_timeout_ms: int = 5000,
    row_factory: Any = None,
    check_same_thread: bool = True,
    isolation_level: str | None = "",
    foreign_keys: bool = True,
    immutable: bool = False,
    uri: bool = False,
    detect_types: int = 0,
) -> Iterator[sqlite3.Connection]:
    """Scoped context manager opening a non-persistent SQLite connection and closing on exit."""
    conn = connect_sqlite(
        path,
        readonly=readonly,
        busy_timeout_ms=busy_timeout_ms,
        row_factory=row_factory,
        check_same_thread=check_same_thread,
        isolation_level=isolation_level,
        foreign_keys=foreign_keys,
        immutable=immutable,
        persistent=False,
        uri=uri,
        detect_types=detect_types,
    )
    try:
        with conn:
            yield conn
    finally:
        if not isinstance(conn, ManagedSQLiteConnection):
            conn.close()
