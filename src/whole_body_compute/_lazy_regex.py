"""Zero-overhead lazy regex proxy to defer module-level `re.compile()` off import hot paths."""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any


class LazyPattern:
    """
    Drop-in lazy proxy for `re.Pattern[str]`.

    Defers `re.compile()` until the first regex method or attribute access, then
    rebinds instance bound methods (`search`, `match`, `fullmatch`, `sub`, `subn`,
    `findall`, `finditer`, `split`) directly onto `self.__dict__` so subsequent calls
    dispatch straight to CPython's C SRE methods with zero wrapper indirection.
    """

    def __init__(self, pattern: str, flags: int = 0) -> None:
        self._raw_pattern = pattern
        self._raw_flags = flags
        self._compiled: re.Pattern[str] | None = None

    def _ensure_compiled(self) -> re.Pattern[str]:
        comp = self._compiled
        if comp is None:
            comp = re.compile(self._raw_pattern, self._raw_flags)
            self._compiled = comp
            self.__dict__["search"] = comp.search
            self.__dict__["match"] = comp.match
            self.__dict__["fullmatch"] = comp.fullmatch
            self.__dict__["sub"] = comp.sub
            self.__dict__["subn"] = comp.subn
            self.__dict__["findall"] = comp.findall
            self.__dict__["finditer"] = comp.finditer
            self.__dict__["split"] = comp.split
        return comp

    @property
    def is_compiled(self) -> bool:
        """Return True if the underlying `re.Pattern` has been materialized."""
        return self._compiled is not None

    @property
    def pattern(self) -> str:
        return self._raw_pattern

    @property
    def flags(self) -> int:
        return self._ensure_compiled().flags

    @property
    def groups(self) -> int:
        return self._ensure_compiled().groups

    @property
    def groupindex(self) -> Any:
        return self._ensure_compiled().groupindex

    def search(self, string: str, pos: int = 0, endpos: int | None = None) -> re.Match[str] | None:
        comp = self._ensure_compiled()
        return comp.search(string, pos) if endpos is None else comp.search(string, pos, endpos)

    def match(self, string: str, pos: int = 0, endpos: int | None = None) -> re.Match[str] | None:
        comp = self._ensure_compiled()
        return comp.match(string, pos) if endpos is None else comp.match(string, pos, endpos)

    def fullmatch(self, string: str, pos: int = 0, endpos: int | None = None) -> re.Match[str] | None:
        comp = self._ensure_compiled()
        return comp.fullmatch(string, pos) if endpos is None else comp.fullmatch(string, pos, endpos)

    def sub(self, repl: Any, string: str, count: int = 0) -> str:
        return self._ensure_compiled().sub(repl, string, count)

    def subn(self, repl: Any, string: str, count: int = 0) -> tuple[str, int]:
        return self._ensure_compiled().subn(repl, string, count)

    def findall(self, string: str, pos: int = 0, endpos: int | None = None) -> list[Any]:
        comp = self._ensure_compiled()
        return comp.findall(string, pos) if endpos is None else comp.findall(string, pos, endpos)

    def finditer(self, string: str, pos: int = 0, endpos: int | None = None) -> Iterator[re.Match[str]]:
        comp = self._ensure_compiled()
        return comp.finditer(string, pos) if endpos is None else comp.finditer(string, pos, endpos)

    def split(self, string: str, maxsplit: int = 0) -> list[Any]:
        return self._ensure_compiled().split(string, maxsplit)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._ensure_compiled(), name)

    def __repr__(self) -> str:
        state = "compiled" if self._compiled is not None else "deferred"
        return f"LazyPattern({self._raw_pattern!r}, flags={self._raw_flags!r}, state={state})"


def lazy_compile(pattern: str, flags: int = 0) -> re.Pattern[str]:
    """Return a `LazyPattern` typed as `re.Pattern[str]` for drop-in module-level constants."""
    return LazyPattern(pattern, flags)  # type: ignore[return-value]
