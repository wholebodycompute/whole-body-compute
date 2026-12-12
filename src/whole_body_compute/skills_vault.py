"""
Zero-Bloat FTS5 Skill Broker & Local Metal Runner (`ROADMAP 0.5`).

Stores dormant or on-demand `SKILL.md` packages in `~/.whole_body_compute/skills_vault/`,
indexes heading-scoped markdown sections into SQLite WAL + FTS5 for `<15ms` read-only
slicing, exposes a single deterministic `~80`-token router skill for Turn-0 prefix-cache
stability, and executes `local | slice | frontier` skills with `<=200`-token redacted
structured receipts.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import socket
import sqlite3
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from whole_body_compute.procedural_telemetry import get_wbc_data_dir
from whole_body_compute.redaction import redact_secrets
from whole_body_compute.skills_telemetry import estimate_prompt_entry_tokens

ROUTER_SKILL_NAME = "skills-vault"
VALID_EXECUTION_MODES = frozenset({"local", "slice", "frontier"})
DEFAULT_EXECUTION_MODE = "slice"
DEFAULT_MAX_RECEIPT_TOKENS = 200
LOCAL_METAL_PORT = 9379
LOCAL_METAL_DEFAULT_MODEL = "gemma4-2b"

_VALID_SKILL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_FTS_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "not",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "with",
    }
)


class SkillVaultError(Exception):
    """Base error for SkillsVault operations."""


class SkillVaultSecurityError(SkillVaultError, ValueError):
    """Raised on path-traversal or symlink-traversal violations."""


class SkillNotFoundError(SkillVaultError, FileNotFoundError):
    """Raised when a requested skill does not exist in the vault or source dirs."""


@dataclass(frozen=True)
class SkillFrontmatter:
    """Parsed `SKILL.md` YAML frontmatter metadata."""

    name: str
    description: str
    execution: str = DEFAULT_EXECUTION_MODE
    tags: tuple[str, ...] = ()
    raw_frontmatter: str = ""
    body: str = ""
    body_start_line: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "execution": self.execution,
            "tags": list(self.tags),
            "body_start_line": self.body_start_line,
        }


@dataclass(frozen=True)
class SkillSection:
    """A single heading-scoped section extracted from a `SKILL.md` file."""

    skill_name: str
    heading: str
    heading_level: int
    line_start: int
    line_end: int
    execution: str
    body: str
    token_estimate: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class VaultQueryMatch:
    """FTS5 match result for a heading-scoped skill section."""

    skill_name: str
    heading: str
    heading_level: int
    line_start: int
    line_end: int
    execution: str
    snippet: str
    content: str
    bm25_score: float
    token_estimate: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SkillRunReceipt:
    """Structured `<=200`-token execution/slice receipt returned by `run_skill`."""

    status: str
    skill_name: str
    execution_mode: str
    goal: str
    summary: str
    sections_used: list[str] = field(default_factory=list)
    tokens_returned: int = 0
    tokens_saved: int = 0
    executor_used: str = ""
    skill_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def get_skills_vault_dir() -> Path:
    """Resolve the SkillsVault root directory (`~/.whole_body_compute/skills_vault/`)."""
    env_dir = os.environ.get("WBC_SKILLS_VAULT_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    return get_wbc_data_dir() / "skills_vault"


def estimate_tokens(text: str) -> int:
    """Deterministic `~4 chars/token` estimator matching WBC telemetry conventions."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def render_router_skill_md() -> str:
    """
    Return the deterministic canonical `~80`-token router `SKILL.md`.

    Byte-identical across all runs regardless of how many skills are shelved
    so cloud prompt Turn-0 prefix caching never invalidates.
    """
    return (
        "---\n"
        f"name: {ROUTER_SKILL_NAME}\n"
        "description: On-demand FTS5 skill broker. Query shelved skills via "
        '`body skills vault query "<goal>"` or run via `body skills run <name> --goal "<goal>"`.\n'
        "execution: slice\n"
        "---\n"
        "# Skills Vault Router\n\n"
        "Retrieve only the matching section of any shelved skill:\n"
        '- `body skills vault query "<goal>"`\n'
        '- `body skills run <name> --goal "<goal>"`\n'
    )


def _chmod_safe(path: Path, mode: int) -> None:
    try:
        os.chmod(path, mode)
    except OSError:
        pass


def _ensure_dir_0700(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    _chmod_safe(path, 0o700)


def _ensure_file_0600(path: Path) -> None:
    if path.exists() and not path.is_symlink():
        _chmod_safe(path, 0o600)


def _validate_skill_name(skill_name: str) -> str:
    """Strictly validate a skill identifier to block path/symlink traversal."""
    if not isinstance(skill_name, str):
        raise SkillVaultSecurityError("Skill name must be a string.")
    cleaned = skill_name.strip()
    if not cleaned:
        raise SkillVaultSecurityError("Skill name cannot be empty.")
    if (
        "/" in cleaned
        or "\\" in cleaned
        or "\x00" in cleaned
        or ".." in cleaned
        or cleaned in {".", ".."}
        or cleaned.startswith(".")
        or not _VALID_SKILL_NAME_RE.match(cleaned)
    ):
        raise SkillVaultSecurityError(f"Unsafe or invalid skill name rejected: {skill_name!r}")
    return cleaned


_MACOS_SYSTEM_ROOT_SYMLINKS = frozenset({"/var", "/tmp", "/etc"})


def _find_symlink_in_chain(path: Path) -> Path | None:
    """Return the first symlink in `path` or its ancestors (ignoring macOS /var,/tmp,/etc root links)."""
    for candidate in (path, *path.parents):
        if (
            os.name == "posix"
            and sys.platform == "darwin"
            and str(candidate) in _MACOS_SYSTEM_ROOT_SYMLINKS
        ):
            continue
        if candidate.is_symlink():
            return candidate
    return None


def _atomic_write_bytes_0600(target_path: Path, data: bytes) -> None:
    """Atomically write bytes via same-dir `mkstemp` (`0o600`) + `os.replace` with cleanup on error."""
    sym = _find_symlink_in_chain(target_path)
    if sym is not None:
        raise SkillVaultSecurityError(f"Symlink rejected for atomic write ({target_path}): {sym}")
    _ensure_dir_0700(target_path.parent)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_path.name}.",
        suffix=".tmp",
        dir=str(target_path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        os.chmod(fd, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        if target_path.is_symlink():
            raise SkillVaultSecurityError(f"Symlink target rejected: {target_path}")
        os.replace(tmp_path, target_path)
        _ensure_file_0600(target_path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _validate_path_input(raw_path: str | Path, *, label: str = "path") -> Path:
    """Reject empty paths, null bytes, backslashes, parent-traversal, and symlinks in ancestor chain."""
    raw_str = str(raw_path)
    if not raw_str or "\x00" in raw_str or "\\" in raw_str:
        raise SkillVaultSecurityError(f"Invalid {label}: {raw_path!r}")
    p = Path(raw_str).expanduser()
    if ".." in p.parts:
        raise SkillVaultSecurityError(f"Path traversal ('..') rejected for {label}: {raw_path!r}")
    sym = _find_symlink_in_chain(p)
    if sym is not None:
        raise SkillVaultSecurityError(f"Symlink rejected at {label}: {sym}")
    return p


def _assert_skill_tree_safe(skill_dir: Path) -> Path:
    """
    Verify `skill_dir` is a real directory with zero symlinks or out-of-root escapes.
    """
    if skill_dir.is_symlink():
        raise SkillVaultSecurityError(f"Symlinked skill directory rejected: {skill_dir}")
    if not skill_dir.is_dir():
        raise SkillNotFoundError(f"Skill directory not found: {skill_dir}")

    resolved_root = skill_dir.resolve()
    for root, dirs, files in os.walk(skill_dir, followlinks=False):
        root_path = Path(root)
        for name in list(dirs) + list(files):
            entry = root_path / name
            if entry.is_symlink():
                raise SkillVaultSecurityError(f"Symlink inside skill directory rejected: {entry}")
            try:
                resolved_entry = entry.resolve()
                resolved_entry.relative_to(resolved_root)
            except ValueError as exc:
                raise SkillVaultSecurityError(
                    f"Path escapes skill root ({resolved_root}): {entry}"
                ) from exc
    return resolved_root


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _collect_skill_files(skill_dir: Path) -> tuple[list[dict[str, Any]], str, int]:
    """
    Walk a validated skill tree deterministically, returning
    `(file_records, tree_sha256, total_bytes)`.
    """
    resolved_root = _assert_skill_tree_safe(skill_dir)
    records: list[dict[str, Any]] = []
    total_bytes = 0

    for root, dirs, files in os.walk(resolved_root, followlinks=False):
        dirs.sort()
        files.sort()
        root_path = Path(root)
        for fname in files:
            fpath = root_path / fname
            if fpath.is_symlink():
                raise SkillVaultSecurityError(f"Symlink file rejected: {fpath}")
            rel = fpath.relative_to(resolved_root).as_posix()
            st = fpath.stat()
            digest = _sha256_file(fpath)
            total_bytes += st.st_size
            records.append(
                {
                    "rel_path": rel,
                    "sha256": digest,
                    "size": st.st_size,
                    "mode": st.st_mode & 0o777,
                }
            )

    records.sort(key=lambda r: r["rel_path"])
    tree_hasher = hashlib.sha256()
    for rec in records:
        tree_hasher.update(f"{rec['rel_path']}:{rec['sha256']}:{rec['size']}\n".encode())
    return records, tree_hasher.hexdigest(), total_bytes


def _normalize_execution_mode(raw: str | None) -> str:
    if not raw:
        return DEFAULT_EXECUTION_MODE
    val = str(raw).strip().strip("'\"").lower()
    if val in VALID_EXECUTION_MODES:
        return val
    return DEFAULT_EXECUTION_MODE


def _strip_matching_quotes(val: str) -> str:
    s = val.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        return s[1:-1]
    return s


def _parse_tags_value(raw_val: str) -> list[str]:
    s = raw_val.strip()
    if not s:
        return []
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1]
        return [_strip_matching_quotes(part.strip()) for part in inner.split(",") if part.strip()]
    return [_strip_matching_quotes(part.strip()) for part in s.split(",") if part.strip()]


def parse_skill_frontmatter_text(text: str, *, fallback_name: str = "skill") -> SkillFrontmatter:
    """
    Parse `SKILL.md` frontmatter (`name`, `description`, `execution`, `tags`) cleanly.

    Resilient to quoted/unquoted values, multiline descriptions, CRLF line endings,
    and malformed or unclosed YAML frontmatter blocks.
    """
    normalized = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")

    name = fallback_name or "skill"
    description_parts: list[str] = []
    execution = DEFAULT_EXECUTION_MODE
    tags: list[str] = []
    raw_frontmatter = ""
    body = normalized
    body_start_line = 1

    if lines and lines[0].strip() == "---":
        closing_idx: int | None = None
        for idx in range(1, len(lines)):
            if lines[idx].strip() == "---":
                closing_idx = idx
                break
        if closing_idx is not None:
            fm_lines = lines[1:closing_idx]
            raw_frontmatter = "\n".join(fm_lines)
            body_lines = lines[closing_idx + 1 :]
            body = "\n".join(body_lines)
            body_start_line = closing_idx + 2
        else:
            # Unclosed frontmatter: extract key-values safely from lines before first heading
            fm_lines = []
            body_idx = len(lines)
            for idx in range(1, len(lines)):
                if _HEADING_RE.match(lines[idx]):
                    body_idx = idx
                    break
                fm_lines.append(lines[idx])
            raw_frontmatter = "\n".join(fm_lines)
            body = "\n".join(lines[body_idx:])
            body_start_line = body_idx + 1

        active_key: str | None = None
        for raw_line in fm_lines:
            if not raw_line.strip():
                continue
            is_indented = raw_line.startswith((" ", "\t"))
            stripped = raw_line.strip()
            if stripped.startswith("#"):
                continue

            if not is_indented and ":" in stripped:
                key_part, val_part = stripped.split(":", 1)
                key = key_part.strip().lower()
                val = val_part.strip()
                active_key = key

                if key == "name":
                    cleaned = _strip_matching_quotes(val)
                    if cleaned:
                        name = cleaned
                    active_key = None
                elif key == "execution":
                    execution = _normalize_execution_mode(val)
                    active_key = None
                elif key == "description":
                    if val and val not in ("|", ">", "|-", ">-"):
                        description_parts.append(_strip_matching_quotes(val))
                elif key == "tags":
                    if val:
                        tags.extend(_parse_tags_value(val))
                        active_key = None
                else:
                    active_key = None
            elif active_key == "description" and (is_indented or ":" not in stripped):
                description_parts.append(_strip_matching_quotes(stripped))
            elif active_key == "tags" and stripped.startswith("-"):
                tag_item = _strip_matching_quotes(stripped[1:].strip())
                if tag_item:
                    tags.append(tag_item)

    description = " ".join(p for p in description_parts if p).strip()
    dedup_tags = tuple(dict.fromkeys(t for t in tags if t))
    return SkillFrontmatter(
        name=name,
        description=description,
        execution=execution,
        tags=dedup_tags,
        raw_frontmatter=raw_frontmatter,
        body=body,
        body_start_line=body_start_line,
    )


def parse_skill_frontmatter(skill_md_path: str | Path) -> SkillFrontmatter:
    """Read and parse `SKILL.md` frontmatter from disk."""
    p = Path(skill_md_path)
    fallback = p.parent.name if p.parent.name else "skill"
    text = p.read_text(encoding="utf-8", errors="replace")
    return parse_skill_frontmatter_text(text, fallback_name=fallback)


def split_markdown_sections(
    text: str,
    *,
    skill_name: str = "",
    execution: str = DEFAULT_EXECUTION_MODE,
) -> list[SkillSection]:
    """
    Split a `SKILL.md` file into heading-scoped markdown sections with 1-based line spans.

    Ignores `#` comments inside fenced code blocks and skips YAML frontmatter lines
    while preserving exact 1-based file line numbers.
    """
    normalized = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")
    fm = parse_skill_frontmatter_text(normalized, fallback_name=skill_name or "skill")
    resolved_name = skill_name or fm.name
    resolved_exec = _normalize_execution_mode(execution or fm.execution)

    start_idx = max(0, fm.body_start_line - 1)
    sections: list[SkillSection] = []

    current_heading = resolved_name
    current_level = 1
    current_start = start_idx + 1
    current_lines: list[str] = []
    in_fence = False

    def _flush(end_line_1based: int) -> None:
        raw_block = "\n".join(current_lines).strip()
        if not raw_block:
            return
        sections.append(
            SkillSection(
                skill_name=resolved_name,
                heading=current_heading,
                heading_level=current_level,
                line_start=current_start,
                line_end=max(current_start, end_line_1based),
                execution=resolved_exec,
                body=raw_block,
                token_estimate=estimate_tokens(raw_block),
            )
        )

    for idx in range(start_idx, len(lines)):
        line = lines[idx]
        line_no = idx + 1
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            current_lines.append(line)
            continue

        if not in_fence:
            match = _HEADING_RE.match(line)
            if match:
                _flush(line_no - 1)
                current_level = len(match.group(1))
                current_heading = match.group(2).strip()
                current_start = line_no
                current_lines = [line]
                continue

        current_lines.append(line)

    _flush(len(lines))

    if not sections:
        fallback_body = (fm.description or resolved_name).strip()
        sections.append(
            SkillSection(
                skill_name=resolved_name,
                heading=resolved_name,
                heading_level=1,
                line_start=1,
                line_end=max(1, len(lines)),
                execution=resolved_exec,
                body=fallback_body,
                token_estimate=estimate_tokens(fallback_body),
            )
        )
    return sections


def sanitize_fts5_query(query_text: str) -> str:
    """
    Convert arbitrary user/agent query text into a safe FTS5 `MATCH` expression.

    Strips all FTS5 operators/punctuation (`"`, `*`, `NEAR`, `:`, `-`, `/`, etc.),
    wraps extracted alphanumeric tokens in double quotes, and joins with `OR`
    so syntax errors or FTS5 injection are impossible.
    """
    raw_tokens = _FTS_TOKEN_RE.findall(query_text or "")
    if not raw_tokens:
        return ""

    filtered: list[str] = []
    fallback: list[str] = []
    for tok in raw_tokens:
        low = tok.lower()
        if low not in fallback:
            fallback.append(low)
        if len(low) >= 2 and low not in _FTS_STOPWORDS and low not in filtered:
            filtered.append(low)

    chosen = filtered or fallback
    if not chosen:
        return ""
    return " OR ".join(f'"{tok}"' for tok in chosen[:24])


def _is_headless_or_testing() -> bool:
    return bool(
        os.environ.get("WBC_TESTING")
        or os.environ.get("WBC_HEADLESS")
        or os.environ.get("PYTEST_CURRENT_TEST")
    )


def _is_port_open(host: str, port: int, timeout: float = 0.05) -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        return sock.connect_ex((host, port)) == 0
    except OSError:
        return False
    finally:
        try:
            sock.close()
        except OSError:
            pass


def _clamp_receipt_to_budget(
    receipt: dict[str, Any],
    *,
    full_tokens: int,
    max_receipt_tokens: int,
) -> dict[str, Any]:
    """
    Redact secrets and deterministically shrink fields so `estimate_tokens(json.dumps(receipt))`
    and `receipt["tokens_returned"]` are strictly `<= max_receipt_tokens`.
    """
    budget = max(40, int(max_receipt_tokens))
    out = dict(receipt)
    out["goal"] = redact_secrets(str(out.get("goal") or ""))
    out["summary"] = redact_secrets(str(out.get("summary") or ""))
    out["sections_used"] = [redact_secrets(str(s)) for s in (out.get("sections_used") or [])]

    def _measure(candidate: dict[str, Any]) -> int:
        payload = json.dumps(candidate, ensure_ascii=False, separators=(",", ":"))
        return estimate_tokens(payload)

    # Reserve stable numeric fields during sizing
    out["tokens_returned"] = budget
    out["tokens_saved"] = max(0, full_tokens - budget)

    # First keep goal concise
    if len(out["goal"]) > 120:
        out["goal"] = out["goal"][:117].rstrip() + "..."

    # Keep sections_used compact
    if len(out["sections_used"]) > 3:
        out["sections_used"] = out["sections_used"][:3]
    out["sections_used"] = [s[:64] for s in out["sections_used"]]

    while _measure(out) > budget and len(out["summary"]) > 16:
        excess_chars = max(8, (_measure(out) - budget) * 4 + 12)
        new_len = max(16, len(out["summary"]) - excess_chars)
        out["summary"] = out["summary"][:new_len].rstrip() + "..."

    if _measure(out) > budget and len(out["sections_used"]) > 1:
        out["sections_used"] = out["sections_used"][:1]
        while _measure(out) > budget and len(out["summary"]) > 8:
            out["summary"] = out["summary"][: max(8, len(out["summary"]) - 16)].rstrip() + "..."

    if _measure(out) > budget and len(out["goal"]) > 24:
        out["goal"] = out["goal"][:21].rstrip() + "..."

    if _measure(out) > budget and out.get("skill_path"):
        p_obj = Path(str(out["skill_path"]))
        out["skill_path"] = f"{p_obj.parent.name}/{p_obj.name}" if p_obj.parent.name else p_obj.name
        while _measure(out) > budget and len(out["summary"]) > 8:
            out["summary"] = out["summary"][: max(8, len(out["summary"]) - 16)].rstrip() + "..."

    measured = _measure(out)
    out["tokens_returned"] = measured
    out["tokens_saved"] = max(0, full_tokens - measured)
    # Re-verify after substituting final digits
    if _measure(out) > budget and len(out["summary"]) > 12:
        out["summary"] = out["summary"][: max(8, len(out["summary"]) - 12)].rstrip() + "..."
        measured = _measure(out)
        out["tokens_returned"] = measured
        out["tokens_saved"] = max(0, full_tokens - measured)

    return out


class SkillsVault:
    """
    Zero-Bloat FTS5 Skill Broker & Local Metal Runner.

    Manages `~/.whole_body_compute/skills_vault/` with SQLite WAL + FTS5 section
    indexing, atomic lossless shelve/restore with SHA-256 verification, symlink/path
    traversal protection, and `<15ms` read-only section queries.
    """

    def __init__(
        self,
        vault_dir: str | Path | None = None,
        skills_dirs: Sequence[str | Path] | None = None,
        router_skill_path: str | Path | None = None,
    ) -> None:
        self.vault_dir: Path = (
            Path(vault_dir).expanduser() if vault_dir is not None else get_skills_vault_dir()
        )
        self.shelved_dir: Path = self.vault_dir / "shelved"
        self.db_path: Path = self.vault_dir / "skills_vault.db"
        self.manifest_path: Path = self.vault_dir / "manifest.json"
        self.router_skill_path: Path = (
            Path(router_skill_path).expanduser()
            if router_skill_path is not None
            else self.vault_dir / "router" / "SKILL.md"
        )
        if skills_dirs is not None:
            self.skills_dirs: list[Path] = [Path(d).expanduser() for d in skills_dirs]
        else:
            self.skills_dirs = [
                Path.cwd() / ".agents" / "skills",
                Path.home() / ".gemini" / "config" / "skills",
            ]

    def _connect_rw(self) -> sqlite3.Connection:
        sym = _find_symlink_in_chain(self.db_path)
        if sym is not None:
            raise SkillVaultSecurityError(f"Symlinked vault DB path rejected: {sym}")
        _ensure_dir_0700(self.vault_dir)
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        _ensure_file_0600(self.db_path)
        return conn

    def _connect_ro(self) -> sqlite3.Connection | None:
        sym = _find_symlink_in_chain(self.db_path)
        if sym is not None:
            raise SkillVaultSecurityError(f"Symlinked vault DB path rejected: {sym}")
        if not self.db_path.is_file():
            return None
        ro_uri = f"{self.db_path.resolve().as_uri()}?mode=ro"
        conn = sqlite3.connect(ro_uri, uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _ensure_schema(self, conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS skills_meta (
                skill_name TEXT PRIMARY KEY,
                description TEXT NOT NULL DEFAULT '',
                tags TEXT NOT NULL DEFAULT '[]',
                execution TEXT NOT NULL DEFAULT 'slice',
                source_path TEXT NOT NULL,
                vault_path TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                file_count INTEGER NOT NULL DEFAULT 0,
                total_bytes INTEGER NOT NULL DEFAULT 0,
                full_tokens INTEGER NOT NULL DEFAULT 0,
                prompt_tokens INTEGER NOT NULL DEFAULT 0,
                section_count INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'shelved',
                shelved_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                companion_files TEXT NOT NULL DEFAULT '[]'
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS skill_sections_fts USING fts5(
                skill_name,
                description,
                tags,
                heading,
                body,
                execution,
                line_start UNINDEXED,
                line_end UNINDEXED,
                heading_level UNINDEXED,
                token_estimate UNINDEXED,
                tokenize='porter unicode61'
            );
            """
        )

    def _write_manifest(self, conn: sqlite3.Connection) -> None:
        rows = conn.execute(
            "SELECT skill_name, execution, source_path, vault_path, sha256, "
            "file_count, total_bytes, full_tokens, prompt_tokens, section_count, "
            "status, shelved_at, updated_at FROM skills_meta ORDER BY skill_name ASC"
        ).fetchall()
        payload = {
            "version": 1,
            "updated_at": time.time(),
            "skills": {r["skill_name"]: dict(r) for r in rows},
        }
        serialized = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
        _atomic_write_bytes_0600(self.manifest_path, serialized)

    def _write_router_skill(self, target_path: Path) -> tuple[bool, str, int]:
        """Write deterministic canonical router `SKILL.md` only if bytes changed."""
        if _find_symlink_in_chain(target_path) is not None:
            raise SkillVaultSecurityError(f"Symlinked router path rejected: {target_path}")
        _ensure_dir_0700(target_path.parent)
        canonical = render_router_skill_md()
        canonical_bytes = canonical.encode("utf-8")
        digest = _sha256_bytes(canonical_bytes)
        changed = True
        if target_path.is_file():
            existing = target_path.read_bytes()
            if existing == canonical_bytes:
                changed = False
        if changed:
            _atomic_write_bytes_0600(target_path, canonical_bytes)
        return changed, digest, estimate_tokens(canonical)

    def init(self, *, install_router_path: str | Path | None = None) -> dict[str, Any]:
        """
        Initialize vault directories (`0o700`), SQLite WAL FTS5 DB (`0o600`),
        manifest (`0o600`), and the deterministic `~80`-token router `SKILL.md`.
        """
        if _find_symlink_in_chain(self.shelved_dir) is not None:
            raise SkillVaultSecurityError(f"Symlinked vault directory rejected: {self.vault_dir}")
        _ensure_dir_0700(self.vault_dir)
        _ensure_dir_0700(self.shelved_dir)

        with contextlib.closing(self._connect_rw()) as conn, conn:
            self._ensure_schema(conn)
            if not self.manifest_path.exists():
                self._write_manifest(conn)

        router_target = (
            _validate_path_input(install_router_path, label="install_router_path")
            if install_router_path is not None
            else self.router_skill_path
        )
        router_changed, router_sha256, router_tokens = self._write_router_skill(router_target)

        return {
            "initialized": True,
            "vault_dir": str(self.vault_dir),
            "db_path": str(self.db_path),
            "router_skill_path": str(router_target),
            "router_updated": router_changed,
            "router_sha256": router_sha256,
            "router_tokens": router_tokens,
        }

    def _resolve_skill_source_dir(
        self,
        skill_path_or_name: str | Path,
        *,
        source_root: str | Path | None = None,
    ) -> tuple[str, Path]:
        raw_str = str(skill_path_or_name).strip()
        if not raw_str or "\x00" in raw_str or "\\" in raw_str or ".." in Path(raw_str).parts:
            raise SkillVaultSecurityError(f"Invalid skill reference: {skill_path_or_name!r}")

        looks_like_path = (
            isinstance(skill_path_or_name, Path)
            or raw_str.startswith(("/", "~"))
            or Path(raw_str).exists()
        )
        if looks_like_path:
            candidate = _validate_path_input(raw_str, label="skill_path")
            if candidate.name == "SKILL.md" and candidate.is_file():
                candidate = candidate.parent
            if source_root is not None:
                root_path = _validate_path_input(source_root, label="source_root").resolve()
                try:
                    candidate.resolve().relative_to(root_path)
                except ValueError as exc:
                    raise SkillVaultSecurityError(
                        f"Skill path escapes source_root ({root_path}): {candidate}"
                    ) from exc
            resolved_dir = _assert_skill_tree_safe(candidate)
            skill_md = resolved_dir / "SKILL.md"
            if skill_md.is_symlink():
                raise SkillVaultSecurityError(f"Symlinked SKILL.md rejected: {skill_md}")
            if not skill_md.is_file():
                raise SkillNotFoundError(f"Missing SKILL.md inside {resolved_dir}")
            fm = parse_skill_frontmatter(skill_md)
            skill_name = _validate_skill_name(fm.name or resolved_dir.name)
            return skill_name, resolved_dir

        skill_name = _validate_skill_name(raw_str)
        search_roots: list[Path] = []
        if source_root is not None:
            search_roots.append(_validate_path_input(source_root, label="source_root"))
        search_roots.extend(self.skills_dirs)

        for root_dir in search_roots:
            candidate = root_dir / skill_name
            if candidate.is_symlink():
                raise SkillVaultSecurityError(f"Symlinked skill directory rejected: {candidate}")
            if candidate.is_dir() and (candidate / "SKILL.md").is_file():
                resolved_dir = _assert_skill_tree_safe(candidate)
                return skill_name, resolved_dir

        raise SkillNotFoundError(f"Skill {skill_name!r} not found in configured skills_dirs")

    def shelve(
        self,
        skill_path_or_name: str | Path,
        *,
        move: bool = True,
        source_root: str | Path | None = None,
    ) -> dict[str, Any]:
        """
        Shelve a skill directory (with all companion files) into `skills_vault`
        and index every heading section into SQLite WAL FTS5.
        """
        self.init()
        skill_name, src_dir = self._resolve_skill_source_dir(
            skill_path_or_name, source_root=source_root
        )

        vault_resolved = self.vault_dir.resolve()
        try:
            src_dir.resolve().relative_to(vault_resolved)
            raise SkillVaultSecurityError(f"Refusing to shelve path already inside vault: {src_dir}")
        except ValueError:
            pass

        skill_md = src_dir / "SKILL.md"
        skill_text = skill_md.read_text(encoding="utf-8", errors="replace")
        fm = parse_skill_frontmatter_text(skill_text, fallback_name=skill_name)
        canon_name = _validate_skill_name(fm.name or skill_name)
        sections = split_markdown_sections(
            skill_text, skill_name=canon_name, execution=fm.execution
        )

        file_records, tree_sha256, total_bytes = _collect_skill_files(src_dir)
        dest_dir = self.shelved_dir / canon_name
        if dest_dir.is_symlink():
            raise SkillVaultSecurityError(f"Symlinked shelved target rejected: {dest_dir}")
        stage_dir = Path(
            tempfile.mkdtemp(prefix=f".stage-{canon_name}-", dir=str(self.shelved_dir))
        )

        try:
            _chmod_safe(stage_dir, 0o700)
            for rec in file_records:
                rel = rec["rel_path"]
                src_file = src_dir / rel
                dst_file = stage_dir / rel
                dst_file.parent.mkdir(parents=True, exist_ok=True)
                _chmod_safe(dst_file.parent, 0o700)
                shutil.copy2(src_file, dst_file)
                if _sha256_file(dst_file) != rec["sha256"]:
                    raise SkillVaultError(f"SHA-256 verification failed while staging {rel}")

            now = time.time()
            full_tokens = estimate_tokens(skill_text)
            prompt_tokens = estimate_prompt_entry_tokens(
                canon_name, str(skill_md), fm.description
            )

            vault_meta = {
                "version": 1,
                "skill_name": canon_name,
                "description": fm.description,
                "tags": list(fm.tags),
                "execution": fm.execution,
                "source_path": str(src_dir),
                "vault_path": str(dest_dir),
                "sha256": tree_sha256,
                "file_count": len(file_records),
                "total_bytes": total_bytes,
                "full_tokens": full_tokens,
                "prompt_tokens": prompt_tokens,
                "shelved_at": now,
                "files": file_records,
            }
            meta_file = stage_dir / ".vault_manifest.json"
            _atomic_write_bytes_0600(meta_file, json.dumps(vault_meta, indent=2).encode("utf-8"))

            prev_holder: Path | None = None
            backup_vault_dir: Path | None = None
            if dest_dir.exists():
                prev_holder = Path(
                    tempfile.mkdtemp(prefix=f".prev-{canon_name}-", dir=str(self.shelved_dir))
                )
                backup_vault_dir = prev_holder / canon_name
                os.replace(dest_dir, backup_vault_dir)

            try:
                os.replace(stage_dir, dest_dir)
            except Exception:
                if backup_vault_dir and backup_vault_dir.exists() and not dest_dir.exists():
                    os.replace(backup_vault_dir, dest_dir)
                raise
            finally:
                if prev_holder and prev_holder.exists():
                    shutil.rmtree(prev_holder, ignore_errors=True)

            tags_str = " ".join(fm.tags)
            companion_list = [r["rel_path"] for r in file_records if r["rel_path"] != "SKILL.md"]

            with contextlib.closing(self._connect_rw()) as conn, conn:
                self._ensure_schema(conn)
                conn.execute(
                    """
                    INSERT INTO skills_meta (
                        skill_name, description, tags, execution, source_path, vault_path,
                        sha256, file_count, total_bytes, full_tokens, prompt_tokens,
                        section_count, status, shelved_at, updated_at, companion_files
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'shelved', ?, ?, ?)
                    ON CONFLICT(skill_name) DO UPDATE SET
                        description=excluded.description,
                        tags=excluded.tags,
                        execution=excluded.execution,
                        source_path=excluded.source_path,
                        vault_path=excluded.vault_path,
                        sha256=excluded.sha256,
                        file_count=excluded.file_count,
                        total_bytes=excluded.total_bytes,
                        full_tokens=excluded.full_tokens,
                        prompt_tokens=excluded.prompt_tokens,
                        section_count=excluded.section_count,
                        status='shelved',
                        shelved_at=excluded.shelved_at,
                        updated_at=excluded.updated_at,
                        companion_files=excluded.companion_files
                    """,
                    (
                        canon_name,
                        fm.description,
                        json.dumps(list(fm.tags)),
                        fm.execution,
                        str(src_dir),
                        str(dest_dir),
                        tree_sha256,
                        len(file_records),
                        total_bytes,
                        full_tokens,
                        prompt_tokens,
                        len(sections),
                        now,
                        now,
                        json.dumps(companion_list),
                    ),
                )
                conn.execute(
                    "DELETE FROM skill_sections_fts WHERE skill_name = ?",
                    (canon_name,),
                )
                conn.executemany(
                    """
                    INSERT INTO skill_sections_fts (
                        skill_name, description, tags, heading, body, execution,
                        line_start, line_end, heading_level, token_estimate
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            canon_name,
                            fm.description,
                            tags_str,
                            sec.heading,
                            sec.body,
                            fm.execution,
                            sec.line_start,
                            sec.line_end,
                            sec.heading_level,
                            sec.token_estimate,
                        )
                        for sec in sections
                    ],
                )
                self._write_manifest(conn)

            if move and src_dir.exists():
                shutil.rmtree(src_dir)

            return {
                "shelved": True,
                "skill_name": canon_name,
                "execution": fm.execution,
                "source_path": str(src_dir),
                "vault_path": str(dest_dir),
                "sha256": tree_sha256,
                "file_count": len(file_records),
                "companion_files": companion_list,
                "section_count": len(sections),
                "full_tokens": full_tokens,
                "prompt_tokens_saved": prompt_tokens,
                "moved": bool(move),
            }
        finally:
            if stage_dir.exists():
                shutil.rmtree(stage_dir, ignore_errors=True)

    def restore(
        self,
        skill_name: str,
        *,
        target_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """
        Atomically restore a shelved skill back to its original `source_path`
        (or explicit `target_dir`) with `.bak` conflict protection and SHA-256 checks.
        """
        canon_name = _validate_skill_name(skill_name)
        shelved_skill_dir = self.shelved_dir / canon_name
        if not shelved_skill_dir.is_dir():
            raise SkillNotFoundError(f"Shelved skill {canon_name!r} not found in vault")

        _assert_skill_tree_safe(shelved_skill_dir)
        meta_file = shelved_skill_dir / ".vault_manifest.json"
        if not meta_file.is_file():
            raise SkillVaultError(f"Missing .vault_manifest.json for {canon_name!r}")

        vault_meta = json.loads(meta_file.read_text(encoding="utf-8"))
        file_records: list[dict[str, Any]] = vault_meta.get("files") or []
        orig_source = vault_meta.get("source_path")

        if target_dir is not None:
            dest_dir = _validate_path_input(target_dir, label="target_dir")
        elif orig_source:
            dest_dir = _validate_path_input(orig_source, label="source_path")
        else:
            raise SkillVaultError(f"No original source_path recorded for {canon_name!r}")

        if dest_dir.is_symlink() or _find_symlink_in_chain(dest_dir) is not None:
            raise SkillVaultSecurityError(f"Symlinked restore target rejected: {dest_dir}")

        dest_parent = dest_dir.parent
        if _find_symlink_in_chain(dest_parent) is not None:
            raise SkillVaultSecurityError(f"Symlinked restore parent rejected: {dest_parent}")
        dest_parent.mkdir(parents=True, exist_ok=True)
        if _find_symlink_in_chain(dest_parent) is not None:
            raise SkillVaultSecurityError(f"Symlinked restore parent rejected: {dest_parent}")

        stage_dir = Path(
            tempfile.mkdtemp(prefix=f".restore-{canon_name}-", dir=str(dest_parent))
        )
        _chmod_safe(stage_dir, 0o700)

        backup_path: Path | None = None
        try:
            resolved_stage = stage_dir.resolve()
            resolved_shelved = shelved_skill_dir.resolve()
            for rec in file_records:
                rel = str(rec.get("rel_path") or "")
                rel_obj = Path(rel)
                if (
                    not rel
                    or "\x00" in rel
                    or "\\" in rel
                    or rel.startswith(("/", "~"))
                    or rel_obj.is_absolute()
                    or ".." in rel_obj.parts
                    or "." in rel_obj.parts
                ):
                    raise SkillVaultSecurityError(f"Unsafe manifest path rejected: {rel!r}")
                src_file = shelved_skill_dir / rel_obj
                dst_file = stage_dir / rel_obj
                if src_file.is_symlink() or not src_file.is_file():
                    raise SkillVaultSecurityError(f"Invalid shelved file {src_file}")
                if not src_file.resolve().is_relative_to(resolved_shelved):
                    raise SkillVaultSecurityError(f"Shelved file escapes vault skill dir: {src_file}")
                dst_file.parent.mkdir(parents=True, exist_ok=True)
                if dst_file.parent.is_symlink() or not dst_file.parent.resolve().is_relative_to(
                    resolved_stage
                ):
                    raise SkillVaultSecurityError(f"Stage path escapes stage dir: {dst_file}")
                shutil.copy2(src_file, dst_file)
                if _sha256_file(dst_file) != rec["sha256"]:
                    raise SkillVaultError(f"SHA-256 mismatch restoring {rel}")
                if "mode" in rec:
                    _chmod_safe(dst_file, int(rec["mode"]))

            if dest_dir.is_symlink():
                raise SkillVaultSecurityError(f"Symlinked restore target rejected: {dest_dir}")
            if dest_dir.exists():
                ts_int = int(time.time())
                backup_path = dest_parent / f"{dest_dir.name}.bak.{ts_int}"
                if backup_path.is_symlink():
                    raise SkillVaultSecurityError(f"Symlinked backup path rejected: {backup_path}")
                counter = 1
                while backup_path.exists():
                    backup_path = dest_parent / f"{dest_dir.name}.bak.{ts_int}.{counter}"
                    if backup_path.is_symlink():
                        raise SkillVaultSecurityError(
                            f"Symlinked backup path rejected: {backup_path}"
                        )
                    counter += 1
                os.replace(dest_dir, backup_path)

            try:
                os.replace(stage_dir, dest_dir)
            except Exception:
                if backup_path and backup_path.exists() and not dest_dir.exists():
                    os.replace(backup_path, dest_dir)
                raise

            now = time.time()
            with contextlib.closing(self._connect_rw()) as conn, conn:
                self._ensure_schema(conn)
                conn.execute(
                    "DELETE FROM skill_sections_fts WHERE skill_name = ?",
                    (canon_name,),
                )
                conn.execute(
                    "UPDATE skills_meta SET status = 'restored', updated_at = ? WHERE skill_name = ?",
                    (now, canon_name),
                )
                self._write_manifest(conn)

            shutil.rmtree(shelved_skill_dir, ignore_errors=True)
            return {
                "restored": True,
                "skill_name": canon_name,
                "restored_to": str(dest_dir),
                "backup_path": str(backup_path) if backup_path else None,
                "sha256": vault_meta.get("sha256", ""),
                "file_count": len(file_records),
            }
        finally:
            if stage_dir.exists():
                shutil.rmtree(stage_dir, ignore_errors=True)

    def query(
        self,
        query_text: str,
        *,
        skill_name: str | None = None,
        limit: int = 5,
        max_tokens: int | None = None,
    ) -> list[dict[str, Any]]:
        """
        Query heading-scoped sections of shelved skills via read-only SQLite FTS5 (`?mode=ro`).

        Sanitizes FTS5 operators/punctuation safely and returns top BM25-ranked sections.
        """
        if skill_name is not None:
            canon_filter = _validate_skill_name(skill_name)
        else:
            canon_filter = None

        fts_expr = sanitize_fts5_query(query_text)
        if not fts_expr:
            return []

        ro_conn = self._connect_ro()
        if ro_conn is None:
            return []

        with contextlib.closing(ro_conn) as conn:
            try:
                top_n = max(1, min(int(limit), 50))
                sql = (
                    "SELECT skill_name, heading, heading_level, line_start, line_end, "
                    "execution, body, token_estimate, "
                    "bm25(skill_sections_fts, 3.0, 2.0, 2.5, 4.0, 1.0, 0.5) AS raw_bm25 "
                    "FROM skill_sections_fts "
                    "WHERE skill_sections_fts MATCH ? "
                )
                params: list[Any] = [fts_expr]
                if canon_filter is not None:
                    sql += "AND skill_name = ? "
                    params.append(canon_filter)
                sql += "ORDER BY raw_bm25 ASC LIMIT ?"
                params.append(top_n)

                rows = conn.execute(sql, params).fetchall()
            except sqlite3.OperationalError:
                return []

        matches: list[dict[str, Any]] = []
        used_tokens = 0
        for row in rows:
            body_text = str(row["body"])
            tok_est = int(row["token_estimate"] or estimate_tokens(body_text))
            if max_tokens is not None and matches and (used_tokens + tok_est) > max_tokens:
                break
            snippet_lines = [ln.strip() for ln in body_text.splitlines() if ln.strip()]
            snippet = " ".join(snippet_lines[:4])
            if len(snippet) > 240:
                snippet = snippet[:237].rstrip() + "..."
            match = VaultQueryMatch(
                skill_name=str(row["skill_name"]),
                heading=str(row["heading"]),
                heading_level=int(row["heading_level"]),
                line_start=int(row["line_start"]),
                line_end=int(row["line_end"]),
                execution=str(row["execution"]),
                snippet=snippet,
                content=body_text,
                bm25_score=round(abs(float(row["raw_bm25"])), 6),
                token_estimate=tok_est,
            )
            matches.append(match.to_dict())
            used_tokens += tok_est
        return matches

    def _scan_active_skills(self) -> list[dict[str, Any]]:
        active: list[dict[str, Any]] = []
        seen: set[str] = set()
        for root_dir in self.skills_dirs:
            if not root_dir.is_dir() or root_dir.is_symlink():
                continue
            for entry in sorted(root_dir.iterdir(), key=lambda p: p.name):
                if entry.is_symlink() or not entry.is_dir():
                    continue
                skill_md = entry / "SKILL.md"
                if skill_md.is_symlink() or not skill_md.is_file():
                    continue
                fm = parse_skill_frontmatter(skill_md)
                if fm.name in seen:
                    continue
                seen.add(fm.name)
                prompt_tokens = estimate_prompt_entry_tokens(fm.name, str(skill_md), fm.description)
                active.append(
                    {
                        "skill_name": fm.name,
                        "execution": fm.execution,
                        "prompt_tokens": prompt_tokens,
                        "path": str(skill_md),
                    }
                )
        return active

    def status(self) -> dict[str, Any]:
        """Return structured vault metrics, DB health, and shelved vs active footprint."""
        router_installed = self.router_skill_path.is_file() and not self.router_skill_path.is_symlink()
        router_text = (
            self.router_skill_path.read_text(encoding="utf-8", errors="replace")
            if router_installed
            else ""
        )
        router_tokens = estimate_tokens(router_text) if router_installed else 0
        router_sha256 = _sha256_bytes(router_text.encode("utf-8")) if router_installed else ""

        shelved_skills: list[dict[str, Any]] = []
        db_healthy = False
        journal_mode = "none"
        ro_conn = self._connect_ro()
        if ro_conn is not None:
            with contextlib.closing(ro_conn) as conn:
                try:
                    jm_row = conn.execute("PRAGMA journal_mode;").fetchone()
                    if jm_row:
                        journal_mode = str(jm_row[0]).lower()
                    rows = conn.execute(
                        "SELECT skill_name, execution, section_count, full_tokens, prompt_tokens, "
                        "source_path, vault_path, shelved_at, sha256, file_count "
                        "FROM skills_meta WHERE status = 'shelved' ORDER BY skill_name ASC"
                    ).fetchall()
                    shelved_skills = [dict(r) for r in rows]
                    db_healthy = True
                except sqlite3.Error:
                    db_healthy = False

        active_skills = self._scan_active_skills()
        shelved_prompt_tokens = sum(int(s.get("prompt_tokens", 0)) for s in shelved_skills)
        shelved_full_tokens = sum(int(s.get("full_tokens", 0)) for s in shelved_skills)
        active_prompt_tokens = sum(int(s.get("prompt_tokens", 0)) for s in active_skills)
        turn0_saved = (
            max(0, shelved_prompt_tokens - router_tokens)
            if shelved_skills and router_installed
            else shelved_prompt_tokens
        )

        return {
            "vault_dir": str(self.vault_dir),
            "db_path": str(self.db_path),
            "db_exists": self.db_path.is_file(),
            "db_healthy": db_healthy,
            "journal_mode": journal_mode,
            "router_skill_path": str(self.router_skill_path),
            "router_installed": router_installed,
            "router_tokens": router_tokens,
            "router_sha256": router_sha256,
            "shelved_count": len(shelved_skills),
            "active_count": len(active_skills),
            "shelved_prompt_tokens": shelved_prompt_tokens,
            "shelved_full_tokens": shelved_full_tokens,
            "active_prompt_tokens": active_prompt_tokens,
            "turn0_tokens_saved_per_turn": turn0_saved,
            "shelved_skills": shelved_skills,
        }

    def _locate_skill_for_run(self, skill_name: str) -> tuple[Path, bool]:
        canon = _validate_skill_name(skill_name)
        shelved_dir = self.shelved_dir / canon
        if shelved_dir.is_dir() and (shelved_dir / "SKILL.md").is_file():
            _assert_skill_tree_safe(shelved_dir)
            return shelved_dir, True

        for root_dir in self.skills_dirs:
            candidate = root_dir / canon
            if candidate.is_symlink():
                raise SkillVaultSecurityError(f"Symlinked skill directory rejected: {candidate}")
            if candidate.is_dir() and (candidate / "SKILL.md").is_file():
                _assert_skill_tree_safe(candidate)
                return candidate, False

        raise SkillNotFoundError(f"Skill {canon!r} not found in vault or active skills_dirs")

    def _rank_unindexed_sections(
        self,
        sections: list[SkillSection],
        goal: str,
        limit: int = 2,
    ) -> list[dict[str, Any]]:
        goal_tokens = {t.lower() for t in _FTS_TOKEN_RE.findall(goal or "") if len(t) >= 2}
        scored: list[tuple[int, int, SkillSection]] = []
        for idx, sec in enumerate(sections):
            hay = f"{sec.heading} {sec.body}".lower()
            overlap = sum(1 for tok in goal_tokens if tok in hay)
            scored.append((-overlap, idx, sec))
        scored.sort(key=lambda item: (item[0], item[1]))
        chosen = [item[2] for item in scored[:limit]]
        return [
            {
                "skill_name": s.skill_name,
                "heading": s.heading,
                "line_start": s.line_start,
                "line_end": s.line_end,
                "execution": s.execution,
                "content": s.body,
                "snippet": s.body[:200],
                "token_estimate": s.token_estimate,
            }
            for s in chosen
        ]

    def _invoke_local_metal(self, prompt: str) -> tuple[str, str] | None:
        if _is_headless_or_testing():
            return None
        if not _is_port_open("127.0.0.1", LOCAL_METAL_PORT, timeout=0.05):
            return None
        payload = json.dumps(
            {
                "model": LOCAL_METAL_DEFAULT_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 180,
                "temperature": 0.1,
                "stream": False,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{LOCAL_METAL_PORT}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                if resp.status != 200:
                    return None
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            choices = data.get("choices") or []
            if not choices:
                return None
            content = str((choices[0].get("message") or {}).get("content") or "").strip()
            if not content:
                return None
            model_used = str(data.get("model") or LOCAL_METAL_DEFAULT_MODEL)
            return content, f"local_metal:{model_used}"
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, ValueError):
            return None

    def run_skill(
        self,
        skill_name: str,
        *,
        goal: str,
        executor: Callable[[str], Any] | None = None,
        dry_run: bool = False,
        max_receipt_tokens: int = DEFAULT_MAX_RECEIPT_TOKENS,
    ) -> dict[str, Any]:
        """
        Execute or slice a skill by `execution` frontmatter (`local | slice | frontier`),
        redacting secrets and capping the returned structured receipt to `<=200` tokens.
        """
        skill_dir, is_shelved = self._locate_skill_for_run(skill_name)
        skill_md = skill_dir / "SKILL.md"
        skill_text = skill_md.read_text(encoding="utf-8", errors="replace")
        fm = parse_skill_frontmatter_text(skill_text, fallback_name=skill_name)
        canon_name = _validate_skill_name(fm.name or skill_name)
        mode = fm.execution
        full_tokens = estimate_tokens(skill_text)

        matched_sections: list[dict[str, Any]] = []
        if is_shelved:
            matched_sections = self.query(goal, skill_name=canon_name, limit=2)
        if not matched_sections:
            all_sections = split_markdown_sections(
                skill_text, skill_name=canon_name, execution=mode
            )
            matched_sections = self._rank_unindexed_sections(all_sections, goal, limit=2)

        sections_used = [
            f"{sec['heading']} (L{sec['line_start']}-{sec['line_end']})"
            for sec in matched_sections
        ]
        section_text = "\n\n".join(str(sec.get("content") or "") for sec in matched_sections).strip()

        status = "ok"
        executor_used = "fts5_slicer"

        if mode == "slice":
            summary = section_text or fm.description or f"Sliced {canon_name} for {goal}"
        elif mode == "frontier":
            scripts_dir = skill_dir / "scripts"
            script_names: list[str] = []
            if scripts_dir.is_dir() and not scripts_dir.is_symlink():
                script_names = sorted(
                    p.name for p in scripts_dir.iterdir() if p.is_file() and not p.is_symlink()
                )[:3]
            script_hint = f" Scripts: {', '.join(script_names)}." if script_names else ""
            top_span = sections_used[0] if sections_used else "L1"
            summary = (
                f"Frontier skill `{canon_name}`: read {skill_md} [{top_span}] "
                f"only for goal '{goal[:60]}'.{script_hint}"
            )
            executor_used = "frontier_pointer"
        else:
            # execution == "local"
            if dry_run:
                status = "dry_run"
                executor_used = "dry_run"
                summary = (
                    f"[dry-run] Would execute local skill `{canon_name}` for goal "
                    f"using {sections_used[0] if sections_used else 'SKILL.md'}."
                )
            elif executor is not None:
                prompt = (
                    f"Skill: {canon_name}\n"
                    f"Goal: {goal}\n"
                    f"Instructions:\n{section_text[:1800]}\n"
                )
                raw_out = executor(prompt)
                if isinstance(raw_out, dict):
                    summary = str(raw_out.get("summary") or json.dumps(raw_out))
                else:
                    summary = str(raw_out or "")
                executor_used = "injected_executor"
            else:
                prompt = (
                    f"Skill: {canon_name}\n"
                    f"Goal: {goal}\n"
                    f"Instructions:\n{section_text[:1800]}\n\n"
                    "Return a concise 1-2 sentence execution summary."
                )
                metal_res = self._invoke_local_metal(prompt)
                if metal_res is not None:
                    summary, executor_used = metal_res
                else:
                    status = "ok_fallback"
                    executor_used = "deterministic_offline"
                    summary = section_text or fm.description or f"Local skill {canon_name} ready."

        receipt = SkillRunReceipt(
            status=status,
            skill_name=canon_name,
            execution_mode=mode,
            goal=goal,
            summary=summary,
            sections_used=sections_used,
            tokens_returned=0,
            tokens_saved=0,
            executor_used=executor_used,
            skill_path=str(skill_md),
        ).to_dict()

        return _clamp_receipt_to_budget(
            receipt,
            full_tokens=full_tokens,
            max_receipt_tokens=max_receipt_tokens,
        )


def _default_vault(vault_dir: str | Path | None = None) -> SkillsVault:
    return SkillsVault(vault_dir=vault_dir)


def init_skills_vault(
    vault_dir: str | Path | None = None,
    *,
    install_router_path: str | Path | None = None,
) -> dict[str, Any]:
    """Convenience wrapper around `SkillsVault.init()`."""
    return _default_vault(vault_dir).init(install_router_path=install_router_path)


def shelve_skill(
    skill_path_or_name: str | Path,
    *,
    vault_dir: str | Path | None = None,
    move: bool = True,
    source_root: str | Path | None = None,
) -> dict[str, Any]:
    """Convenience wrapper around `SkillsVault.shelve()`."""
    return _default_vault(vault_dir).shelve(skill_path_or_name, move=move, source_root=source_root)


def restore_vault_skill(
    skill_name: str,
    *,
    vault_dir: str | Path | None = None,
    target_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Convenience wrapper around `SkillsVault.restore()`."""
    return _default_vault(vault_dir).restore(skill_name, target_dir=target_dir)


def query_skills_vault(
    query_text: str,
    *,
    vault_dir: str | Path | None = None,
    skill_name: str | None = None,
    limit: int = 5,
    max_tokens: int | None = None,
) -> list[dict[str, Any]]:
    """Convenience wrapper around `SkillsVault.query()`."""
    return _default_vault(vault_dir).query(
        query_text, skill_name=skill_name, limit=limit, max_tokens=max_tokens
    )


def get_skills_vault_status(vault_dir: str | Path | None = None) -> dict[str, Any]:
    """Convenience wrapper around `SkillsVault.status()`."""
    return _default_vault(vault_dir).status()


def run_vault_skill(
    skill_name: str,
    *,
    goal: str,
    vault_dir: str | Path | None = None,
    executor: Callable[[str], Any] | None = None,
    dry_run: bool = False,
    max_receipt_tokens: int = DEFAULT_MAX_RECEIPT_TOKENS,
) -> dict[str, Any]:
    """Convenience wrapper around `SkillsVault.run_skill()`."""
    return _default_vault(vault_dir).run_skill(
        skill_name,
        goal=goal,
        executor=executor,
        dry_run=dry_run,
        max_receipt_tokens=max_receipt_tokens,
    )


__all__ = [
    "DEFAULT_EXECUTION_MODE",
    "DEFAULT_MAX_RECEIPT_TOKENS",
    "ROUTER_SKILL_NAME",
    "VALID_EXECUTION_MODES",
    "SkillFrontmatter",
    "SkillNotFoundError",
    "SkillRunReceipt",
    "SkillSection",
    "SkillVaultError",
    "SkillVaultSecurityError",
    "SkillsVault",
    "VaultQueryMatch",
    "estimate_tokens",
    "get_skills_vault_dir",
    "get_skills_vault_status",
    "init_skills_vault",
    "parse_skill_frontmatter",
    "parse_skill_frontmatter_text",
    "query_skills_vault",
    "render_router_skill_md",
    "restore_vault_skill",
    "run_vault_skill",
    "sanitize_fts5_query",
    "shelve_skill",
    "split_markdown_sections",
]
