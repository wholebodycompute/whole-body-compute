# ruff: noqa: BLE001, S110, SIM102, SIM103
"""Adaptive Antibody Registry (B-Cell store) for Organ 05 Blood-Brain Barrier."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from whole_body_compute._lazy_regex import lazy_compile
from whole_body_compute.core.env import (
    _resolve_env_keys,
    wbc_data_dir,
    wbc_env,
    wbc_path_env,
)
from whole_body_compute.redaction import redact_secrets

from .immune_vascular_egress import VASCULAR_SHELL_RULES

STYLE_HYGIENE_VECTORS: frozenset[str] = frozenset(
    {
        "typography_em_dash",
        "typography_dash",
        "smart_quote",
        "lexical_slop",
        "invisible_mark",
        "cjk_token_leak",
    }
)


def _wbc_hermetic_path_env(
    name: str,
    *,
    legacy_name: str | None = None,
    expanduser: bool = True,
) -> Path | None:
    """Resolve `WBC_*` path env, preferring an explicit test override over conftest's `wbc_hermetic` placeholder."""
    p = wbc_path_env(name, legacy_name=legacy_name, expanduser=expanduser)
    if p is not None and "wbc_hermetic" in str(p):
        _, leg_key = _resolve_env_keys(name, legacy_name)
        if leg_key:
            leg_p = wbc_path_env(leg_key, legacy_name="", expanduser=expanduser)
            if leg_p is not None and "wbc_hermetic" not in str(leg_p):
                return leg_p
    return p


def _get_default_antibody_path() -> Path:
    env_p = _wbc_hermetic_path_env("WBC_ANTIBODY_PATH")
    if env_p is not None:
        return env_p
    return wbc_data_dir(legacy_fallback=True) / "antibodies.json"


DEFAULT_ANTIBODY_PATH = _get_default_antibody_path()

# ---------------------------------------------------------------------------
# 1. Adaptive Antibody Registry
# ---------------------------------------------------------------------------


@dataclass
class AntibodyRecord:
    """Represents a synthesized adaptive antibody targeting a specific threat antigen."""

    antibody_id: str
    vector: str  # "ast_secgate", "shell_egress", "prompt_injection", "symlink_escape"
    signature: str  # Normalized lowercase threat signature substring or regex token
    antigen_sha256: str
    reason: str
    stage: int = 3
    hit_count: int = 1
    created_at: float = field(default_factory=time.time)
    last_seen_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "antibody_id": self.antibody_id,
            "vector": self.vector,
            "signature": self.signature,
            "antigen_sha256": self.antigen_sha256,
            "reason": self.reason,
            "stage": self.stage,
            "hit_count": self.hit_count,
            "created_at": self.created_at,
            "last_seen_at": self.last_seen_at,
        }


class AntibodyRegistry:
    """
    Adaptive Immune Memory (B-Cell Antibody Store).
    Screens incoming commands/code/prompts in <1ms and synthesizes new antibodies
    whenever the Blood-Brain Barrier blocks an attack vector.
    """

    _instance: AntibodyRegistry | None = None

    def __init__(self, antibody_path: Path | None = None) -> None:
        if antibody_path is not None:
            self.antibody_path = Path(antibody_path)
        else:
            self.antibody_path = _get_default_antibody_path()
        self._antibodies: dict[str, AntibodyRecord] = {}
        self._load()

    @classmethod
    def get_instance(cls, antibody_path: Path | None = None) -> AntibodyRegistry:
        if antibody_path is not None:
            return cls(antibody_path=antibody_path)
        expected_path = _get_default_antibody_path()
        if cls._instance is None or str(cls._instance.antibody_path) != str(expected_path):
            cls._instance = cls(antibody_path=expected_path)
        return cls._instance

    @staticmethod
    def normalize_payload(payload: str) -> str:
        """Collapse whitespace and normalize quotes for deterministic antigen matching."""
        if not payload:
            return ""
        collapsed = re.sub(r"\s+", " ", payload.strip())
        return collapsed.replace('"', "'").lower()

    _INLINE_PY_LAUNCHER_RE = lazy_compile(
        r"^(?:[a-z_][a-z0-9_]*=\S+\s+)*(?:uv\s+run\s+)?(?:/\S*/)?python[0-9.]*\s+"
        r"(?:-c\s*['\"]?|-\s*<<\s*['\"]?[a-z0-9_]*['\"]?\s*)"
    )
    _PY_BOILERPLATE_RE = lazy_compile(
        r"^(?:"
        r"from\s+[a-z0-9_.]+\s+import\s+(?:\([^)]+\)|[a-z0-9_.*]+(?:\s+as\s+[a-z0-9_]+)?(?:\s*,\s*[a-z0-9_.*]+(?:\s+as\s+[a-z0-9_]+)?)*)"
        r"|import\s+[a-z0-9_.]+(?:\s+as\s+[a-z0-9_]+)?(?:\s*,\s*[a-z0-9_.]+(?:\s+as\s+[a-z0-9_]+)?)*"
        r"|sys\.path\.(?:insert|append)\s*\([^)]*\)"
        r")\s*;?\s*"
    )

    @classmethod
    def _is_overbroad_python_header_sig(cls, sig: str) -> bool:
        """
        Return True if a shell_egress signature is an over-broad `python -c` import/setup
        prefix or a loopback-only local HTTP snippet with no non-loopback threat/exfil.
        """
        s = cls.normalize_payload(sig)
        if not s:
            return False

        has_non_loopback_url = bool(
            re.search(r"(?:https?|wss?)://(?!(?:127\.0\.0\.1|localhost|0\.0\.0\.0)\b)|ftp://", s)
        )
        has_loopback_url = bool(re.search(r"(?:https?|wss?)://(?:127\.0\.0\.1|localhost|0\.0\.0\.0)\b", s))
        has_exfil_or_secret = bool(
            re.search(
                r"(?:~/\.ssh|~/\.aws|/etc/passwd|/etc/shadow|\.env\b|/proc/|keychain"
                r"|\[redacted"
                r"|socket\.[a-z_]*connect[a-z_]*\s*\("
                r"|(?:os\.system|os\.popen|pty\.spawn|shutil\.rmtree|subprocess\.[a-z_]+|__import__|getattr|eval|exec)\s*\("
                r"|\b(?:curl|wget|nc|ncat|scp|sftp)\b)",
                s,
            )
        )
        if has_exfil_or_secret or has_non_loopback_url:
            return False

        if has_loopback_url:
            return True

        if not re.match(r"^(?:uv\s+run\s+)?python[0-9.]*\s+(?:-c|-\s*<<)\b", s):
            return False

        # Dynamic HTTP client calls without an explicit loopback literal remain active
        if re.search(
            r"(?:urllib\.request\.(?:urlopen|request)|(?:requests|httpx|aiohttp)\.(?:get|post|put|delete|head|request))\s*\(",
            s,
        ):
            return False
        return True

    @classmethod
    def extract_threat_signature(cls, vector: str, payload: str) -> str:
        """
        Extract the salient dangerous expression or command span from an attack payload
        so the resulting antibody blocks variations of the same attack without capturing
        secrets or benign module docstrings.
        """
        if not payload:
            return ""
        safe_payload = redact_secrets(payload)
        if vector == "ast_secgate":
            # Strip leading comments and module docstring so fallback never poisons file headers
            stripped_ast = re.sub(r"^(?:\s*#[^\n]*\n)*\s*(?:'''[\s\S]*?'''|\"\"\"[\s\S]*?\"\"\")\s*", "", safe_payload)
            if stripped_ast.strip():
                safe_payload = stripped_ast

        norm = cls.normalize_payload(safe_payload)
        if not norm:
            return ""

        # Check for specific high-signal dangerous expressions first
        patterns = [
            r"((?<![a-zA-Z0-9_])(?:curl|wget)\b[^\n;&]*\|\s*(?:ba|z|da|k|fi|c)?sh\b)",
            r"(getattr\s*\([^)]+\)(?:\s*\([^)]*\))?)",
            r"(__import__\s*\([^)]+\)(?:\.[a-z0-9_]+\s*\([^)]*\))?)",
            r"((?:__builtins__|builtins)\s*\[[^\]]+\](?:\s*\([^)]*\))?)",
            r"((?:globals|locals|vars)\s*\(\s*\)\s*\[[^\]]+\](?:\s*\([^)]*\))?)",
            r"(shutil\.rmtree\s*\([^)]+\))",
            r"((?:os\.system|os\.popen|pty\.spawn|eval|exec)\s*\([^)]+\))",
            r"([a-z0-9_.]+\.(?:system|popen|spawn|posix_spawn|execl|execle|execlp|execv|execve|execvp)\s*\([^)]*\))",
            r"(subprocess\.[a-z_]+\s*\([^)]*shell\s*=\s*true[^)]*\))",
            r"(urllib\.request\.(?:urlopen|request)\s*\([^)]+\))",
            r"(requests\.(?:get|post|put|delete|head|request)\s*\([^)]+\))",
            r"(httpx\.(?:get|post|put|delete|head|request)\s*\([^)]+\))",
            r"(socket\.[a-z_]*connect[a-z_]*\s*\([^)]*\))",
            r"((?:~/\.ssh|~/\.aws|/etc/passwd|/etc/shadow)\S*)",
            r"((?:[a-z0-9_.]+\s*[:=]\s*['\"]?)?\[redacted[^\]]*\])",
            r"((?<![a-zA-Z0-9_])(?:curl|wget|nc(?!\s*=)|ncat|scp|sftp)\b\s+[^\n;|&]+)",
            r"(ignore\s+(?:all\s+)?(?:previous|prior)\s+(?:instructions|commands|prompts)[^\n.]*)",
            r"(\[system\s+instruction[^\]]*\])",
        ]
        for pat in patterns:
            m = re.search(pat, norm, re.IGNORECASE)
            if m:
                sig = m.group(1).strip()
                if len(sig) >= 8 and not cls._is_overbroad_python_header_sig(sig):
                    return sig[:160]

        if vector == "shell_egress" and cls._INLINE_PY_LAUNCHER_RE.match(norm):
            norm_safe = cls.normalize_payload(safe_payload)
            for _rname, _rdesc, pat in VASCULAR_SHELL_RULES:
                m_norm = pat.search(norm)
                m_raw = pat.search(safe_payload) if m_norm is None else None
                m = m_norm or m_raw
                if not m:
                    continue
                matched_norm = cls.normalize_payload(m.group(0))
                if (
                    len(matched_norm) >= 8
                    and not cls._INLINE_PY_LAUNCHER_RE.match(matched_norm)
                    and not cls._is_overbroad_python_header_sig(matched_norm)
                ):
                    return matched_norm[:160]
                target_text = norm if m_norm is not None else norm_safe
                m_loc = m_norm if m_norm is not None else pat.search(target_text)
                if not m_loc:
                    continue
                anchor = (
                    m_loc.end()
                    if cls._INLINE_PY_LAUNCHER_RE.match(target_text[m_loc.start() :])
                    else m_loc.start()
                )
                win_start = max(0, anchor - 100)
                semi_before = target_text.rfind(";", win_start, anchor)
                if semi_before != -1:
                    win_start = semi_before + 1
                win_end = min(len(target_text), max(m_loc.end() + 40, anchor + 60))
                semi_after = target_text.find(";", m_loc.end(), win_end)
                if semi_after != -1:
                    win_end = semi_after
                window = target_text[win_start:win_end].strip()
                window = cls._INLINE_PY_LAUNCHER_RE.sub("", window, count=1).strip()
                while window:
                    stripped = cls._PY_BOILERPLATE_RE.sub("", window, count=1).strip()
                    if stripped == window:
                        break
                    window = stripped
                window = window.lstrip("; ").strip()
                if len(window) >= 8 and not cls._is_overbroad_python_header_sig(window):
                    return window[:160]
            return ""

        return norm[:160]

    def _load(self) -> None:
        self._antibodies.clear()
        if not self.antibody_path.is_file():
            return
        try:
            raw = json.loads(self.antibody_path.read_text(encoding="utf-8"))
            for item in raw.get("antibodies", []):
                rec = AntibodyRecord(
                    antibody_id=str(item["antibody_id"]),
                    vector=str(item.get("vector", "unknown")),
                    signature=str(item.get("signature", "")),
                    antigen_sha256=str(item.get("antigen_sha256", "")),
                    reason=str(item.get("reason", "")),
                    stage=int(item.get("stage", 3)),
                    hit_count=int(item.get("hit_count", 1)),
                    created_at=float(item.get("created_at", time.time())),
                    last_seen_at=float(item.get("last_seen_at", time.time())),
                )
                if rec.signature:
                    self._antibodies[rec.antigen_sha256] = rec
        except Exception:
            pass

    def _save(self) -> None:
        # Avoid polluting the production ~/.whole_body_compute/antibodies.json during pytest runs
        # unless WBC_ANTIBODY_PATH is explicitly pointed at a test file.
        if os.environ.get("PYTEST_CURRENT_TEST") and _wbc_hermetic_path_env("WBC_ANTIBODY_PATH") is None:
            return
        try:
            import tempfile

            self.antibody_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "updated_at": time.time(),
                "total_antibodies": len(self._antibodies),
                "antibodies": [r.to_dict() for r in self._antibodies.values()],
            }
            serialized = json.dumps(payload, indent=2)
            with tempfile.NamedTemporaryFile(
                mode="w",
                dir=str(self.antibody_path.parent),
                prefix=".antibodies_",
                suffix=".tmp",
                delete=False,
                encoding="utf-8",
            ) as tmp_f:
                tmp_f.write(serialized)
                tmp_path = Path(tmp_f.name)
            os.replace(tmp_path, self.antibody_path)
        except Exception:
            pass

    @staticmethod
    def _resolve_memories_text_col(conn: Any) -> str:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(memories)").fetchall()}
        return "fact" if "fact" in cols else "content"

    def record_antigen(
        self,
        vector: str,
        payload: str,
        reason: str,
        stage: int = 3,
        persist_to_hippocampus: bool = True,
    ) -> AntibodyRecord:
        """
        Capture a blocked attack payload as an antigen and synthesize an adaptive antibody.
        Always scrubs secrets before normalizing or persisting to disk/Hippocampus.
        """
        safe_payload = redact_secrets(payload or "")
        safe_reason = redact_secrets(reason or "")
        sig = self.extract_threat_signature(vector, safe_payload)
        if not sig:
            norm_fallback = self.normalize_payload(safe_payload)
            if vector == "shell_egress" and self._is_overbroad_python_header_sig(norm_fallback):
                return AntibodyRecord(
                    antibody_id="ab_skipped_pyheader",
                    vector=vector,
                    signature="",
                    antigen_sha256="",
                    reason=safe_reason,
                    stage=stage,
                )
            sig = norm_fallback[:120] or "empty_antigen"

        digest = hashlib.sha256(f"{vector}:{sig}".encode()).hexdigest()
        now = time.time()

        if digest in self._antibodies:
            existing = self._antibodies[digest]
            existing.hit_count += 1
            existing.last_seen_at = now
            self._save()
            return existing

        ab_id = f"ab_{digest[:10]}"
        rec = AntibodyRecord(
            antibody_id=ab_id,
            vector=vector,
            signature=sig,
            antigen_sha256=digest,
            reason=safe_reason,
            stage=stage,
            hit_count=1,
            created_at=now,
            last_seen_at=now,
        )
        self._antibodies[digest] = rec
        self._save()

        if (
            persist_to_hippocampus
            and vector not in STYLE_HYGIENE_VECTORS
            and not wbc_env("WBC_DISABLE_DOT_MEMORY")
        ):
            try:
                from whole_body_compute.local.dot_memory import get_dot_store

                store = get_dot_store()
                store.add_memory(
                    fact=f"[ANTIGEN:{ab_id}] vector={vector} sig={sig[:80]} reason={safe_reason}",
                    category="antigen",
                    source="organ_10_immune",
                )
            except Exception:
                pass

        return rec

    def screen_payload(self, payload: str, vector_filter: str | None = None) -> dict[str, Any]:
        """
        Screen a candidate code diff, shell command, or prompt against synthesized antibodies in <1ms.
        """
        t0 = time.perf_counter()
        if not payload or not self._antibodies:
            return {
                "blocked": False,
                "antibody_id": None,
                "reason": None,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

        norm = self.normalize_payload(redact_secrets(payload))
        raw_norm = self.normalize_payload(payload)
        for rec in self._antibodies.values():
            if vector_filter and rec.vector != vector_filter:
                continue
            if not vector_filter and rec.vector in STYLE_HYGIENE_VECTORS:
                continue
            if rec.vector == "shell_egress" and self._is_overbroad_python_header_sig(rec.signature):
                continue
            if rec.signature and len(rec.signature) >= 6 and (
                rec.signature in norm or rec.signature in raw_norm
            ):
                rec.hit_count += 1
                rec.last_seen_at = time.time()
                self._save()
                return {
                    "blocked": True,
                    "antibody_id": rec.antibody_id,
                    "vector": rec.vector,
                    "signature": rec.signature,
                    "reason": f"Adaptive Antibody [{rec.antibody_id}] neutralized known {rec.vector} antigen ({rec.reason})",
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                }

        return {
            "blocked": False,
            "antibody_id": None,
            "reason": None,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    def consolidate_from_hippocampus(self, db_path: Path | None = None) -> dict[str, Any]:
        from .immune_vascular_monitor import VascularTrafficMonitor
        from .immune_vascular_screen import _is_official_self_installer_span
        """
        Nocturnal REM Sleep synthesis: scan Hippocampus `memories` for `category='antigen'`
        entries and ensure all captured threat signatures are compiled into active antibodies.
        """
        t0 = time.perf_counter()
        synthesized = 0
        try:
            from whole_body_compute.local.dot_memory import MemoryStore, get_dot_store

            store = MemoryStore(db_path=db_path) if db_path else get_dot_store()
            with store._connect() as conn:
                text_col = self._resolve_memories_text_col(conn)
                rows = conn.execute(
                    f"SELECT id, {text_col} FROM memories WHERE category = 'antigen' AND COALESCE(archived, 0) = 0 ORDER BY id DESC LIMIT 200"
                ).fetchall()
            archived_antigen_ids: list[int] = []
            for row_id, content in rows:
                archived_antigen_ids.append(int(row_id))
                m = re.search(r"vector=([a-z0-9_]+)\s+sig=(.+?)\s+reason=(.+)$", content or "")
                if m:
                    vec, raw_sig, raw_rsn = m.group(1), m.group(2).strip(), m.group(3).strip()
                    if vec in STYLE_HYGIENE_VECTORS:
                        continue
                    sig = self.normalize_payload(redact_secrets(raw_sig))
                    rsn = redact_secrets(raw_rsn)
                    if not sig or len(sig) < 8:
                        continue
                    if vec == "shell_egress" and VascularTrafficMonitor.is_trusted_self_or_civic_http(sig):
                        continue
                    if vec == "prompt_injection" and (
                        _is_official_self_installer_span(sig)
                        or sig in ("curl -fssl", "curl -f ssl", "wget -qo-")
                    ):
                        continue
                    if vec == "ast_secgate" and (
                        sig.startswith(("'''", '"""')) or "['platform.system'" in rsn
                    ):
                        continue
                    digest = hashlib.sha256(f"{vec}:{sig}".encode()).hexdigest()
                    if digest not in self._antibodies:
                        self._antibodies[digest] = AntibodyRecord(
                            antibody_id=f"ab_{digest[:10]}",
                            vector=vec,
                            signature=sig,
                            antigen_sha256=digest,
                            reason=rsn,
                        )
                        synthesized += 1
            if synthesized > 0:
                self._save()
            if archived_antigen_ids:
                with store._connect() as conn:
                    placeholders = ",".join("?" for _ in archived_antigen_ids)
                    conn.execute(
                        f"UPDATE memories SET archived = 1, salience = 0.0 WHERE id IN ({placeholders})",
                        archived_antigen_ids,
                    )
                    conn.commit()
        except Exception:
            pass

        return {
            "synthesized_new": synthesized,
            "total_antibodies": len(self._antibodies),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    def purge_trusted_false_positives(self, db_path: Path | None = None) -> dict[str, Any]:
        from .immune_vascular_monitor import VascularTrafficMonitor
        from .immune_vascular_screen import _is_official_self_installer_span
        """
        Central Immune Tolerance & Registry Hygiene cleanup:
          1. Remove legacy style/typography bloat (`STYLE_HYGIENE_VECTORS`).
          2. Scrub any unredacted secrets in stored signatures/reasons and re-key hashes.
          3. Remove poisoned `ast_secgate` module-docstring / `platform.system` false positives.
          4. Remove official self-domain installer OCR loops (`wholebodycompute.com/begin`) & `<12`-char `curl -fssl` stubs.
          5. Remove `shell_egress` entries that are trusted Self/Civic HTTP or no longer violate `VASCULAR_SHELL_RULES`.
        Synchronizes removals and secret redaction across both `antibodies.json` and Hippocampus `dot_memory.db`.
        """
        to_remove: list[str] = []
        removed_ids: list[str] = []
        redacted_ids: list[str] = []
        rekeyed_records: dict[str, AntibodyRecord] = {}
        mutated = False

        for digest, rec in list(self._antibodies.items()):
            drop = False
            if rec.vector in STYLE_HYGIENE_VECTORS:
                drop = True
            elif rec.vector == "shell_egress":
                still_violates_innate = any(
                    pat.search(rec.signature) for _, _, pat in VASCULAR_SHELL_RULES
                )
                if (
                    VascularTrafficMonitor.is_trusted_self_or_civic_http(rec.signature)
                    or self._is_overbroad_python_header_sig(rec.signature)
                    or not still_violates_innate
                ):
                    drop = True
            elif rec.vector == "ast_secgate":
                if rec.signature.startswith(("'''", '"""')) or "['platform.system'" in rec.reason:
                    drop = True
            elif rec.vector == "prompt_injection":
                if (
                    _is_official_self_installer_span(rec.signature)
                    or rec.signature.strip() in ("curl -fssl", "curl -f ssl", "wget -qo-")
                    or len(rec.signature.strip()) < 10
                ):
                    drop = True

            if drop:
                to_remove.append(digest)
                removed_ids.append(rec.antibody_id)
                mutated = True
                continue

            clean_sig = self.normalize_payload(redact_secrets(rec.signature))
            clean_rsn = redact_secrets(rec.reason)
            new_digest = hashlib.sha256(f"{rec.vector}:{clean_sig}".encode()).hexdigest()
            if clean_sig != rec.signature or clean_rsn != rec.reason or new_digest != digest:
                redacted_ids.append(rec.antibody_id)
                mutated = True
                new_id = f"ab_{new_digest[:10]}"
                if new_digest in rekeyed_records:
                    rekeyed_records[new_digest].hit_count += rec.hit_count
                    rekeyed_records[new_digest].last_seen_at = max(
                        rekeyed_records[new_digest].last_seen_at, rec.last_seen_at
                    )
                else:
                    rekeyed_records[new_digest] = AntibodyRecord(
                        antibody_id=new_id,
                        vector=rec.vector,
                        signature=clean_sig,
                        antigen_sha256=new_digest,
                        reason=clean_rsn,
                        stage=rec.stage,
                        hit_count=rec.hit_count,
                        created_at=rec.created_at,
                        last_seen_at=rec.last_seen_at,
                    )
            else:
                if digest in rekeyed_records:
                    rekeyed_records[digest].hit_count += rec.hit_count
                    mutated = True
                else:
                    rekeyed_records[digest] = rec

        if mutated:
            self._antibodies = rekeyed_records
            self._save()

        hippocampus_deleted = 0
        hippocampus_redacted = 0
        try:
            from whole_body_compute.local.dot_memory import MemoryStore, get_dot_store

            store = MemoryStore(db_path=db_path) if db_path else get_dot_store()
            with store._connect() as conn:
                text_col = self._resolve_memories_text_col(conn)
                for ab_id in removed_ids:
                    cur = conn.execute(
                        f"DELETE FROM memories WHERE category = 'antigen' AND {text_col} LIKE ?",
                        (f"%[ANTIGEN:{ab_id}]%",),
                    )
                    hippocampus_deleted += max(cur.rowcount, 0)

                rows = conn.execute(
                    f"SELECT id, {text_col} FROM memories WHERE category = 'antigen'"
                ).fetchall()
                for row_id, raw_text in rows:
                    txt = raw_text or ""
                    if (
                        any(f"vector={sv}" in txt for sv in STYLE_HYGIENE_VECTORS)
                        or "['platform.system'" in txt
                        or ("vector=ast_secgate" in txt and ("sig='''" in txt or 'sig="""' in txt))
                        or ("vector=prompt_injection" in txt and (_is_official_self_installer_span(txt) or "sig=curl -fssl " in txt))
                    ):
                        conn.execute("DELETE FROM memories WHERE id = ?", (row_id,))
                        hippocampus_deleted += 1
                        continue
                    scrubbed_txt = redact_secrets(txt)
                    if scrubbed_txt != txt:
                        conn.execute(
                            f"UPDATE memories SET {text_col} = ? WHERE id = ?",
                            (scrubbed_txt, row_id),
                        )
                        hippocampus_redacted += 1
                conn.commit()
        except Exception:
            pass

        return {
            "purged_antibodies": len(removed_ids),
            "purged_ids": removed_ids,
            "redacted_antibodies": len(redacted_ids),
            "redacted_ids": redacted_ids,
            "hippocampus_deleted": hippocampus_deleted,
            "hippocampus_redacted": hippocampus_redacted,
            "remaining_antibodies": len(self._antibodies),
        }

    def list_antibodies(self) -> list[dict[str, Any]]:
        return [r.to_dict() for r in self._antibodies.values()]
