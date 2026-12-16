"""Core constants, datatypes, lazy NumPy loader, and pure helpers for SpinalReflexGate."""

from __future__ import annotations

import functools
import logging
import math
import os
import re
import shlex
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from whole_body_compute.procedural_telemetry import get_wbc_data_dir


def _facade_attr(name: str, default: Any) -> Any:
    """Resolve an attribute via the `reflex_gate` facade when monkeypatched in tests."""
    facade = sys.modules.get("whole_body_compute.local.reflex_gate")
    if facade is not None and name in facade.__dict__:
        return facade.__dict__[name]
    return default


def _ensure_numpy_site_packages() -> None:
    try:
        import numpy  # noqa: F401
        return
    except ModuleNotFoundError:
        pass
    py_ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    candidates = [
        Path(os.path.abspath(sys.executable)).parent.parent / "lib" / py_ver / "site-packages",
        Path(sys.prefix) / "lib" / py_ver / "site-packages",
        Path(sys.base_prefix) / "lib" / py_ver / "site-packages",
    ]
    for cand in candidates:
        if cand.is_dir() and str(cand) not in sys.path:
            sys.path.append(str(cand))


_NUMPY_LOAD_LOCK = threading.Lock()


class _LazyNumpy:
    """Defer heavy `import numpy` (~28ms) until first numeric attribute access."""

    def __getattr__(self, name: str) -> Any:
        facade = sys.modules.get("whole_body_compute.local.reflex_gate")
        if facade is not None:
            f_np = facade.__dict__.get("np")
            if f_np is not None and not isinstance(f_np, _LazyNumpy):
                return getattr(f_np, name)
        with _NUMPY_LOAD_LOCK:
            existing = globals().get("np")
            if existing is not None and not isinstance(existing, _LazyNumpy):
                return getattr(existing, name)
            _ensure_numpy_site_packages()
            import numpy as _real_np

            globals()["np"] = _real_np
            if facade is not None:
                f_np = facade.__dict__.get("np")
                if f_np is None or isinstance(f_np, _LazyNumpy):
                    facade.__dict__["np"] = _real_np
            return getattr(_real_np, name)


np: Any = _LazyNumpy()

logger = logging.getLogger("whole_body_compute.local.reflex_gate")

DEFAULT_EMBED_DIM = 768
NUM_STRUCTURAL_FEATURES = 8
TOTAL_FEATURE_DIM = DEFAULT_EMBED_DIM + NUM_STRUCTURAL_FEATURES
SQLITE_BUSY_TIMEOUT_MS = 30_000
_MAX_LOCK_RETRIES = 6

# Constitutional firewall: security-critical gates must remain 100% deterministic.
FORBIDDEN_SECURITY_GATE_TOKENS = (
    "secgate",
    "secret",
    "redact",
    "apfs",
    "cow",
    "sandbox",
    "destructive",
    "security",
    "auth",
    "permission",
)

STATE_SHADOW = "SHADOW"
STATE_GRADUATED = "GRADUATED"
STATE_TRIPPED = "TRIPPED"

REGISTERED_REFLEX_GATES = (
    ("recon_scout_sufficiency", "awaiting live scout turns"),
    ("read_autoslice_window", "awaiting auto-sliced file reads"),
    ("stdout_compaction", "awaiting ambiguous shell stdout turns"),
    ("foveal_hands_chain", "awaiting foveal hands chain turns"),
    ("single_file_edit_offload", "awaiting single-file edit offload turns"),
    ("context_snowball_guard", "awaiting >100K ctx / >=30-turn root sessions"),
    ("monolith_read_recon_gate", "awaiting >=10 read_file sessions or >300L monolith reads"),
    ("local_edit_test_promotion", "awaiting <=40L single-file edit & local-qa loop promotion turns"),
)

# Authoritative mapping from each registered SpinalReflexGate base `gate_id` to its
# `shield_savings_ledger` `event_type`s and organ label. Multiple gates may share an organ
# (e.g. `monolith_read_recon_gate` and `read_autoslice_window` both attribute to `ast_slice_gate`),
# so consumers MUST NOT double-count shared organ totals into headline savings.
REFLEX_GATE_LEDGER_ATTRIBUTION: dict[str, dict[str, Any]] = {
    "recon_scout_sufficiency": {
        "event_types": ("local_metal_scout",),
        "organ": "local_metal_scout",
    },
    "read_autoslice_window": {
        "event_types": ("ast_slice_gate",),
        "organ": "ast_slice_gate",
    },
    "monolith_read_recon_gate": {
        "event_types": ("ast_slice_gate",),
        "organ": "ast_slice_gate",
    },
    "stdout_compaction": {
        "event_types": ("command_reflex", "stdout_compaction"),
        "organ": "command_reflex",
    },
    "foveal_hands_chain": {
        "event_types": ("eyes_foveal_dom", "hands_ax_act", "hands_tactile"),
        "organ": "eyes+hands",
    },
    "single_file_edit_offload": {
        "event_types": ("local_edit_offload", "local_metal_implement", "local_dev_offload"),
        "organ": "local_edit_offload",
    },
    "context_snowball_guard": {
        "event_types": ("context_snowball_guard", "subagent_context_offload"),
        "organ": "context_snowball_guard",
    },
    "local_edit_test_promotion": {
        "event_types": ("local_edit_test_promotion", "local_qa_loop"),
        "organ": "local_edit_test_promotion",
    },
}


def get_reflex_gate_ledger_attribution(gate_id: str) -> dict[str, Any]:
    """Return `shield_savings_ledger` attribution metadata for a SpinalReflexGate `gate_id`.

    Backend suffixes (e.g. `@apple_ane`) are stripped before lookup. If two or more registered
    gates map to any overlapping `event_type`, `shared_organ` is True and `shared_with` lists
    the sibling base gate IDs so ROI tables can mark shared organs without double-counting.
    """
    base_id = str(gate_id or "").strip().split("@", 1)[0]
    spec = REFLEX_GATE_LEDGER_ATTRIBUTION.get(base_id)
    if spec is None:
        return {
            "base_gate_id": base_id,
            "event_types": (base_id,) if base_id else (),
            "organ": base_id or "unknown",
            "shared_organ": False,
            "shared_with": (),
        }
    ev_types = tuple(spec.get("event_types") or ())
    ev_set = set(ev_types)
    siblings = tuple(
        sorted(
            other_id
            for other_id, other_spec in REFLEX_GATE_LEDGER_ATTRIBUTION.items()
            if other_id != base_id and (ev_set & set(other_spec.get("event_types") or ()))
        )
    )
    return {
        "base_gate_id": base_id,
        "event_types": ev_types,
        "organ": str(spec.get("organ") or (ev_types[0] if ev_types else base_id)),
        "shared_organ": bool(siblings),
        "shared_with": siblings,
    }


# Soft, recoverable gates can graduate at 0.89 CV accuracy (with <= 0.05 false_local_rate);
# hard/destructive gates retain the strict self.cv_threshold (default 0.95).
SOFT_GATE_CV_THRESHOLDS: dict[str, float] = {
    "read_autoslice_window": 0.89,
    "recon_scout_sufficiency": 0.89,
    "context_snowball_guard": 0.89,
    "monolith_read_recon_gate": 0.89,
    "local_edit_test_promotion": 0.89,
}

STDOUT_SHADOW_AUDIT_INTERVAL = 4
SURGICAL_POST_SCOUT_MAX_LINES = 160

_REFLEX_SHADOW_TASK_MAP: dict[str, str] = {
    "read_autoslice_window": "reflex_read_pinpoint",
    "monolith_read_recon_gate": "reflex_read_pinpoint",
    "stdout_compaction": "reflex_stdout_compaction",
    "recon_scout_sufficiency": "reflex_shell_recon",
}

_REFLEX_SHADOW_DEFAULTS: dict[str, dict[str, float | int]] = {
    "reflex_read_pinpoint": {
        "default_raw_tokens": 1800,
        "digest_tokens": 550,
        "cloud_counterfactual_s": 1.2,
        "retry_penalty_s": 2.5,
        "latency_ms": 1.5,
        "sla_ms": 500.0,
    },
    "reflex_stdout_compaction": {
        "default_raw_tokens": 2000,
        "digest_tokens": 550,
        "cloud_counterfactual_s": 1.4,
        "retry_penalty_s": 2.8,
        "latency_ms": 3.0,
        "sla_ms": 500.0,
    },
    "reflex_shell_recon": {
        "default_raw_tokens": 2400,
        "digest_tokens": 450,
        "cloud_counterfactual_s": 1.5,
        "retry_penalty_s": 3.0,
        "latency_ms": 25.0,
        "sla_ms": 1500.0,
    },
}

_VERBOSE_FLAG_RE = re.compile(
    r"(?:^|\s)(?:-[A-Za-z]*v[A-Za-z]*|--verbose|--tb=long|--tb=native|--full-trace|--nocapture)(?:\s|$|=)"
)
_AIRLOCK_BLOB_CMD_RE = re.compile(r"--blob(?:=|\s+)([A-Za-z0-9_-]{6,32})")
_TEST_REPO_KEY_RE = re.compile(
    r"^(?:"
    r"test_[A-Za-z0-9_]*\d+|"
    r"pytest-[A-Za-z0-9_.-]+|"
    r"_pytest|"
    r"tmp(?:[A-Za-z0-9_]{4,})?|"
    r"-private-tmp-.*|"
    r"(?:dja|sym|mpl|pyl|req|sea|xar)\d+_t\d+|"
    r"swe-\d+_.*|"
    r"arm_(?:vanilla|local|wbc)|"
    r"live_probe_.*|"
    r"gauntlet\d+|"
    r"wbc_claude_.*|"
    r"lme\d+|"
    r"[a-z]+_(?:swe\d+|lme\d+|arch-\d+|lien-\d+|hard-.*|mpl\d+)"
    r")$"
)
_EPHEMERAL_PATH_PREFIXES = ("/tmp/", "/private/tmp/", "/var/folders/")


def _is_ephemeral_repo_key(repo_key: str) -> bool:
    if not repo_key or repo_key == "__global__":
        return False
    return bool(_TEST_REPO_KEY_RE.match(repo_key))


_STRIP_SHELL_FLAGS_TOKENS = {
    "-q",
    "-qq",
    "--quiet",
    "-v",
    "-vv",
    "-vvv",
    "--verbose",
    "--tb=short",
    "--tb=long",
    "--tb=line",
    "--tb=native",
    "--tb=no",
    "--tb=auto",
    "--full-trace",
    "--nocapture",
    "-s",
}

FOVEAL_HANDS_CHAIN_EVENT_TYPES = ("eyes_foveal_dom", "hands_ax_act", "hands_tactile")


def has_verbose_shell_flags(command: str) -> bool:
    """Return True if a shell command includes explicit verbose / full-trace flags."""
    if not command:
        return False
    return bool(_VERBOSE_FLAG_RE.search(command))


def extract_airlock_blob_id(command: str) -> str:
    """Extract `--blob <id>` from a shell command (e.g. `body immune --blob <id> --lines 1:50`)."""
    if not command or "--blob" not in command:
        return ""
    m = _AIRLOCK_BLOB_CMD_RE.search(command)
    return m.group(1) if m else ""


def normalize_shell_command_signature(command: str) -> str:
    """
    Canonicalize a test/build shell command by stripping verbosity/traceback flags so a
    subsequent `-v` / `--tb=long` / `--full-trace` retry matches the original command.
    """
    raw = (command or "").strip()
    if not raw:
        return ""
    try:
        tokens = shlex.split(raw)
    except ValueError:
        tokens = raw.split()

    cleaned: list[str] = []
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok == "--" and idx + 1 < len(tokens):
            idx += 1
            continue
        if tok in _STRIP_SHELL_FLAGS_TOKENS:
            idx += 1
            continue
        if tok == "--tb" and idx + 1 < len(tokens):
            idx += 2
            continue
        if tok.startswith("--tb="):
            idx += 1
            continue
        if re.fullmatch(r"-[A-Za-z]{2,}", tok) and ("v" in tok or "q" in tok):
            rem = "".join(ch for ch in tok[1:] if ch not in ("v", "q"))
            if rem:
                cleaned.append(f"-{rem}")
            idx += 1
            continue
        cleaned.append(tok)
        idx += 1
    return " ".join(cleaned).strip().lower()


def _assert_non_security_gate(gate_id: str) -> str:
    normalized = (gate_id or "").strip().lower()
    if not normalized:
        raise ValueError("gate_id must be a non-empty string")
    for token in FORBIDDEN_SECURITY_GATE_TOKENS:
        if token in normalized:
            raise ValueError(
                f"Constitutional firewall: '{gate_id}' appears security-related ({token!r}); "
                "SpinalReflexGate is restricted to soft compute/token routing."
            )
    return normalized


def _scalar_sigmoid(z: float) -> float:
    if z <= -30.0:
        return 1.0 / (1.0 + math.exp(30.0))
    if z >= 30.0:
        return 1.0 / (1.0 + math.exp(-30.0))
    return 1.0 / (1.0 + math.exp(-z))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    clipped = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


@dataclass(frozen=True)
class StructuralSignals:
    """8 bounded structural scalars in [0.0, 1.0] paired with the text embedding."""

    file_lines: int = 0
    symbol_count: int = 0
    exact_symbol_mention: bool = False
    recently_edited: bool = False
    is_test_or_log: bool = False
    ram_pressure: float = 0.0
    thermal_pressure: float = 0.0
    turn_depth: int = 0

    def to_vector(self) -> np.ndarray:
        log_lines = min(1.0, math.log1p(max(0, self.file_lines)) / 10.0)
        denom = max(1.0, self.file_lines / 20.0)
        sym_density = min(1.0, max(0.0, float(self.symbol_count)) / denom)
        return np.array(
            [
                log_lines,
                sym_density,
                1.0 if self.exact_symbol_mention else 0.0,
                1.0 if self.recently_edited else 0.0,
                1.0 if self.is_test_or_log else 0.0,
                min(1.0, max(0.0, float(self.ram_pressure))),
                min(1.0, max(0.0, float(self.thermal_pressure))),
                min(1.0, max(0.0, float(self.turn_depth)) / 20.0),
            ],
            dtype=np.float32,
        )


def build_hybrid_features(
    embedding: np.ndarray,
    signals: StructuralSignals | None = None,
    embed_dim: int = DEFAULT_EMBED_DIM,
) -> np.ndarray:
    """Combine L2-normalized embedding with 8 bounded structural scalars."""
    vec = np.asarray(embedding, dtype=np.float32).ravel()
    if vec.shape[0] != embed_dim:
        raise ValueError(f"Expected embedding dim {embed_dim}, got {vec.shape[0]}")
    norm = float(np.linalg.norm(vec))
    emb_norm = (vec / norm).astype(np.float32) if norm > 0.0 else np.zeros(embed_dim, dtype=np.float32)
    struct_vec = (signals or StructuralSignals()).to_vector()
    return np.concatenate([emb_norm, struct_vec]).astype(np.float32)


@dataclass
class ReflexDecision:
    gate_id: str
    repo_key: str
    state: str
    use_local: bool
    should_run_teacher: bool
    probability: float
    is_canary: bool
    reason: str
    latency_ms: float = 0.0


@dataclass
class GateMetrics:
    gate_id: str
    repo_key: str
    state: str
    sample_count: int
    cv_accuracy: float
    false_local_rate: float
    consecutive_misses: int
    rolling_audit_accuracy: float


@functools.lru_cache(maxsize=256)
def _resolve_repo_key_for_dir(dir_str: str) -> str:
    path_cls = _facade_attr("Path", Path)
    p = path_cls(dir_str).resolve()
    p_str = str(p)
    if any(p_str.startswith(prefix) for prefix in _EPHEMERAL_PATH_PREFIXES) or "/.gemini/antigravity/brain/" in p_str:
        return "__global__"
    for parent in (p, *p.parents):
        if (parent / ".git").exists():
            name = parent.name or "__global__"
            return "__global__" if _is_ephemeral_repo_key(name) else name
    return "__global__"


def resolve_repo_key(target_path: str) -> str:
    """Derive a stable, lightweight repo identifier from a file path without git subprocesses."""
    if not target_path:
        return "__global__"
    path_cls = _facade_attr("Path", Path)
    p = path_cls(target_path)
    dir_key = str(p if p.is_dir() else p.parent)
    return _resolve_repo_key_for_dir(dir_key)


def _facade_wbc_data_dir() -> Path:
    fn = _facade_attr("get_wbc_data_dir", get_wbc_data_dir)
    return fn()
