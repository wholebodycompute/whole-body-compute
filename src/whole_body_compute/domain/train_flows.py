"""Deterministic zero-token desktop flow compiler, runner, and heal-capsule emitter (`body train` v1).

Compiles verified agent transcripts, shell logs, or `PalWorkflow` YAML files into portable
JSON flow specs under `.wbc/flows/<name>.json`, and replays them deterministically via
`body eyes` and `body hands` at 0 LLM tokens and $0.00 cost.
"""

from __future__ import annotations

import ast
import contextlib
import difflib
import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from whole_body_compute.core.env import wbc_path_env

if TYPE_CHECKING:
    from typing_extensions import Self

DEFAULT_FLOWS_DIR = Path(".wbc") / "flows"
SCHEMA_VERSION = 1
PAID_TIERS = frozenset({"pro", "team", "enterprise"})
FREE_TRAIN_COMPILE_LIMIT = 1
FREE_TRAIN_EXPORT_LIMIT = 1
MAX_TRAIN_LEDGER_HISTORY = 50


class TrainLicenseGateError(RuntimeError):
    """Raised when a `body train` operation requires Whole Body Compute Pro."""

    def __init__(self, message: str, gate_receipt: dict[str, Any]) -> None:
        super().__init__(message)
        self.gate_receipt = gate_receipt


def _get_default_train_flow_ledger_path() -> Path:
    env_path = wbc_path_env("WBC_TRAIN_LEDGER_PATH")
    if env_path is not None:
        return env_path
    from whole_body_compute.procedural_telemetry import get_wbc_data_dir

    return (get_wbc_data_dir() / "train_flow_ledger.json").expanduser()


def load_train_flow_ledger(ledger_path: Path | None = None) -> dict[str, Any]:
    """Load the persistent Community tier `body train` compile/export quota ledger."""
    path = (
        Path(ledger_path).expanduser()
        if ledger_path is not None
        else _get_default_train_flow_ledger_path()
    )
    if path.is_file():
        with contextlib.suppress(Exception):
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                history = list(data.get("history") or [])[-MAX_TRAIN_LEDGER_HISTORY:]
                return {
                    "compiles_used": max(0, int(data.get("compiles_used", 0))),
                    "exports_used": max(0, int(data.get("exports_used", 0))),
                    "history": history,
                }
    return {"compiles_used": 0, "exports_used": 0, "history": []}


def record_train_flow_usage(
    action: str,
    *,
    flow_name: str,
    output_path: Path | str,
    ledger_path: Path | None = None,
) -> dict[str, Any]:
    """Record a completed `compile` or `export` in `train_flow_ledger.json` (history <= 50)."""
    if action not in ("compile", "export"):
        raise ValueError(f"Unsupported train ledger action: {action!r}")
    path = (
        Path(ledger_path).expanduser()
        if ledger_path is not None
        else _get_default_train_flow_ledger_path()
    )
    current = load_train_flow_ledger(path)
    if action == "compile":
        current["compiles_used"] = int(current.get("compiles_used", 0)) + 1
    else:
        current["exports_used"] = int(current.get("exports_used", 0)) + 1
    history = list(current.get("history") or [])
    history.append(
        {
            "action": action,
            "name": flow_name,
            "output_path": str(output_path),
            "recorded_at": int(time.time()),
        }
    )
    current["history"] = history[-MAX_TRAIN_LEDGER_HISTORY:]
    with contextlib.suppress(Exception):
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".train_ledger_", suffix=".tmp", dir=str(path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(current, indent=2) + "\n")
            Path(tmp_name).replace(path)
        except Exception:
            with contextlib.suppress(OSError):
                Path(tmp_name).unlink()
            raise
    return current


def _resolve_active_tier(license_manager: Any | None = None) -> str:
    from whole_body_compute.license import LicenseManager

    mgr = license_manager if license_manager is not None else LicenseManager()
    tier = str(mgr.get_active_tier() or "community").strip().lower()
    return tier if tier in PAID_TIERS else "community"


def _build_gate_error(
    *,
    feature: str,
    current_tier: str,
    upgrade_nudge: str,
    free_used: int | None = None,
    free_limit: int | None = None,
) -> TrainLicenseGateError:
    from whole_body_compute.license import build_checkout_url

    checkout_url = build_checkout_url("pro", surface="cli_train")
    receipt: dict[str, Any] = {
        "ok": False,
        "gated_by_license": True,
        "feature": feature,
        "current_tier": current_tier,
        "required_tier": "pro",
        "error": upgrade_nudge,
        "upgrade_nudge": upgrade_nudge,
        "checkout_url": checkout_url,
    }
    if free_used is not None:
        receipt["free_used"] = free_used
    if free_limit is not None:
        receipt["free_limit"] = free_limit
    return TrainLicenseGateError(upgrade_nudge, receipt)

_TEMPLATE_RE = re.compile(r"\{\{\s*([a-zA-Z0-9_.-]+)\s*\}\}")
_LOCAL_URL_RE = re.compile(r"^(https?://(?:127\.0\.0\.1|localhost)(?::\d+)?)(/.*)?$", re.IGNORECASE)
_URL_RE = re.compile(r"^https?://\S+$", re.IGNORECASE)
_COMMAND_KEYS = frozenset({"commandline", "command", "cmd", "command_line", "shell_command"})


def slugify_flow_name(name: str) -> str:
    """Convert a flow name into a safe lowercase slug (`[a-z0-9_-]`)."""
    raw = str(name or "").strip()
    if not raw or "/" in raw or "\\" in raw or ".." in raw:
        raise ValueError(f"Invalid flow name: {name!r}")
    slug = re.sub(r"[^a-z0-9_-]+", "-", raw.lower()).strip("-_")
    if not slug:
        raise ValueError(f"Invalid flow name: {name!r}")
    return slug


def resolve_flow_path(name_or_path: str, flows_dir: Path | None = None) -> Path:
    """Resolve a flow name or explicit JSON file path."""
    raw = str(name_or_path or "").strip()
    if not raw:
        raise ValueError("Flow name or path is required")
    candidate = Path(raw)
    if raw.endswith(".json") or candidate.exists():
        return candidate
    base_dir = flows_dir if flows_dir is not None else DEFAULT_FLOWS_DIR
    return base_dir / f"{slugify_flow_name(raw)}.json"


def _validate_flow(flow: Any) -> dict[str, Any]:
    if not isinstance(flow, dict):
        raise TypeError("Flow spec must be a JSON object")
    name = flow.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Flow spec missing non-empty string field 'name'")
    steps = flow.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError("Flow spec must contain a non-empty 'steps' list")
    for idx, step in enumerate(steps):
        if not isinstance(step, dict):
            raise TypeError(f"Flow step {idx} must be a JSON object")
        op = step.get("op")
        if not isinstance(op, str) or not op.strip():
            raise ValueError(f"Flow step {idx} missing non-empty string field 'op'")
    secret_vars = flow.get("secret_vars")
    if secret_vars is not None and (
        not isinstance(secret_vars, list) or not all(isinstance(v, str) and v.strip() for v in secret_vars)
    ):
        raise ValueError("Flow spec 'secret_vars' must be a list of non-empty variable names")
    return flow


def load_flow(path: Path) -> dict[str, Any]:
    """Load and validate a JSON flow spec from disk."""
    flow_path = Path(path)
    if not flow_path.is_file():
        raise FileNotFoundError(f"Flow file not found: {flow_path}")
    data = json.loads(flow_path.read_text(encoding="utf-8"))
    return _validate_flow(data)


def save_flow(flow: dict[str, Any], path: Path) -> Path:
    """Validate and save a JSON flow spec to disk."""
    validated = _validate_flow(flow)
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(validated, indent=2) + "\n", encoding="utf-8")
    return dest


def render_templates(obj: Any, variables: dict[str, str]) -> Any:
    """Recursively replace `{{key}}` placeholders in strings using `variables`.

    Unresolved placeholders are left intact so callers can decide whether they are fatal.
    """
    if isinstance(obj, str):
        def _replace(match: re.Match[str]) -> str:
            key = match.group(1)
            if key in variables:
                return str(variables[key])
            return match.group(0)

        return _TEMPLATE_RE.sub(_replace, obj)
    if isinstance(obj, list):
        return [render_templates(item, variables) for item in obj]
    if isinstance(obj, tuple):
        return tuple(render_templates(item, variables) for item in obj)
    if isinstance(obj, dict):
        return {k: render_templates(v, variables) for k, v in obj.items()}
    return obj


def _find_unresolved_templates(text: str) -> list[str]:
    return _TEMPLATE_RE.findall(text)


def _split_shell_commands(line: str) -> list[str]:
    """Split a shell command line on `&&` or `;` while respecting quotes."""
    parts: list[str] = []
    buf: list[str] = []
    in_single = False
    in_double = False
    escaped = False
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if escaped:
            buf.append(ch)
            escaped = False
            i += 1
            continue
        if ch == "\\" and not in_single:
            buf.append(ch)
            escaped = True
            i += 1
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            buf.append(ch)
            i += 1
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            buf.append(ch)
            i += 1
            continue
        if not in_single and not in_double:
            if ch == ";":
                seg = "".join(buf).strip()
                if seg:
                    parts.append(seg)
                buf = []
                i += 1
                continue
            if ch == "&" and i + 1 < n and line[i + 1] == "&":
                seg = "".join(buf).strip()
                if seg:
                    parts.append(seg)
                buf = []
                i += 2
                continue
        buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _safe_shlex_split(cmd: str) -> list[str]:
    try:
        return shlex.split(cmd)
    except ValueError:
        return cmd.split()


def _extract_flag_value(tokens: list[str], flag: str) -> str | None:
    prefix = f"{flag}="
    for idx, tok in enumerate(tokens):
        if tok == flag and idx + 1 < len(tokens):
            return tokens[idx + 1]
        if tok.startswith(prefix):
            return tok[len(prefix) :]
    return None


def _parse_single_command(
    raw_cmd: str,
    *,
    inferred_app: list[str],
    flow_vars: dict[str, str],
) -> list[dict[str, Any]]:
    cleaned = raw_cmd.strip()
    if cleaned.startswith("$ "):
        cleaned = cleaned[2:].strip()
    if not cleaned or cleaned.startswith("#"):
        return []

    tokens = _safe_shlex_split(cleaned)
    if not tokens:
        return []

    # Strip leading VAR=val env assignments
    idx = 0
    while idx < len(tokens) and "=" in tokens[idx] and not tokens[idx].startswith("-"):
        key_part = tokens[idx].split("=", 1)[0]
        if key_part.isidentifier():
            idx += 1
        else:
            break
    tokens = tokens[idx:]
    if not tokens:
        return []

    # Locate `body` (e.g. `body`, `/path/to/body`, `uv run body`, `python -m whole_body_compute ...`)
    body_idx: int | None = None
    for i, tok in enumerate(tokens):
        base = Path(tok).name
        if base == "body" and i + 1 < len(tokens) and tokens[i + 1] in ("hands", "eyes"):
            body_idx = i
            break

    if body_idx is not None:
        subcmd = tokens[body_idx + 1]
        rest = tokens[body_idx + 2 :]
        app_val = _extract_flag_value(rest, "--app")
        if app_val and not inferred_app:
            inferred_app.append(app_val)

        if subcmd == "eyes":
            return []

        if subcmd == "hands":
            steps: list[dict[str, Any]] = []
            role = _extract_flag_value(rest, "--role")

            click_label = _extract_flag_value(rest, "--click-label")
            if click_label is not None:
                step: dict[str, Any] = {"op": "click_label", "label": click_label}
                if role:
                    step["role"] = role
                steps.append(step)

            click_id = _extract_flag_value(rest, "--click")
            if click_id is not None:
                steps.append({"op": "click_id", "id": click_id})

            hotkey = _extract_flag_value(rest, "--hotkey")
            if hotkey is not None:
                steps.append({"op": "hotkey", "key": hotkey})

            chain = _extract_flag_value(rest, "--chain")
            if chain is not None:
                steps.append({"op": "chain", "value": chain})

            paste = _extract_flag_value(rest, "--paste")
            if paste is not None:
                steps.append({"op": "paste", "text": paste})

            type_text = _extract_flag_value(rest, "--type")
            if type_text is not None:
                steps.append({"op": "type", "text": type_text})

            return steps

    # Check for curl command
    curl_idx: int | None = None
    for i, tok in enumerate(tokens):
        if Path(tok).name == "curl":
            curl_idx = i
            break

    if curl_idx is not None:
        for tok in tokens[curl_idx + 1 :]:
            if _URL_RE.match(tok):
                url = tok
                local_match = _LOCAL_URL_RE.match(url)
                if local_match:
                    base_url = local_match.group(1)
                    path_and_query = local_match.group(2) or ""
                    flow_vars.setdefault("base_url", base_url)
                    url = f"{{{{base_url}}}}{path_and_query}"
                return [{"op": "http_get", "url": url}]

    return []


def _looks_like_relevant_cmd(text: str) -> bool:
    return ("body hands" in text) or ("body eyes" in text) or ("curl " in text) or text.strip().startswith("curl")


def _extract_commands_from_obj(obj: Any, out: list[str]) -> None:
    if isinstance(obj, dict):
        for key, val in obj.items():
            key_low = str(key).lower()
            if key_low in _COMMAND_KEYS and isinstance(val, str):
                out.append(val)
            else:
                _extract_commands_from_obj(val, out)
    elif isinstance(obj, list):
        for item in obj:
            _extract_commands_from_obj(item, out)
    elif isinstance(obj, str):
        for line in obj.splitlines():
            if _looks_like_relevant_cmd(line):
                out.append(line)


def _compile_pal_yaml(
    source_path: Path,
    *,
    inferred_app: list[str],
) -> list[dict[str, Any]]:
    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError("PyYAML is required to compile .yaml/.yml PalWorkflow files") from exc

    raw = yaml.safe_load(source_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"Expected YAML mapping in {source_path}")

    top_app = raw.get("app") or raw.get("target_app")
    if isinstance(top_app, str) and top_app.strip() and not inferred_app:
        inferred_app.append(top_app.strip())

    raw_steps = raw.get("steps")
    if not isinstance(raw_steps, list):
        return []

    steps: list[dict[str, Any]] = []
    for item in raw_steps:
        if not isinstance(item, dict):
            continue
        action = str(item.get("action") or item.get("op") or item.get("type") or "").strip().lower()
        if action == "switch_app":
            app_name = item.get("app") or item.get("app_name") or item.get("target")
            if isinstance(app_name, str) and app_name.strip() and not inferred_app:
                inferred_app.append(app_name.strip())
        elif action == "click":
            el = item.get("element") if isinstance(item.get("element"), dict) else {}
            label = el.get("title") or el.get("label") or item.get("label") or item.get("title")
            role = el.get("role") or item.get("role")
            if label:
                step: dict[str, Any] = {"op": "click_label", "label": str(label)}
                if role:
                    step["role"] = str(role)
                steps.append(step)
        elif action == "hotkey":
            key = item.get("key") or item.get("hotkey") or item.get("value") or item.get("keys")
            if isinstance(key, list):
                key = "+".join(str(k) for k in key)
            if key:
                steps.append({"op": "hotkey", "key": str(key)})
        elif action == "paste":
            text = item.get("text") if item.get("text") is not None else item.get("value")
            if text is not None:
                steps.append({"op": "paste", "text": str(text)})
        elif action == "type":
            text = item.get("text") if item.get("text") is not None else item.get("value")
            if text is not None:
                steps.append({"op": "type", "text": str(text)})
    return steps


def _extract_raw_commands_from_source(source_path: Path) -> list[str]:
    text = source_path.read_text(encoding="utf-8", errors="replace")
    suffix = source_path.suffix.lower()
    commands: list[str] = []

    if suffix == ".json":
        try:
            parsed = json.loads(text)
            _extract_commands_from_obj(parsed, commands)
            return commands
        except json.JSONDecodeError:
            pass

    if suffix == ".jsonl":
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
                _extract_commands_from_obj(parsed, commands)
            except json.JSONDecodeError:
                if _looks_like_relevant_cmd(stripped):
                    commands.append(stripped)
        return commands

    # Plain text / shell logs (also handles inline JSON lines if present)
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                parsed = json.loads(stripped)
                _extract_commands_from_obj(parsed, commands)
                continue
            except json.JSONDecodeError:
                pass
        if _looks_like_relevant_cmd(stripped):
            commands.append(stripped)
    return commands


def compile_trace(
    source_path: Path,
    *,
    name: str,
    app: str | None = None,
    out_path: Path | None = None,
    flows_dir: Path | None = None,
    dry_run: bool = False,
    license_manager: Any | None = None,
    ledger_path: Path | None = None,
) -> dict[str, Any]:
    """Compile a transcript, shell log, or PalWorkflow YAML into a portable JSON flow."""
    src = Path(source_path)
    if not src.is_file():
        raise FileNotFoundError(f"Source file not found: {src}")

    slug = slugify_flow_name(name)
    inferred_app: list[str] = []
    flow_vars: dict[str, str] = {}
    steps: list[dict[str, Any]] = []

    if src.suffix.lower() in (".yaml", ".yml"):
        steps = _compile_pal_yaml(src, inferred_app=inferred_app)
    else:
        raw_commands = _extract_raw_commands_from_source(src)
        for cmd_line in raw_commands:
            for sub_cmd in _split_shell_commands(cmd_line):
                steps.extend(
                    _parse_single_command(
                        sub_cmd,
                        inferred_app=inferred_app,
                        flow_vars=flow_vars,
                    )
                )

    if not steps:
        raise ValueError(f"No compilable steps found in {src}")

    resolved_app = (app.strip() if isinstance(app, str) and app.strip() else None) or (
        inferred_app[0] if inferred_app else ""
    )

    flow: dict[str, Any] = _validate_flow(
        {
            "schema_version": SCHEMA_VERSION,
            "name": slug,
            "app": resolved_app,
            "description": f"Compiled from {src.name}",
            "compiled_from": str(src),
            "vars": flow_vars,
            "steps": steps,
        }
    )

    dest = (
        Path(out_path)
        if out_path is not None
        else (flows_dir if flows_dir is not None else DEFAULT_FLOWS_DIR) / f"{slug}.json"
    )

    if not dry_run:
        active_tier = _resolve_active_tier(license_manager)
        if active_tier == "community":
            ledger = load_train_flow_ledger(ledger_path)
            compiles_used = int(ledger.get("compiles_used", 0))
            if compiles_used >= FREE_TRAIN_COMPILE_LIMIT:
                raise _build_gate_error(
                    feature="train_compile",
                    current_tier=active_tier,
                    free_used=compiles_used,
                    free_limit=FREE_TRAIN_COMPILE_LIMIT,
                    upgrade_nudge=(
                        f"Community tier includes {FREE_TRAIN_COMPILE_LIMIT} free `body train compile` "
                        f"({compiles_used}/{FREE_TRAIN_COMPILE_LIMIT} used). "
                        "`--dry-run` previews and local `body train run` remain unlimited & free; "
                        "upgrade to Whole Body Compute Pro ($29/mo) for unlimited flow compiles."
                    ),
                )
        save_flow(flow, dest)
        record_train_flow_usage(
            "compile",
            flow_name=slug,
            output_path=dest,
            ledger_path=ledger_path,
        )

    ops_summary: dict[str, int] = {}
    for step in steps:
        op = str(step["op"])
        ops_summary[op] = ops_summary.get(op, 0) + 1

    return {
        "ok": True,
        "name": slug,
        "app": resolved_app,
        "source": str(src),
        "output_path": str(dest),
        "steps_count": len(steps),
        "ops_summary": ops_summary,
        "dry_run": bool(dry_run),
        "flow": flow,
    }


_REMOTE_SILENT_ENV = (
    "VOICEFI_DISABLE_TTS=1 WBC_DISABLE_TTS=1 WBC_MUTE=1 VOICEFI_SILENT=1 VOICEFI_MOCK_AUDIO=1"
)

_REMOTE_BODY_PROBE = (
    'for b in "$HOME/.local/bin/body" "/opt/homebrew/bin/body" "/usr/local/bin/body"; do '
    '[ -x "$b" ] && echo "$b" && exit 0; '
    "done; command -v body || echo body"
)


def validate_ssh_host(host: str) -> str:
    """Validate SSH host target and reject option injection or whitespace/control chars."""
    cleaned = str(host or "").strip()
    if (
        not cleaned
        or cleaned.startswith("-")
        or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in cleaned)
    ):
        raise ValueError(f"Invalid SSH host: {host!r}")
    return cleaned


def _resolve_body_bin(body_bin: str | None = None) -> list[str]:
    if body_bin:
        return [body_bin]
    which_body = shutil.which("body")
    if which_body:
        return [which_body]
    return ["uv", "run", "body"]


def _silent_env() -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("VOICEFI_DISABLE_TTS", "1")
    env.setdefault("WBC_DISABLE_TTS", "1")
    env.setdefault("WBC_MUTE", "1")
    env.setdefault("VOICEFI_SILENT", "1")
    env.setdefault("VOICEFI_MOCK_AUDIO", "1")
    return env


class ExecutionTarget(Protocol):
    """Execution target interface for local or multiplexed remote SSH execution."""

    def __enter__(self) -> Self: ...

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None: ...

    def resolve_body_cmd(self) -> list[str]: ...

    def run_argv(
        self,
        argv: list[str],
        *,
        input_text: str | None = None,
        timeout: float = 15.0,
    ) -> subprocess.CompletedProcess[str]: ...

    def wake_display(self) -> None: ...


class LocalTarget:
    """Execute commands directly on the local macOS machine."""

    def __init__(self, body_bin: str | None = None) -> None:
        self.body_bin = body_bin

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None

    def resolve_body_cmd(self) -> list[str]:
        return _resolve_body_bin(self.body_bin)

    def run_argv(
        self,
        argv: list[str],
        *,
        input_text: str | None = None,
        timeout: float = 15.0,
    ) -> subprocess.CompletedProcess[str]:
        if input_text is not None:
            return subprocess.run(
                argv,
                check=False,
                env=_silent_env(),
                input=input_text,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        return subprocess.run(
            argv,
            check=False,
            env=_silent_env(),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
        )

    def wake_display(self) -> None:
        with contextlib.suppress(Exception):
            self.run_argv(
                ["sh", "-c", "nohup caffeinate -u -t 5 >/dev/null 2>&1 </dev/null &"],
                timeout=3.0,
            )


class SSHControlMasterTarget:
    """Execute commands on a remote Mac over a single multiplexed SSH ControlMaster socket."""

    def __init__(self, host: str, body_bin: str | None = None) -> None:
        self.host = validate_ssh_host(host)
        self.body_bin = body_bin
        self._tmpdir: str | None = None
        self._ctl_path: str | None = None
        self._resolved_body_cmd: list[str] | None = None

    def _control_args(self) -> list[str]:
        if self._ctl_path:
            return ["-o", f"ControlPath={self._ctl_path}"]
        return []

    def __enter__(self) -> Self:
        base_tmp = "/tmp" if Path("/tmp").is_dir() else None
        self._tmpdir = tempfile.mkdtemp(prefix="wbc-ssh-", dir=base_tmp)
        self._ctl_path = str(Path(self._tmpdir) / "ctl.sock")
        try:
            proc = subprocess.run(
                [
                    "ssh",
                    "-o",
                    "ControlMaster=auto",
                    "-o",
                    f"ControlPath={self._ctl_path}",
                    "-o",
                    "ControlPersist=120",
                    "-o",
                    "ConnectTimeout=8",
                    "-o",
                    "BatchMode=yes",
                    self.host,
                    "true",
                ],
                check=False,
                env=_silent_env(),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=12.0,
            )
            if proc.returncode != 0:
                detail = proc.stderr.strip() or proc.stdout.strip()
                raise RuntimeError(
                    f"SSH ControlMaster connection to {self.host!r} failed ({proc.returncode}): {detail}"
                )
        except Exception:
            shutil.rmtree(self._tmpdir, ignore_errors=True)
            self._tmpdir = None
            self._ctl_path = None
            raise
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if self._ctl_path:
            with contextlib.suppress(Exception):
                subprocess.run(
                    ["ssh", "-O", "exit", "-o", f"ControlPath={self._ctl_path}", self.host],
                    check=False,
                    env=_silent_env(),
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=5.0,
                )
        if self._tmpdir:
            shutil.rmtree(self._tmpdir, ignore_errors=True)
        self._ctl_path = None
        self._tmpdir = None

    def resolve_body_cmd(self) -> list[str]:
        if self.body_bin:
            return [self.body_bin]
        if self._resolved_body_cmd is not None:
            return self._resolved_body_cmd
        proc = subprocess.run(
            ["ssh", *self._control_args(), "-o", "BatchMode=yes", self.host, _REMOTE_BODY_PROBE],
            check=False,
            env=_silent_env(),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=10.0,
        )
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        resolved = lines[0] if (proc.returncode == 0 and lines) else "body"
        self._resolved_body_cmd = [resolved]
        return self._resolved_body_cmd

    def run_argv(
        self,
        argv: list[str],
        *,
        input_text: str | None = None,
        timeout: float = 15.0,
    ) -> subprocess.CompletedProcess[str]:
        remote_cmd = f"{_REMOTE_SILENT_ENV} " + " ".join(shlex.quote(str(a)) for a in argv)
        ssh_cmd = ["ssh", *self._control_args(), "-o", "BatchMode=yes", self.host, remote_cmd]
        if input_text is not None:
            return subprocess.run(
                ssh_cmd,
                check=False,
                env=_silent_env(),
                input=input_text,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        return subprocess.run(
            ssh_cmd,
            check=False,
            env=_silent_env(),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
        )

    def wake_display(self) -> None:
        with contextlib.suppress(Exception):
            subprocess.run(
                [
                    "ssh",
                    *self._control_args(),
                    "-o",
                    "BatchMode=yes",
                    self.host,
                    "nohup caffeinate -u -t 30 >/dev/null 2>&1 </dev/null &",
                ],
                check=False,
                env=_silent_env(),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=5.0,
            )


def _validate_http_url(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise ValueError(
            f"http_get only supports http:// or https:// URLs with a host (got {url!r})"
        )


def _find_unresolved_in_obj(obj: Any) -> list[str]:
    found: list[str] = []
    if isinstance(obj, str):
        found.extend(_find_unresolved_templates(obj))
    elif isinstance(obj, list):
        for item in obj:
            found.extend(_find_unresolved_in_obj(item))
    elif isinstance(obj, dict):
        for v in obj.values():
            found.extend(_find_unresolved_in_obj(v))
    return sorted(set(found))


def _redact_secrets(obj: Any, secret_values: set[str]) -> Any:
    """Recursively replace any non-empty secret value with '***' across receipts and capsules."""
    if not secret_values:
        return obj
    ordered = sorted((s for s in secret_values if s), key=len, reverse=True)
    if not ordered:
        return obj

    def _scrub_str(val: str) -> str:
        out = val
        for secret in ordered:
            out = out.replace(secret, "***")
        return out

    def _scrub(val: Any) -> Any:
        if isinstance(val, str):
            return _scrub_str(val)
        if isinstance(val, list):
            return [_scrub(item) for item in val]
        if isinstance(val, tuple):
            return tuple(_scrub(item) for item in val)
        if isinstance(val, dict):
            return {(_scrub_str(k) if isinstance(k, str) else k): _scrub(v) for k, v in val.items()}
        return val

    return _scrub(obj)


_GUI_OPS = frozenset(
    {
        "assert_visible",
        "assert_hidden",
        "wait_for",
        "click_label",
        "click_id",
        "hotkey",
        "chain",
        "paste",
        "type",
    }
)

_ARGV_EXPOSED_OPS = frozenset({"type", "click_label", "click_id", "hotkey"})


def _default_eyes_fn(
    body_cmd: list[str],
    target: ExecutionTarget | None = None,
) -> Callable[[str, int | None], list[dict[str, Any]]]:
    exec_target = target or LocalTarget()

    def _eyes(app_name: str, pid: int | None) -> list[dict[str, Any]]:
        if not app_name or not app_name.strip():
            raise ValueError("body eyes requires a non-empty app name")
        cmd = [*body_cmd, "eyes", "--app", app_name, "--max-elements", "120", "--json"]
        if pid is not None:
            cmd.extend(["--pid", str(pid)])
        proc = exec_target.run_argv(cmd, timeout=15.0)
        if proc.returncode != 0:
            raise RuntimeError(f"body eyes failed ({proc.returncode}): {proc.stderr.strip()}")
        raw = proc.stdout.strip()
        start = raw.find("{")
        if start == -1:
            raise RuntimeError(f"body eyes returned non-JSON: {raw[:200]}")
        payload = json.loads(raw[start:])
        elements = payload.get("elements")
        if not isinstance(elements, list):
            raise TypeError("body eyes JSON missing 'elements' list")
        return elements

    return _eyes


_BAD_ACTUATION_STATUSES = frozenset({"error", "failed", "not_found"})


def _check_hands_actuation_payload(payload: dict[str, Any], args: list[str]) -> None:
    act = payload.get("actuation")
    if act is None:
        route = str(payload.get("headless_route") or "target window not found or not ready")
        raise RuntimeError(f"body hands did not execute actuation ({route})")
    if not isinstance(act, dict):
        raise TypeError("body hands JSON 'actuation' must be an object")
    if str(act.get("status") or "").lower() in _BAD_ACTUATION_STATUSES or act.get("security_blocked"):
        detail = str(act.get("error") or act.get("summary") or f"actuation error for {args}")
        raise RuntimeError(f"body hands actuation failed: {detail}")
    for item in act.get("actions") or []:
        if not isinstance(item, dict):
            continue
        if str(item.get("status") or "").lower() in _BAD_ACTUATION_STATUSES:
            detail = str(item.get("error") or item.get("summary") or f"action {item.get('action')} failed")
            raise RuntimeError(f"body hands actuation failed: {detail}")
        for sub in item.get("steps") or item.get("results") or []:
            if isinstance(sub, dict) and str(sub.get("status") or "").lower() in _BAD_ACTUATION_STATUSES:
                detail = str(sub.get("error") or sub.get("summary") or "chain step failed")
                raise RuntimeError(f"body hands chain failed: {detail}")


def _default_hands_fn(
    body_cmd: list[str],
    target: ExecutionTarget | None = None,
) -> Callable[[list[str], str, int | None], str]:
    exec_target = target or LocalTarget()

    def _hands(args: list[str], app_name: str, pid: int | None) -> str:
        if not app_name or not app_name.strip():
            raise ValueError("body hands requires a non-empty app name")
        cmd = [*body_cmd, "hands", "--app", app_name]
        if pid is not None:
            cmd.extend(["--pid", str(pid)])
        cmd.extend(args)
        if "--json" not in args:
            cmd.append("--json")
        proc = exec_target.run_argv(cmd, timeout=15.0)
        if proc.returncode != 0:
            detail = proc.stderr.strip() or proc.stdout.strip()
            raise RuntimeError(f"body hands failed ({proc.returncode}) args={args}: {detail}")
        raw = proc.stdout.strip()
        start = raw.find("{")
        if start != -1:
            with contextlib.suppress(json.JSONDecodeError):
                payload = json.loads(raw[start:])
                if isinstance(payload, dict):
                    _check_hands_actuation_payload(payload, args)
        return proc.stdout

    return _hands


def _default_http_get_fn(url: str, timeout: float) -> dict[str, Any]:
    _validate_http_url(url)
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise TypeError(f"Expected JSON object from {url}")
        return data


def _remote_http_get_fn(target: ExecutionTarget) -> Callable[[str, float], dict[str, Any]]:
    py_snippet = (
        "import sys, urllib.request; "
        'print(urllib.request.urlopen(sys.argv[1], timeout=float(sys.argv[2])).read().decode("utf-8"))'
    )

    def _http_get(url: str, timeout: float) -> dict[str, Any]:
        _validate_http_url(url)
        proc = target.run_argv(
            ["python3", "-c", py_snippet, url, str(float(timeout))],
            timeout=max(5.0, float(timeout) + 5.0),
        )
        if proc.returncode != 0:
            detail = proc.stderr.strip() or proc.stdout.strip()
            raise RuntimeError(f"Remote http_get failed ({proc.returncode}): {detail}")
        data = json.loads(proc.stdout.strip())
        if not isinstance(data, dict):
            raise TypeError(f"Expected JSON object from {url}")
        return data

    return _http_get


_JXA_CONCEALED_PASTEBOARD = (
    'ObjC.import("AppKit"); ObjC.import("Foundation"); '
    "var data = $.NSFileHandle.fileHandleWithStandardInput.readDataToEndOfFile; "
    "var str = $.NSString.alloc.initWithDataEncoding(data, $.NSUTF8StringEncoding); "
    "var pb = $.NSPasteboard.generalPasteboard; pb.clearContents; "
    "var empty = $.NSData.data; "
    'pb.setDataForType(empty, "org.nspasteboard.ConcealedType"); '
    'pb.setDataForType(empty, "org.nspasteboard.TransientType"); '
    "pb.setStringForType(str, $.NSPasteboardTypeString);"
)


def _default_secret_paste_fn(
    target: ExecutionTarget,
    hands: Callable[[list[str], str, int | None], str],
    sleep_fn: Callable[[float], None],
    *,
    body_cmd: list[str] | None = None,
) -> Callable[[str, str, int | None], None]:
    """Paste a secret via stdin (`--paste-stdin` direct AXValue first, else concealed NSPasteboard)."""

    def _secret_paste(secret: str, app_name: str, pid: int | None) -> None:
        if body_cmd is not None:
            cmd = [*body_cmd, "hands", "--app", app_name]
            if pid is not None:
                cmd.extend(["--pid", str(pid)])
            cmd.extend(["--paste-stdin", "--allow-focus-steal", "--json"])
            proc = target.run_argv(cmd, input_text=secret, timeout=15.0)
            if proc.returncode == 0:
                raw = proc.stdout.strip()
                start = raw.find("{")
                if start != -1:
                    payload = json.loads(raw[start:])
                    if isinstance(payload, dict):
                        _check_hands_actuation_payload(payload, ["--paste-stdin"])
                        return
                else:
                    return

        prior_clip: str | None = None
        try:
            snap = target.run_argv(["pbpaste"], timeout=5.0)
            if snap.returncode == 0:
                prior_clip = snap.stdout
        except Exception:  # noqa: BLE001
            prior_clip = None

        try:
            set_proc = target.run_argv(
                ["osascript", "-l", "JavaScript", "-e", _JXA_CONCEALED_PASTEBOARD],
                input_text=secret,
                timeout=8.0,
            )
            if set_proc.returncode != 0:
                fb_proc = target.run_argv(["pbcopy"], input_text=secret, timeout=5.0)
                if fb_proc.returncode != 0:
                    raise RuntimeError(f"Concealed clipboard write failed ({fb_proc.returncode})")
            hands(["--hotkey", "cmd+v", "--allow-focus-steal"], app_name, pid)
            sleep_fn(0.15)
        finally:
            with contextlib.suppress(Exception):
                target.run_argv(
                    ["pbcopy"],
                    input_text=(prior_clip if prior_clip is not None else ""),
                    timeout=5.0,
                )

    return _secret_paste


_JXA_ACTIVATE_BY_NAME = (
    "function run(argv) { "
    'ObjC.import("AppKit"); ObjC.import("stdlib"); '
    'var target = String(argv[0] || "").toLowerCase(); '
    "var apps = $.NSWorkspace.sharedWorkspace.runningApplications; "
    "var n = apps.count; "
    "for (var i = 0; i < n; i++) { "
    "  var a = apps.objectAtIndex(i); "
    '  var loc = a.localizedName.isNil() ? "" : ObjC.unwrap(a.localizedName); '
    '  var bid = a.bundleIdentifier.isNil() ? "" : ObjC.unwrap(a.bundleIdentifier); '
    '  var exe = a.executableURL.isNil() ? "" : ObjC.unwrap(a.executableURL.lastPathComponent); '
    "  if (loc.toLowerCase() === target || bid.toLowerCase() === target || exe.toLowerCase() === target) { "
    "    a.activateWithOptions(3); return; "
    "  } "
    "} "
    "$.exit(1); "
    "}"
)


def _run_target_activate(
    target: ExecutionTarget,
    app_name: str,
    pid: int | None,
    *,
    settle_s: float = 0.25,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> None:
    if pid is not None:
        jxa_pid = (
            'ObjC.import("AppKit"); ObjC.import("stdlib"); '
            f"var a = $.NSRunningApplication.runningApplicationWithProcessIdentifier({int(pid)}); "
            "if (!a || a.isNil()) $.exit(1); "
            "a.activateWithOptions(3);"
        )
        proc = target.run_argv(["osascript", "-l", "JavaScript", "-e", jxa_pid], timeout=8.0)
        if proc.returncode != 0:
            detail = proc.stderr.strip() or proc.stdout.strip()
            raise RuntimeError(f"Failed to activate process pid={int(pid)}: {detail}")
    else:
        if not app_name or not app_name.strip():
            raise ValueError("activate_app requires non-empty 'app' or --pid")
        if app_name.strip().startswith("-"):
            raise ValueError(f"Invalid app name starting with '-': {app_name!r}")
        proc = target.run_argv(
            ["osascript", "-l", "JavaScript", "-e", _JXA_ACTIVATE_BY_NAME, "--", app_name],
            timeout=8.0,
        )
        if proc.returncode != 0:
            open_proc = target.run_argv(["open", "-a", app_name], timeout=8.0)
            if open_proc.returncode != 0:
                detail = open_proc.stderr.strip() or open_proc.stdout.strip()
                raise RuntimeError(f"Failed to activate app {app_name!r}: {detail}")
    if settle_s > 0:
        sleep_fn(settle_s)


def _default_activate_fn(
    target: ExecutionTarget,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Callable[[str, int | None], None]:
    def _activate(app_name: str, pid: int | None) -> None:
        _run_target_activate(target, app_name, pid, settle_s=0.25, sleep_fn=sleep_fn)

    return _activate


def _element_text(el: dict[str, Any]) -> str:
    parts = [
        str(el.get("title") or ""),
        str(el.get("label") or ""),
        str(el.get("value") or ""),
        str(el.get("description") or ""),
    ]
    return " ".join(p for p in parts if p)


def _matches_element(
    el: dict[str, Any],
    *,
    text: str | None = None,
    role: str | None = None,
) -> bool:
    if role and str(el.get("role") or "") != role:
        return False
    if text:
        return text.lower() in _element_text(el).lower()
    return True


def _extract_dotted_path(data: Any, path: str) -> Any:
    current = data
    for part in path.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return None
    return current


def _compact_element(el: dict[str, Any]) -> dict[str, Any]:
    compact: dict[str, Any] = {}
    for key in ("id", "role", "title", "label", "value"):
        val = el.get(key)
        if val is not None and str(val).strip() != "":
            compact[key] = val
    return compact


def _rank_candidate_elements(
    elements: list[dict[str, Any]],
    failed_step: dict[str, Any],
    *,
    limit: int = 25,
) -> list[dict[str, Any]]:
    target_role = str(failed_step.get("role") or "").strip()
    target_text = str(failed_step.get("label") or failed_step.get("text") or "").strip()
    target_low = target_text.lower()
    target_tokens = {tok for tok in re.findall(r"[a-z0-9]+", target_low) if tok}

    scored: list[tuple[float, int, dict[str, Any]]] = []
    for idx, el in enumerate(elements):
        compact = _compact_element(el)
        if not compact:
            continue
        score = 0.0
        el_role = str(el.get("role") or "")
        el_text = _element_text(el)
        el_low = el_text.lower()

        if target_role and el_role == target_role:
            score += 30.0
        if target_low and el_low:
            if el_low == target_low:
                score += 100.0
            elif target_low in el_low or el_low in target_low:
                score += 50.0
            el_tokens = {tok for tok in re.findall(r"[a-z0-9]+", el_low) if tok}
            shared = target_tokens & el_tokens
            if shared:
                score += 15.0 * len(shared)
            score += difflib.SequenceMatcher(None, target_low, el_low).ratio() * 40.0
        scored.append((score, idx, compact))

    scored.sort(key=lambda item: (-item[0], item[1]))
    return [item[2] for item in scored[:limit]]


def _build_heal_capsule(
    *,
    flow: dict[str, Any],
    flow_path: Path,
    app: str,
    failed_index: int,
    failed_step: dict[str, Any],
    error: str,
    completed_steps: list[dict[str, Any]],
    remaining_steps: list[dict[str, Any]],
    eyes_fn: Callable[[str, int | None], list[dict[str, Any]]],
    pid: int | None,
) -> dict[str, Any]:
    snapshot_error: str | None = None
    elements: list[dict[str, Any]] = []
    try:
        elements = eyes_fn(app, pid)
    except Exception as exc:  # noqa: BLE001
        snapshot_error = str(exc)

    candidates = _rank_candidate_elements(elements, failed_step, limit=25)
    target_desc = failed_step.get("label") or failed_step.get("text") or failed_step.get("id") or failed_step.get("url")
    if candidates:
        top = candidates[0]
        top_name = top.get("title") or top.get("label") or top.get("value") or top.get("id") or "unknown"
        top_role = top.get("role") or "element"
        repair_hint = (
            f"Step {failed_index} ({failed_step.get('op')}) failed for {target_desc!r}. "
            f"Closest live element: {top_name!r} ({top_role}). "
            f"Update step {failed_index} in {flow_path} and re-run."
        )
    else:
        repair_hint = (
            f"Step {failed_index} ({failed_step.get('op')}) failed for {target_desc!r}. "
            f"Inspect {app!r} with `body eyes --app {app} --json` and update step {failed_index} in {flow_path}."
        )

    capsule: dict[str, Any] = {
        "flow_name": flow["name"],
        "flow_path": str(flow_path),
        "app": app,
        "failed_step_index": failed_index,
        "failed_step": failed_step,
        "error": error,
        "completed_steps": completed_steps,
        "remaining_steps": remaining_steps,
        "candidate_elements": candidates,
        "repair_hint": repair_hint,
    }
    if snapshot_error:
        capsule["snapshot_error"] = snapshot_error
    return capsule


def _run_click_with_postcondition(
    click_args: list[str],
    step: dict[str, Any],
    *,
    app: str,
    pid: int | None,
    hands: Callable[[list[str], str, int | None], str],
    eyes: Callable[[str, int | None], list[dict[str, Any]]],
    activate: Callable[[str, int | None], None],
    sleep_fn: Callable[[float], None],
) -> None:
    retries = max(0, int(step.get("retries", 0)))
    raw_rt = step.get("retry_timeout_s", step.get("retry_wait_s", step.get("retry_Wait_s", 1.5)))
    retry_timeout_s = float(raw_rt)
    until_visible = str(step["until_visible"]) if step.get("until_visible") else None
    until_hidden = str(step["until_hidden"]) if step.get("until_hidden") else None
    until_role = str(step["until_role"]) if step.get("until_role") else None

    for attempt in range(retries + 1):
        if attempt > 0:
            activate(app, pid)
        try:
            hands(click_args, app, pid)
        except Exception:
            if attempt < retries:
                sleep_fn(min(0.15, max(0.01, retry_timeout_s / 10.0)))
                continue
            raise

        if not until_visible and not until_hidden:
            return

        deadline = time.monotonic() + max(0.0, retry_timeout_s)
        unmet_reason = ""
        while True:
            elements = eyes(app, pid)
            vis_ok = (
                any(_matches_element(el, text=until_visible, role=until_role) for el in elements)
                if until_visible
                else True
            )
            hid_ok = (
                not any(_matches_element(el, text=until_hidden, role=until_role) for el in elements)
                if until_hidden
                else True
            )
            if vis_ok and hid_ok:
                return
            if not vis_ok:
                unmet_reason = f"until_visible={until_visible!r} not visible"
            else:
                unmet_reason = f"until_hidden={until_hidden!r} still visible"
            if time.monotonic() >= deadline:
                break
            sleep_fn(min(0.15, max(0.01, retry_timeout_s / 10.0)))

        if attempt == retries:
            raise RuntimeError(
                f"Click post-condition unmet after {retries + 1} attempt(s): {unmet_reason}"
            )


def run_flow(
    flow_name_or_path: str,
    *,
    app_override: str | None = None,
    pid: int | None = None,
    variables: dict[str, str] | None = None,
    secret_variables: dict[str, str] | None = None,
    flows_dir: Path | None = None,
    heal_capsule: bool = False,
    default_timeout_s: float = 5.0,
    body_bin: str | None = None,
    host: str | None = None,
    wake: bool | None = None,
    activate: bool = False,
    target: ExecutionTarget | None = None,
    eyes_fn: Callable[[str, int | None], list[dict[str, Any]]] | None = None,
    hands_fn: Callable[[list[str], str, int | None], str] | None = None,
    http_get_fn: Callable[[str, float], dict[str, Any]] | None = None,
    secret_paste_fn: Callable[[str, str, int | None], None] | None = None,
    activate_fn: Callable[[str, int | None], None] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    license_manager: Any | None = None,
) -> dict[str, Any]:
    """Deterministically execute a compiled JSON flow spec at 0 LLM tokens."""
    flow_path = resolve_flow_path(flow_name_or_path, flows_dir=flows_dir)
    flow = load_flow(flow_path)

    cleaned_host = validate_ssh_host(host) if (host is not None and host != "") else None
    if cleaned_host or isinstance(target, SSHControlMasterTarget):
        active_tier = _resolve_active_tier(license_manager)
        if active_tier == "community":
            raise _build_gate_error(
                feature="remote_ssh_host",
                current_tier=active_tier,
                upgrade_nudge=(
                    "Remote multiplexed SSH execution (`--host`) requires Whole Body Compute Pro ($29/mo). "
                    "Local `body train run` (including `--heal-capsule`) is unlimited & free on Community."
                ),
            )

    runtime_vars: dict[str, str] = {
        str(k): str(v) for k, v in (flow.get("vars") or {}).items() if v is not None
    }
    if variables:
        runtime_vars.update({str(k): str(v) for k, v in variables.items()})

    secret_var_names: set[str] = {
        str(v).strip() for v in (flow.get("secret_vars") or []) if str(v).strip()
    }
    if secret_variables:
        for k, v in secret_variables.items():
            key_str = str(k)
            runtime_vars[key_str] = str(v)
            secret_var_names.add(key_str)

    secret_values: set[str] = set()

    def _refresh_secret_values() -> None:
        if secret_variables:
            for val in secret_variables.values():
                if val:
                    secret_values.add(str(val))
        for var_name in secret_var_names:
            val = runtime_vars.get(var_name, "")
            if val:
                secret_values.add(str(val))

    _refresh_secret_values()

    app = (app_override.strip() if isinstance(app_override, str) and app_override.strip() else "") or str(
        flow.get("app") or ""
    ).strip()

    exec_target: ExecutionTarget = (
        target
        if target is not None
        else (
            SSHControlMasterTarget(cleaned_host, body_bin=body_bin)
            if cleaned_host
            else LocalTarget(body_bin=body_bin)
        )
    )
    is_remote = bool(cleaned_host) or isinstance(exec_target, SSHControlMasterTarget)

    steps: list[dict[str, Any]] = flow["steps"]
    completed_steps: list[dict[str, Any]] = []
    captures: dict[str, str] = {}
    t0 = time.perf_counter()

    with exec_target:
        body_cmd = (
            exec_target.resolve_body_cmd()
            if (eyes_fn is None or hands_fn is None)
            else _resolve_body_bin(body_bin)
        )
        eyes = eyes_fn or _default_eyes_fn(body_cmd, exec_target)
        hands = hands_fn or _default_hands_fn(body_cmd, exec_target)
        remote_http_get = _remote_http_get_fn(exec_target)
        secret_paste = secret_paste_fn or _default_secret_paste_fn(
            exec_target,
            hands,
            sleep_fn,
            body_cmd=(body_cmd if hands_fn is None else None),
        )
        activate_runner = activate_fn or _default_activate_fn(exec_target, sleep_fn)

        should_wake = wake if wake is not None else is_remote
        if should_wake:
            exec_target.wake_display()

        if activate and (app or pid is not None):
            activate_runner(app, pid)

        for idx, raw_step in enumerate(steps):
            step = raw_step
            op = str(raw_step.get("op") or "").strip()
            step_t0 = time.perf_counter()
            try:
                step = render_templates(raw_step, runtime_vars)
                op = str(step.get("op") or "").strip()
                unresolved = _find_unresolved_in_obj(step)
                if unresolved:
                    raise ValueError(
                        f"Unresolved template variable(s) in {op or 'step'}: {', '.join(unresolved)}"
                    )
                if op in _GUI_OPS and not app:
                    raise ValueError("Flow requires non-empty 'app' (in flow spec or via --app)")

                raw_vars = set(_find_unresolved_in_obj(raw_step))
                step_secret_vars = raw_vars & secret_var_names
                if op in _ARGV_EXPOSED_OPS:
                    has_direct_secret = any(
                        sv in str(v)
                        for k, v in step.items()
                        if k != "op" and isinstance(v, str)
                        for sv in secret_values
                    )
                    if step_secret_vars or has_direct_secret:
                        bad_var = min(step_secret_vars) if step_secret_vars else "<secret>"
                        raise ValueError(
                            f"Secret variable {bad_var!r} cannot be used in argv-exposed op {op!r}; "
                            "use 'paste' or 'paste:{{var}}' inside 'chain'"
                        )

                if op == "activate_app":
                    target_app = str(step.get("app") or app or "").strip()
                    if not target_app and pid is None:
                        raise ValueError(
                            "activate_app requires non-empty 'app' (in step, flow spec, or via --app) or --pid"
                        )
                    if activate_fn is None:
                        step_settle = float(step.get("settle_s", 0.25))
                        _run_target_activate(
                            exec_target,
                            target_app,
                            pid,
                            settle_s=step_settle,
                            sleep_fn=sleep_fn,
                        )
                    else:
                        activate_fn(target_app, pid)
                        if "settle_s" in step:
                            sleep_fn(float(step["settle_s"]))

                elif op == "assert_visible":
                    text = str(step.get("text") or "")
                    role = str(step["role"]) if step.get("role") else None
                    timeout_s = float(step.get("timeout_s", default_timeout_s))
                    deadline = time.monotonic() + max(0.0, timeout_s)
                    found = False
                    while True:
                        elements = eyes(app, pid)
                        if any(_matches_element(el, text=text, role=role) for el in elements):
                            found = True
                            break
                        if time.monotonic() >= deadline:
                            break
                        sleep_fn(min(0.15, max(0.01, timeout_s / 10.0)))
                    if not found:
                        role_info = f" (role={role})" if role else ""
                        raise RuntimeError(f"Timed out waiting for visible text {text!r}{role_info}")

                elif op == "assert_hidden":
                    text = str(step.get("text") or "")
                    role = str(step["role"]) if step.get("role") else None
                    timeout_s = float(step.get("timeout_s", default_timeout_s))
                    deadline = time.monotonic() + max(0.0, timeout_s)
                    hidden = False
                    while True:
                        elements = eyes(app, pid)
                        if not any(_matches_element(el, text=text, role=role) for el in elements):
                            hidden = True
                            break
                        if time.monotonic() >= deadline:
                            break
                        sleep_fn(min(0.15, max(0.01, timeout_s / 10.0)))
                    if not hidden:
                        raise RuntimeError(f"Timed out waiting for text {text!r} to disappear")

                elif op == "wait_for":
                    role = str(step["role"]) if step.get("role") else None
                    text = str(step.get("text") or step.get("label") or "") or None
                    timeout_s = float(step.get("timeout_s", default_timeout_s))
                    deadline = time.monotonic() + max(0.0, timeout_s)
                    found = False
                    while True:
                        elements = eyes(app, pid)
                        if any(_matches_element(el, text=text, role=role) for el in elements):
                            found = True
                            break
                        if time.monotonic() >= deadline:
                            break
                        sleep_fn(min(0.15, max(0.01, timeout_s / 10.0)))
                    if not found:
                        raise RuntimeError(f"Timed out waiting for element role={role!r} text={text!r}")

                elif op == "click_label":
                    label = str(step.get("label") or "")
                    if not label:
                        raise ValueError("click_label requires non-empty 'label'")
                    cmd_args = ["--click-label", label]
                    if step.get("role"):
                        cmd_args.extend(["--role", str(step["role"])])
                    cmd_args.append("--allow-focus-steal")
                    _run_click_with_postcondition(
                        cmd_args,
                        step,
                        app=app,
                        pid=pid,
                        hands=hands,
                        eyes=eyes,
                        activate=activate_runner,
                        sleep_fn=sleep_fn,
                    )

                elif op == "click_id":
                    el_id = str(step.get("id") or "")
                    if not el_id:
                        raise ValueError("click_id requires non-empty 'id'")
                    _run_click_with_postcondition(
                        ["--click", el_id, "--allow-focus-steal"],
                        step,
                        app=app,
                        pid=pid,
                        hands=hands,
                        eyes=eyes,
                        activate=activate_runner,
                        sleep_fn=sleep_fn,
                    )

                elif op == "hotkey":
                    key = str(step.get("key") or "")
                    if not key:
                        raise ValueError("hotkey requires non-empty 'key'")
                    hands(["--hotkey", key, "--allow-focus-steal"], app, pid)

                elif op == "chain":
                    value = str(step.get("value") or "")
                    if not value:
                        raise ValueError("chain requires non-empty 'value'")
                    raw_val = str(raw_step.get("value") or "")
                    chain_secret_vars = set(_find_unresolved_templates(raw_val)) & secret_var_names
                    chain_has_secret = bool(chain_secret_vars) or any(
                        sv in value for sv in secret_values
                    )
                    if not chain_has_secret:
                        hands(["--chain", value, "--allow-focus-steal"], app, pid)
                    else:
                        raw_segments = [seg.strip() for seg in raw_val.split(",") if seg.strip()]
                        pending_normal: list[str] = []
                        for raw_seg in raw_segments:
                            seg_vars = set(_find_unresolved_templates(raw_seg)) & secret_var_names
                            rendered_seg = render_templates(raw_seg, runtime_vars)
                            seg_has_secret = bool(seg_vars) or any(
                                sv in rendered_seg for sv in secret_values
                            )
                            if seg_has_secret:
                                if not raw_seg.lower().startswith("paste:"):
                                    bad_var = min(seg_vars) if seg_vars else "<secret>"
                                    raise ValueError(
                                        f"Secret variable {bad_var!r} cannot be used in argv-exposed op 'chain' "
                                        "segment; use 'paste' or 'paste:{{var}}' inside 'chain'"
                                    )
                                if pending_normal:
                                    hands(
                                        ["--chain", ",".join(pending_normal), "--allow-focus-steal"],
                                        app,
                                        pid,
                                    )
                                    pending_normal.clear()
                                secret_payload = rendered_seg.split(":", 1)[1]
                                secret_paste(secret_payload, app, pid)
                            else:
                                pending_normal.append(rendered_seg)
                        if pending_normal:
                            hands(
                                ["--chain", ",".join(pending_normal), "--allow-focus-steal"],
                                app,
                                pid,
                            )

                elif op == "paste":
                    text = str(step.get("text") or "")
                    raw_text = str(raw_step.get("text") or "")
                    paste_secret_vars = set(_find_unresolved_templates(raw_text)) & secret_var_names
                    if paste_secret_vars or any(sv in text for sv in secret_values):
                        secret_paste(text, app, pid)
                    else:
                        hands(["--paste", text, "--allow-focus-steal"], app, pid)

                elif op == "type":
                    text = str(step.get("text") or "")
                    hands(["--type", text, "--allow-focus-steal"], app, pid)

                elif op == "sleep":
                    sleep_fn(float(step.get("seconds", 0.2)))

                elif op == "http_get":
                    url = str(step.get("url") or "").strip()
                    if not url:
                        raise ValueError("http_get requires non-empty 'url'")
                    _validate_http_url(url)
                    capture_spec = step.get("capture") or {}
                    if not isinstance(capture_spec, dict):
                        raise ValueError("http_get 'capture' must be an object")
                    if http_get_fn is not None:
                        step_http_get = http_get_fn
                    elif is_remote and not bool(step.get("local", False)):
                        step_http_get = remote_http_get
                    else:
                        step_http_get = _default_http_get_fn
                    timeout_s = float(step.get("timeout_s", max(default_timeout_s, 6.0)))
                    deadline = time.monotonic() + max(0.0, timeout_s)
                    last_err = ""
                    captured_ok = False
                    while True:
                        try:
                            payload = step_http_get(url, min(2.0, max(0.5, timeout_s)))
                            if not capture_spec:
                                captured_ok = True
                                break
                            resolved_vals: dict[str, str] = {}
                            all_present = True
                            for var_name, dotted_key in capture_spec.items():
                                val = _extract_dotted_path(payload, str(dotted_key))
                                if val is None or str(val).strip() == "":
                                    all_present = False
                                    break
                                resolved_vals[str(var_name)] = str(val).strip()
                            if all_present:
                                runtime_vars.update(resolved_vals)
                                captures.update(resolved_vals)
                                _refresh_secret_values()
                                captured_ok = True
                                break
                            last_err = f"Missing capture keys {list(capture_spec.keys())} in response"
                        except Exception as req_exc:  # noqa: BLE001
                            last_err = str(req_exc)
                        if time.monotonic() >= deadline:
                            break
                        sleep_fn(min(0.15, max(0.01, timeout_s / 10.0)))
                    if not captured_ok:
                        raise RuntimeError(f"http_get failed for {url}: {last_err}")

                else:
                    raise ValueError(f"Unsupported flow step op: {op!r}")

            except Exception as exc:  # noqa: BLE001
                elapsed = round(time.perf_counter() - t0, 3)
                result: dict[str, Any] = {
                    "ok": False,
                    "name": flow["name"],
                    "flow_path": str(flow_path),
                    "app": app,
                    "steps_total": len(steps),
                    "steps_completed": len(completed_steps),
                    "completed_steps": completed_steps,
                    "captures": captures,
                    "duration_s": elapsed,
                    "llm_turns": 0,
                    "total_tokens": 0,
                    "total_cost_usd": 0.0,
                    "failed_step": {
                        "index": idx,
                        "step": step,
                        "error": str(exc),
                    },
                }
                if heal_capsule:
                    result["heal_capsule"] = _build_heal_capsule(
                        flow=flow,
                        flow_path=flow_path,
                        app=app,
                        failed_index=idx,
                        failed_step=step,
                        error=str(exc),
                        completed_steps=completed_steps,
                        remaining_steps=steps[idx + 1 :],
                        eyes_fn=eyes,
                        pid=pid,
                    )
                return _redact_secrets(result, secret_values)

            completed_steps.append(
                {
                    "index": idx,
                    "op": op,
                    "duration_ms": round((time.perf_counter() - step_t0) * 1000.0, 1),
                }
            )

    return _redact_secrets(
        {
            "ok": True,
            "name": flow["name"],
            "flow_path": str(flow_path),
            "app": app,
            "steps_total": len(steps),
            "steps_completed": len(completed_steps),
            "completed_steps": completed_steps,
            "captures": captures,
            "duration_s": round(time.perf_counter() - t0, 3),
            "llm_turns": 0,
            "total_tokens": 0,
            "total_cost_usd": 0.0,
        },
        secret_values,
    )


def list_flows(flows_dir: Path | None = None) -> list[dict[str, Any]]:
    """List all compiled JSON flow specs in `flows_dir`."""
    base_dir = flows_dir if flows_dir is not None else DEFAULT_FLOWS_DIR
    if not base_dir.is_dir():
        return []

    entries: list[dict[str, Any]] = []
    for path in sorted(base_dir.glob("*.json")):
        try:
            flow = load_flow(path)
            entries.append(
                {
                    "name": flow["name"],
                    "app": str(flow.get("app") or ""),
                    "steps_count": len(flow["steps"]),
                    "description": str(flow.get("description") or ""),
                    "path": str(path),
                    "valid": True,
                    "error": None,
                }
            )
        except Exception as exc:  # noqa: BLE001
            entries.append(
                {
                    "name": path.stem,
                    "app": "",
                    "steps_count": 0,
                    "description": "",
                    "path": str(path),
                    "valid": False,
                    "error": str(exc),
                }
            )
    return entries


_STANDALONE_FLOW_TEMPLATE = '''#!/usr/bin/env python3
"""Standalone zero-token desktop flow runner exported by `body train export`.

Requires only Python 3 stdlib and the `body` CLI (`body eyes` / `body hands`).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

FLOW_SPEC: dict[str, Any] = json.loads(__FLOW_JSON_LITERAL__)

_TEMPLATE_RE = re.compile(r"\\{\\{\\s*([a-zA-Z0-9_.-]+)\\s*\\}\\}")
_GUI_OPS = frozenset(
    {
        "assert_visible",
        "assert_hidden",
        "wait_for",
        "click_label",
        "click_id",
        "hotkey",
        "chain",
        "paste",
        "type",
    }
)
_ARGV_EXPOSED_OPS = frozenset({"type", "click_label", "click_id", "hotkey"})
_BAD_ACTUATION_STATUSES = frozenset({"error", "failed", "not_found"})
_JXA_ACTIVATE_BY_NAME = (
    "function run(argv) { "
    'ObjC.import("AppKit"); ObjC.import("stdlib"); '
    'var target = String(argv[0] || "").toLowerCase(); '
    "var apps = $.NSWorkspace.sharedWorkspace.runningApplications; "
    "var n = apps.count; "
    "for (var i = 0; i < n; i++) { "
    "  var a = apps.objectAtIndex(i); "
    '  var loc = a.localizedName.isNil() ? "" : ObjC.unwrap(a.localizedName); '
    '  var bid = a.bundleIdentifier.isNil() ? "" : ObjC.unwrap(a.bundleIdentifier); '
    '  var exe = a.executableURL.isNil() ? "" : ObjC.unwrap(a.executableURL.lastPathComponent); '
    "  if (loc.toLowerCase() === target || bid.toLowerCase() === target || exe.toLowerCase() === target) { "
    "    a.activateWithOptions(3); return; "
    "  } "
    "} "
    "$.exit(1); "
    "}"
)


def _silent_env() -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("VOICEFI_DISABLE_TTS", "1")
    env.setdefault("WBC_DISABLE_TTS", "1")
    env.setdefault("WBC_MUTE", "1")
    env.setdefault("VOICEFI_SILENT", "1")
    env.setdefault("VOICEFI_MOCK_AUDIO", "1")
    return env


def _resolve_body_cmd(body_bin: str | None) -> list[str]:
    if body_bin:
        return [body_bin]
    found = shutil.which("body")
    if found:
        return [found]
    return ["uv", "run", "body"]


def _run_argv(
    argv: list[str],
    *,
    input_text: str | None = None,
    timeout: float = 15.0,
) -> subprocess.CompletedProcess[str]:
    if input_text is not None:
        return subprocess.run(
            argv,
            check=False,
            env=_silent_env(),
            input=input_text,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    return subprocess.run(
        argv,
        check=False,
        env=_silent_env(),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _render_templates(obj: Any, variables: dict[str, str]) -> Any:
    if isinstance(obj, str):
        def _replace(match: re.Match[str]) -> str:
            key = match.group(1)
            return str(variables[key]) if key in variables else match.group(0)

        return _TEMPLATE_RE.sub(_replace, obj)
    if isinstance(obj, list):
        return [_render_templates(item, variables) for item in obj]
    if isinstance(obj, dict):
        return {k: _render_templates(v, variables) for k, v in obj.items()}
    return obj


def _find_unresolved(obj: Any) -> list[str]:
    found: list[str] = []
    if isinstance(obj, str):
        found.extend(_TEMPLATE_RE.findall(obj))
    elif isinstance(obj, list):
        for item in obj:
            found.extend(_find_unresolved(item))
    elif isinstance(obj, dict):
        for val in obj.values():
            found.extend(_find_unresolved(val))
    return sorted(set(found))


def _redact_secrets(obj: Any, secret_values: set[str]) -> Any:
    ordered = sorted((s for s in secret_values if s), key=len, reverse=True)
    if not ordered:
        return obj

    def _scrub_str(val: str) -> str:
        out = val
        for secret in ordered:
            out = out.replace(secret, "***")
        return out

    def _scrub(val: Any) -> Any:
        if isinstance(val, str):
            return _scrub_str(val)
        if isinstance(val, list):
            return [_scrub(item) for item in val]
        if isinstance(val, dict):
            return {(_scrub_str(k) if isinstance(k, str) else k): _scrub(v) for k, v in val.items()}
        return val

    return _scrub(obj)


def _validate_http_url(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"http_get only supports http:// or https:// URLs with a host (got {url!r})")


def _extract_dotted_path(data: Any, path: str) -> Any:
    current = data
    for part in path.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return None
    return current


def _matches_element(
    el: dict[str, Any],
    *,
    text: str | None = None,
    role: str | None = None,
) -> bool:
    if role and str(el.get("role") or "") != role:
        return False
    if text:
        combined = " ".join(
            str(el.get(k) or "") for k in ("title", "label", "value", "description") if el.get(k)
        )
        return text.lower() in combined.lower()
    return True


def _check_hands_actuation_payload(payload: dict[str, Any], args: list[str]) -> None:
    act = payload.get("actuation")
    if act is None:
        route = str(payload.get("headless_route") or "target window not found or not ready")
        raise RuntimeError(f"body hands did not execute actuation ({route})")
    if not isinstance(act, dict):
        raise TypeError("body hands JSON 'actuation' must be an object")
    if str(act.get("status") or "").lower() in _BAD_ACTUATION_STATUSES or act.get("security_blocked"):
        detail = str(act.get("error") or act.get("summary") or f"actuation error for {args}")
        raise RuntimeError(f"body hands actuation failed: {detail}")
    for item in act.get("actions") or []:
        if not isinstance(item, dict):
            continue
        if str(item.get("status") or "").lower() in _BAD_ACTUATION_STATUSES:
            detail = str(item.get("error") or item.get("summary") or f"action {item.get('action')} failed")
            raise RuntimeError(f"body hands actuation failed: {detail}")
        for sub in item.get("steps") or item.get("results") or []:
            if isinstance(sub, dict) and str(sub.get("status") or "").lower() in _BAD_ACTUATION_STATUSES:
                detail = str(sub.get("error") or sub.get("summary") or "chain step failed")
                raise RuntimeError(f"body hands chain failed: {detail}")


def _eyes(body_cmd: list[str], app_name: str, pid: int | None) -> list[dict[str, Any]]:
    cmd = [*body_cmd, "eyes", "--app", app_name, "--max-elements", "120", "--json"]
    if pid is not None:
        cmd.extend(["--pid", str(pid)])
    proc = _run_argv(cmd, timeout=15.0)
    if proc.returncode != 0:
        raise RuntimeError(f"body eyes failed ({proc.returncode}): {proc.stderr.strip()}")
    raw = proc.stdout.strip()
    start = raw.find("{")
    if start == -1:
        raise RuntimeError(f"body eyes returned non-JSON: {raw[:200]}")
    payload = json.loads(raw[start:])
    elements = payload.get("elements")
    if not isinstance(elements, list):
        raise TypeError("body eyes JSON missing 'elements' list")
    return elements


def _hands(body_cmd: list[str], args: list[str], app_name: str, pid: int | None) -> str:
    cmd = [*body_cmd, "hands", "--app", app_name]
    if pid is not None:
        cmd.extend(["--pid", str(pid)])
    cmd.extend(args)
    if "--json" not in args:
        cmd.append("--json")
    proc = _run_argv(cmd, timeout=15.0)
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip()
        raise RuntimeError(f"body hands failed ({proc.returncode}) args={args}: {detail}")
    raw = proc.stdout.strip()
    start = raw.find("{")
    if start != -1:
        with contextlib.suppress(json.JSONDecodeError):
            payload = json.loads(raw[start:])
            if isinstance(payload, dict):
                _check_hands_actuation_payload(payload, args)
    return proc.stdout


def _secret_paste(body_cmd: list[str], secret: str, app_name: str, pid: int | None) -> None:
    cmd = [*body_cmd, "hands", "--app", app_name]
    if pid is not None:
        cmd.extend(["--pid", str(pid)])
    cmd.extend(["--paste-stdin", "--allow-focus-steal", "--json"])
    proc = _run_argv(cmd, input_text=secret, timeout=15.0)
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip()
        raise RuntimeError(f"body hands --paste-stdin failed ({proc.returncode}): {detail}")
    raw = proc.stdout.strip()
    start = raw.find("{")
    if start != -1:
        with contextlib.suppress(json.JSONDecodeError):
            payload = json.loads(raw[start:])
            if isinstance(payload, dict):
                _check_hands_actuation_payload(payload, ["--paste-stdin"])


def _activate_app(app_name: str, pid: int | None, *, settle_s: float = 0.25) -> None:
    if pid is not None:
        jxa_pid = (
            'ObjC.import("AppKit"); ObjC.import("stdlib"); '
            f"var a = $.NSRunningApplication.runningApplicationWithProcessIdentifier({int(pid)}); "
            "if (!a || a.isNil()) $.exit(1); "
            "a.activateWithOptions(3);"
        )
        proc = _run_argv(["osascript", "-l", "JavaScript", "-e", jxa_pid], timeout=8.0)
        if proc.returncode != 0:
            detail = proc.stderr.strip() or proc.stdout.strip()
            raise RuntimeError(f"Failed to activate process pid={int(pid)}: {detail}")
    else:
        if not app_name or not app_name.strip():
            raise ValueError("activate_app requires non-empty 'app' or --pid")
        if app_name.strip().startswith("-"):
            raise ValueError(f"Invalid app name starting with '-': {app_name!r}")
        proc = _run_argv(
            ["osascript", "-l", "JavaScript", "-e", _JXA_ACTIVATE_BY_NAME, "--", app_name],
            timeout=8.0,
        )
        if proc.returncode != 0:
            open_proc = _run_argv(["open", "-a", app_name], timeout=8.0)
            if open_proc.returncode != 0:
                detail = open_proc.stderr.strip() or open_proc.stdout.strip()
                raise RuntimeError(f"Failed to activate app {app_name!r}: {detail}")
    if settle_s > 0:
        time.sleep(settle_s)


def _run_click_with_postcondition(
    body_cmd: list[str],
    click_args: list[str],
    step: dict[str, Any],
    *,
    app: str,
    pid: int | None,
) -> None:
    retries = max(0, int(step.get("retries", 0)))
    raw_rt = step.get("retry_timeout_s", step.get("retry_wait_s", step.get("retry_Wait_s", 1.5)))
    retry_timeout_s = float(raw_rt)
    until_visible = str(step["until_visible"]) if step.get("until_visible") else None
    until_hidden = str(step["until_hidden"]) if step.get("until_hidden") else None
    until_role = str(step["until_role"]) if step.get("until_role") else None

    for attempt in range(retries + 1):
        if attempt > 0:
            _activate_app(app, pid, settle_s=0.25)
        try:
            _hands(body_cmd, click_args, app, pid)
        except Exception:
            if attempt < retries:
                time.sleep(min(0.15, max(0.01, retry_timeout_s / 10.0)))
                continue
            raise

        if not until_visible and not until_hidden:
            return

        deadline = time.monotonic() + max(0.0, retry_timeout_s)
        unmet_reason = ""
        while True:
            elements = _eyes(body_cmd, app, pid)
            vis_ok = (
                any(_matches_element(el, text=until_visible, role=until_role) for el in elements)
                if until_visible
                else True
            )
            hid_ok = (
                not any(_matches_element(el, text=until_hidden, role=until_role) for el in elements)
                if until_hidden
                else True
            )
            if vis_ok and hid_ok:
                return
            unmet_reason = (
                f"until_visible={until_visible!r} not visible"
                if not vis_ok
                else f"until_hidden={until_hidden!r} still visible"
            )
            if time.monotonic() >= deadline:
                break
            time.sleep(min(0.15, max(0.01, retry_timeout_s / 10.0)))

        if attempt == retries:
            raise RuntimeError(
                f"Click post-condition unmet after {retries + 1} attempt(s): {unmet_reason}"
            )


def _http_get_json(url: str, timeout: float) -> dict[str, Any]:
    _validate_http_url(url)
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        if not isinstance(data, dict):
            raise TypeError(f"Expected JSON object from {url}")
        return data


def execute_flow(
    *,
    app_override: str | None = None,
    pid: int | None = None,
    variables: dict[str, str] | None = None,
    secret_variables: dict[str, str] | None = None,
    activate: bool = False,
    body_bin: str | None = None,
    default_timeout_s: float = 5.0,
) -> dict[str, Any]:
    runtime_vars: dict[str, str] = {
        str(k): str(v) for k, v in (FLOW_SPEC.get("vars") or {}).items() if v is not None
    }
    if variables:
        runtime_vars.update({str(k): str(v) for k, v in variables.items()})

    secret_var_names: set[str] = {
        str(v).strip() for v in (FLOW_SPEC.get("secret_vars") or []) if str(v).strip()
    }
    if secret_variables:
        for k, v in secret_variables.items():
            key_str = str(k)
            runtime_vars[key_str] = str(v)
            secret_var_names.add(key_str)

    secret_values: set[str] = set()

    def _refresh_secret_values() -> None:
        if secret_variables:
            for val in secret_variables.values():
                if val:
                    secret_values.add(str(val))
        for var_name in secret_var_names:
            val = runtime_vars.get(var_name, "")
            if val:
                secret_values.add(str(val))

    _refresh_secret_values()

    app = (
        app_override.strip() if isinstance(app_override, str) and app_override.strip() else ""
    ) or str(FLOW_SPEC.get("app") or "").strip()
    body_cmd = _resolve_body_cmd(body_bin)
    steps: list[dict[str, Any]] = FLOW_SPEC["steps"]
    completed_steps: list[dict[str, Any]] = []
    captures: dict[str, str] = {}
    t0 = time.perf_counter()

    if activate and (app or pid is not None):
        _activate_app(app, pid, settle_s=0.25)

    for idx, raw_step in enumerate(steps):
        step = raw_step
        op = str(raw_step.get("op") or "").strip()
        step_t0 = time.perf_counter()
        try:
            step = _render_templates(raw_step, runtime_vars)
            op = str(step.get("op") or "").strip()
            unresolved = _find_unresolved(step)
            if unresolved:
                raise ValueError(
                    f"Unresolved template variable(s) in {op or 'step'}: {', '.join(unresolved)}"
                )
            if op in _GUI_OPS and not app:
                raise ValueError("Flow requires non-empty 'app' (in flow spec or via --app)")

            raw_vars = set(_find_unresolved(raw_step))
            step_secret_vars = raw_vars & secret_var_names
            if op in _ARGV_EXPOSED_OPS:
                has_direct_secret = any(
                    sv in str(v)
                    for k, v in step.items()
                    if k != "op" and isinstance(v, str)
                    for sv in secret_values
                )
                if step_secret_vars or has_direct_secret:
                    bad_var = min(step_secret_vars) if step_secret_vars else "<secret>"
                    raise ValueError(
                        f"Secret variable {bad_var!r} cannot be used in argv-exposed op {op!r}; "
                        "use 'paste' or 'paste:{{var}}' inside 'chain'"
                    )

            if op == "activate_app":
                target_app = str(step.get("app") or app or "").strip()
                if not target_app and pid is None:
                    raise ValueError("activate_app requires non-empty 'app' or --pid")
                _activate_app(target_app, pid, settle_s=float(step.get("settle_s", 0.25)))

            elif op == "assert_visible":
                text = str(step.get("text") or "")
                role = str(step["role"]) if step.get("role") else None
                timeout_s = float(step.get("timeout_s", default_timeout_s))
                deadline = time.monotonic() + max(0.0, timeout_s)
                found = False
                while True:
                    if any(_matches_element(el, text=text, role=role) for el in _eyes(body_cmd, app, pid)):
                        found = True
                        break
                    if time.monotonic() >= deadline:
                        break
                    time.sleep(min(0.15, max(0.01, timeout_s / 10.0)))
                if not found:
                    role_info = f" (role={role})" if role else ""
                    raise RuntimeError(f"Timed out waiting for visible text {text!r}{role_info}")

            elif op == "assert_hidden":
                text = str(step.get("text") or "")
                role = str(step["role"]) if step.get("role") else None
                timeout_s = float(step.get("timeout_s", default_timeout_s))
                deadline = time.monotonic() + max(0.0, timeout_s)
                hidden = False
                while True:
                    if not any(_matches_element(el, text=text, role=role) for el in _eyes(body_cmd, app, pid)):
                        hidden = True
                        break
                    if time.monotonic() >= deadline:
                        break
                    time.sleep(min(0.15, max(0.01, timeout_s / 10.0)))
                if not hidden:
                    raise RuntimeError(f"Timed out waiting for text {text!r} to disappear")

            elif op == "wait_for":
                role = str(step["role"]) if step.get("role") else None
                text = str(step.get("text") or step.get("label") or "") or None
                timeout_s = float(step.get("timeout_s", default_timeout_s))
                deadline = time.monotonic() + max(0.0, timeout_s)
                found = False
                while True:
                    if any(_matches_element(el, text=text, role=role) for el in _eyes(body_cmd, app, pid)):
                        found = True
                        break
                    if time.monotonic() >= deadline:
                        break
                    time.sleep(min(0.15, max(0.01, timeout_s / 10.0)))
                if not found:
                    raise RuntimeError(f"Timed out waiting for element role={role!r} text={text!r}")

            elif op == "click_label":
                label = str(step.get("label") or "")
                if not label:
                    raise ValueError("click_label requires non-empty 'label'")
                cmd_args = ["--click-label", label]
                if step.get("role"):
                    cmd_args.extend(["--role", str(step["role"])])
                cmd_args.append("--allow-focus-steal")
                _run_click_with_postcondition(body_cmd, cmd_args, step, app=app, pid=pid)

            elif op == "click_id":
                el_id = str(step.get("id") or "")
                if not el_id:
                    raise ValueError("click_id requires non-empty 'id'")
                _run_click_with_postcondition(
                    body_cmd,
                    ["--click", el_id, "--allow-focus-steal"],
                    step,
                    app=app,
                    pid=pid,
                )

            elif op == "hotkey":
                key = str(step.get("key") or "")
                if not key:
                    raise ValueError("hotkey requires non-empty 'key'")
                _hands(body_cmd, ["--hotkey", key, "--allow-focus-steal"], app, pid)

            elif op == "chain":
                value = str(step.get("value") or "")
                if not value:
                    raise ValueError("chain requires non-empty 'value'")
                raw_val = str(raw_step.get("value") or "")
                chain_secret_vars = set(_find_unresolved(raw_val)) & secret_var_names
                chain_has_secret = bool(chain_secret_vars) or any(sv in value for sv in secret_values)
                if not chain_has_secret:
                    _hands(body_cmd, ["--chain", value, "--allow-focus-steal"], app, pid)
                else:
                    raw_segments = [seg.strip() for seg in raw_val.split(",") if seg.strip()]
                    pending_normal: list[str] = []
                    for raw_seg in raw_segments:
                        seg_vars = set(_find_unresolved(raw_seg)) & secret_var_names
                        rendered_seg = _render_templates(raw_seg, runtime_vars)
                        seg_has_secret = bool(seg_vars) or any(
                            sv in rendered_seg for sv in secret_values
                        )
                        if seg_has_secret:
                            if not raw_seg.lower().startswith("paste:"):
                                bad_var = min(seg_vars) if seg_vars else "<secret>"
                                raise ValueError(
                                    f"Secret variable {bad_var!r} cannot be used in argv-exposed op 'chain' "
                                    "segment; use 'paste' or 'paste:{{var}}' inside 'chain'"
                                )
                            if pending_normal:
                                _hands(
                                    body_cmd,
                                    ["--chain", ",".join(pending_normal), "--allow-focus-steal"],
                                    app,
                                    pid,
                                )
                                pending_normal.clear()
                            secret_payload = rendered_seg.split(":", 1)[1]
                            _secret_paste(body_cmd, secret_payload, app, pid)
                        else:
                            pending_normal.append(rendered_seg)
                    if pending_normal:
                        _hands(
                            body_cmd,
                            ["--chain", ",".join(pending_normal), "--allow-focus-steal"],
                            app,
                            pid,
                        )

            elif op == "paste":
                text = str(step.get("text") or "")
                raw_text = str(raw_step.get("text") or "")
                paste_secret_vars = set(_find_unresolved(raw_text)) & secret_var_names
                if paste_secret_vars or any(sv in text for sv in secret_values):
                    _secret_paste(body_cmd, text, app, pid)
                else:
                    _hands(body_cmd, ["--paste", text, "--allow-focus-steal"], app, pid)

            elif op == "type":
                text = str(step.get("text") or "")
                _hands(body_cmd, ["--type", text, "--allow-focus-steal"], app, pid)

            elif op == "sleep":
                time.sleep(float(step.get("seconds", 0.2)))

            elif op == "http_get":
                url = str(step.get("url") or "").strip()
                if not url:
                    raise ValueError("http_get requires non-empty 'url'")
                _validate_http_url(url)
                capture_spec = step.get("capture") or {}
                if not isinstance(capture_spec, dict):
                    raise ValueError("http_get 'capture' must be an object")
                timeout_s = float(step.get("timeout_s", max(default_timeout_s, 6.0)))
                deadline = time.monotonic() + max(0.0, timeout_s)
                last_err = ""
                captured_ok = False
                while True:
                    try:
                        payload = _http_get_json(url, min(2.0, max(0.5, timeout_s)))
                        if not capture_spec:
                            captured_ok = True
                            break
                        resolved_vals: dict[str, str] = {}
                        all_present = True
                        for var_name, dotted_key in capture_spec.items():
                            val = _extract_dotted_path(payload, str(dotted_key))
                            if val is None or str(val).strip() == "":
                                all_present = False
                                break
                            resolved_vals[str(var_name)] = str(val).strip()
                        if all_present:
                            runtime_vars.update(resolved_vals)
                            captures.update(resolved_vals)
                            _refresh_secret_values()
                            captured_ok = True
                            break
                        last_err = f"Missing capture keys {list(capture_spec.keys())} in response"
                    except Exception as req_exc:  # noqa: BLE001
                        last_err = str(req_exc)
                    if time.monotonic() >= deadline:
                        break
                    time.sleep(min(0.15, max(0.01, timeout_s / 10.0)))
                if not captured_ok:
                    raise RuntimeError(f"http_get failed for {url}: {last_err}")

            else:
                raise ValueError(f"Unsupported flow step op: {op!r}")

        except Exception as exc:  # noqa: BLE001
            return _redact_secrets(
                {
                    "ok": False,
                    "name": FLOW_SPEC["name"],
                    "app": app,
                    "steps_total": len(steps),
                    "steps_completed": len(completed_steps),
                    "completed_steps": completed_steps,
                    "captures": captures,
                    "duration_s": round(time.perf_counter() - t0, 3),
                    "llm_turns": 0,
                    "total_tokens": 0,
                    "total_cost_usd": 0.0,
                    "failed_step": {
                        "index": idx,
                        "step": step,
                        "error": str(exc),
                    },
                },
                secret_values,
            )

        completed_steps.append(
            {
                "index": idx,
                "op": op,
                "duration_ms": round((time.perf_counter() - step_t0) * 1000.0, 1),
            }
        )

    return _redact_secrets(
        {
            "ok": True,
            "name": FLOW_SPEC["name"],
            "app": app,
            "steps_total": len(steps),
            "steps_completed": len(completed_steps),
            "completed_steps": completed_steps,
            "captures": captures,
            "duration_s": round(time.perf_counter() - t0, 3),
            "llm_turns": 0,
            "total_tokens": 0,
            "total_cost_usd": 0.0,
        },
        secret_values,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=f"Standalone zero-token desktop flow runner ({FLOW_SPEC.get('name', 'flow')})"
    )
    parser.add_argument("--app", default=None, help="Target macOS application name override")
    parser.add_argument("--pid", type=int, default=None, help="Optional target application PID")
    parser.add_argument("--var", action="append", default=None, help="Variable override key=value")
    parser.add_argument(
        "--var-env",
        action="append",
        default=None,
        help="Secret variable from environment: ENV_NAME or key=ENV_NAME",
    )
    parser.add_argument("--activate", action="store_true", default=False, help="Activate app before step 0")
    parser.add_argument("--body-bin", default=None, help="Override path to body CLI binary")
    parser.add_argument("--timeout", type=float, default=5.0, help="Default step timeout in seconds")
    parser.add_argument("--json", action="store_true", default=False, help="Emit structured JSON receipt")
    args = parser.parse_args(argv)

    def _arg_err(msg: str) -> int:
        if args.json:
            print(json.dumps({"ok": False, "error": msg}, indent=2))
        else:
            print(f"Error: {msg}", file=sys.stderr)
        return 2

    variables: dict[str, str] = {}
    for raw_var in args.var or []:
        if "=" not in raw_var:
            return _arg_err(f"Invalid --var {raw_var!r}: expected key=value")
        key, val = raw_var.split("=", 1)
        key = key.strip()
        if not key:
            return _arg_err(f"Invalid --var {raw_var!r}: empty key")
        variables[key] = val

    secret_variables: dict[str, str] = {}
    for raw_ve in args.var_env or []:
        if "=" in raw_ve:
            flow_key, env_name = raw_ve.split("=", 1)
            flow_key = flow_key.strip()
            env_name = env_name.strip()
        else:
            env_name = raw_ve.strip()
            flow_key = env_name
        if not flow_key or not env_name:
            return _arg_err(f"Invalid --var-env {raw_ve!r}: expected ENV_NAME or key=ENV_NAME")
        env_val = os.environ.get(env_name, "")
        if not env_val:
            return _arg_err(f"Missing or empty environment variable {env_name!r} for --var-env")
        secret_variables[flow_key] = env_val

    try:
        result = execute_flow(
            app_override=args.app,
            pid=args.pid,
            variables=variables or None,
            secret_variables=secret_variables or None,
            activate=bool(args.activate),
            body_bin=args.body_bin,
            default_timeout_s=float(args.timeout),
        )
    except Exception as exc:  # noqa: BLE001
        safe_err = _redact_secrets(str(exc), set(secret_variables.values()))
        if args.json:
            print(json.dumps({"ok": False, "error": safe_err}, indent=2))
        else:
            print(f"Error: {safe_err}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result, indent=2))
    elif result["ok"]:
        print(
            f"✓ Flow '{result['name']}' passed "
            f"({result['steps_completed']}/{result['steps_total']} steps in {result['duration_s']}s, "
            f"0 tokens, $0.00)"
        )
    else:
        failed = result.get("failed_step") or {}
        print(
            f"✗ Flow '{result['name']}' failed at step {failed.get('index')} "
            f"({(failed.get('step') or {}).get('op')}): {failed.get('error')}",
            file=sys.stderr,
        )
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


def render_flow_python(flow: dict[str, Any]) -> str:
    """Render a validated flow spec into a standalone, stdlib-only executable Python script."""
    validated = _validate_flow(flow)
    flow_json_literal = repr(json.dumps(validated, ensure_ascii=False))
    source = _STANDALONE_FLOW_TEMPLATE.replace("__FLOW_JSON_LITERAL__", flow_json_literal, 1)
    ast.parse(source)
    return source


def export_flow_python(
    name_or_path: str | Path,
    *,
    out_path: Path | None = None,
    flows_dir: Path | None = None,
    dry_run: bool = False,
    license_manager: Any | None = None,
    ledger_path: Path | None = None,
) -> dict[str, Any]:
    """Export a compiled flow JSON spec into a standalone executable Python script."""
    flow_path = resolve_flow_path(str(name_or_path), flows_dir=flows_dir)
    flow = load_flow(flow_path)
    script_source = render_flow_python(flow)

    slug = slugify_flow_name(flow["name"])
    dest = (
        Path(out_path)
        if out_path is not None
        else Path("scripts") / f"flow_{slug.replace('-', '_')}.py"
    )

    if not dry_run:
        active_tier = _resolve_active_tier(license_manager)
        if active_tier == "community":
            ledger = load_train_flow_ledger(ledger_path)
            exports_used = int(ledger.get("exports_used", 0))
            if exports_used >= FREE_TRAIN_EXPORT_LIMIT:
                raise _build_gate_error(
                    feature="train_export",
                    current_tier=active_tier,
                    free_used=exports_used,
                    free_limit=FREE_TRAIN_EXPORT_LIMIT,
                    upgrade_nudge=(
                        f"Community tier includes {FREE_TRAIN_EXPORT_LIMIT} free `body train export` "
                        f"({exports_used}/{FREE_TRAIN_EXPORT_LIMIT} used). "
                        "`--dry-run` previews and local `body train run` remain unlimited & free; "
                        "upgrade to Whole Body Compute Pro ($29/mo) for unlimited standalone Python exports."
                    ),
                )
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(script_source, encoding="utf-8")
        dest.chmod(0o755)
        record_train_flow_usage(
            "export",
            flow_name=slug,
            output_path=dest,
            ledger_path=ledger_path,
        )

    receipt: dict[str, Any] = {
        "ok": True,
        "name": flow["name"],
        "flow_path": str(flow_path),
        "output_path": str(dest),
        "steps_count": len(flow["steps"]),
        "dry_run": bool(dry_run),
    }
    if dry_run:
        receipt["script_preview"] = script_source
    return receipt
