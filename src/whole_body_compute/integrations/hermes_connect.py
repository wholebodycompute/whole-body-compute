"""Turn-Key `body connect hermes` - 1-Command Fleet Shield for Hermes Agent (Phase 3).

Provides idempotent, backup-first, dry-run-capable fleet wiring across
`~/.hermes/config.yaml` and `~/.hermes/profiles/*/config.yaml`:

1. Discovers root (`default`) and all named Hermes profiles (`profiles/*/config.yaml`).
2. Detects an available local Ollama (`:11434/v1`) or MLX (`:9379/v1`) inference slot.
3. Creates timestamped backups (`<path>.bak-YYYYMMDD-HHMM`, never overwriting) before
   modifying any YAML file.
4. Installs/verifies the bundled `wbc-shield` Hermes plugin in
   `<hermes_home>/plugins/wbc-shield/`.
5. Registers `wbc-local-agents-mcp` (`local_scout`) under `mcp_servers:` in target
   Hermes `config.yaml` files without clobbering existing MCP servers or unrelated keys.
6. Supports `--local-first-profiles <csv>` to flip specified profiles onto the single
   RAM-safe local slot while idempotently preserving their existing cloud provider/model
   as a `fallback_providers` entry (leaving unlisted profiles untouched).
7. Installs/verifies the hourly `com.wholebodycompute.hermes-observer` LaunchAgent
   (strictly read-only `?mode=ro`, zero blocking).
8. Supports `--dry-run` (zero filesystem mutations, zero backups, zero `launchctl`) and
   `--status` (read-only fleet readiness report).
"""

from __future__ import annotations

import io
import json
import os
import plistlib
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

try:
    from ruamel.yaml import YAML as _RuamelYAML
    from ruamel.yaml.error import YAMLError as _RuamelYAMLError
except ImportError:  # pragma: no cover - fallback when ruamel.yaml is unavailable
    _RuamelYAML = None  # type: ignore[assignment]
    _RuamelYAMLError = yaml.YAMLError  # type: ignore[assignment]

from whole_body_compute.integrations.hermes_observer import is_local_route

_IMPORT_HOME = Path.home()
DEFAULT_HERMES_HOME = _IMPORT_HOME / ".hermes"
DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434/v1"
DEFAULT_MLX_BASE_URL = "http://127.0.0.1:9379/v1"
DEFAULT_LOCAL_MODEL = "qwen2.5:14b"

HERMES_OBSERVER_LABEL = "com.wholebodycompute.hermes-observer"
HERMES_GATEWAY_LABEL = "ai.hermes.gateway"
HERMES_OBSERVER_INTERVAL_SEC = 3600
HERMES_BASELINE_FILENAME = "hermes_baseline.json"
WBC_MCP_SERVER_KEY = "wbc-local-agents-mcp"
WBC_PLUGIN_NAME = "wbc-shield"


def resolve_run_dir(run_dir: Path | str | None = None) -> Path:
    """Resolve `~/.whole_body_compute/run` (supports `WBC_RUN_DIR` for tests)."""
    if run_dir is not None:
        return Path(run_dir).expanduser()
    env_dir = os.environ.get("WBC_RUN_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    return Path.home() / ".whole_body_compute" / "run"


def _make_roundtrip_yaml() -> Any:
    """Create a comment- and quote-preserving ruamel.yaml instance if available."""
    if _RuamelYAML is None:
        return None
    ry = _RuamelYAML(typ="rt")
    ry.preserve_quotes = True
    ry.width = 4096
    ry.indent(mapping=2, sequence=4, offset=2)
    return ry


def _load_yaml_roundtrip(config_path: Path) -> tuple[Any, Any]:
    """Load YAML preserving comments via ruamel.yaml (falls back to PyYAML)."""
    raw_text = config_path.read_text(encoding="utf-8")
    ry = _make_roundtrip_yaml()
    if ry is not None:
        try:
            loaded = ry.load(raw_text)
        except _RuamelYAMLError as exc:
            raise yaml.YAMLError(str(exc)) from exc
        return loaded, ry
    return yaml.safe_load(raw_text), None


def resolve_hermes_home(hermes_home: Path | str | None = None) -> Path:
    """Resolve `~/.hermes` honoring explicit arg, then `HERMES_HOME` env var."""
    if hermes_home is not None:
        return Path(hermes_home).expanduser()
    env_home = os.environ.get("HERMES_HOME", "").strip()
    if env_home:
        return Path(env_home).expanduser()
    if DEFAULT_HERMES_HOME != _IMPORT_HOME / ".hermes":
        return Path(DEFAULT_HERMES_HOME).expanduser()
    return Path.home() / ".hermes"


def resolve_launch_agents_dir(launch_agents_dir: Path | str | None = None) -> Path:
    """Resolve macOS LaunchAgents directory (supports `WBC_LAUNCH_AGENTS_DIR` for tests)."""
    if launch_agents_dir is not None:
        return Path(launch_agents_dir).expanduser()
    env_dir = os.environ.get("WBC_LAUNCH_AGENTS_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    return Path.home() / "Library" / "LaunchAgents"


def _in_test_env() -> bool:
    return bool(
        os.environ.get("PYTEST_CURRENT_TEST")
        or os.environ.get("WBC_TESTING") in ("1", "true", "yes")
    )


def discover_hermes_configs(hermes_home: Path | str | None = None) -> list[dict[str, Any]]:
    """Discover root `~/.hermes/config.yaml` and `~/.hermes/profiles/*/config.yaml`."""
    root = resolve_hermes_home(hermes_home)
    discovered: list[dict[str, Any]] = []

    root_cfg = root / "config.yaml"
    if root_cfg.is_file() or root_cfg.is_symlink():
        discovered.append(
            {
                "name": "default",
                "config_path": root_cfg,
                "profile_dir": root,
            }
        )

    profiles_dir = root / "profiles"
    if profiles_dir.is_dir():
        for entry in sorted(profiles_dir.iterdir(), key=lambda p: p.name):
            if not entry.is_dir():
                continue
            cfg = entry / "config.yaml"
            if cfg.is_file() or cfg.is_symlink():
                discovered.append(
                    {
                        "name": entry.name,
                        "config_path": cfg,
                        "profile_dir": entry,
                    }
                )
    return discovered


def _probe_openai_models(base_url: str, timeout: float = 0.6) -> list[str] | None:
    """Probe an OpenAI-compatible `/models` endpoint with a short timeout."""
    url = base_url.rstrip("/") + "/models"
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if getattr(resp, "status", 200) != 200:
                return None
            payload = json.loads(resp.read().decode("utf-8", errors="ignore"))
    except (OSError, urllib.error.URLError, ValueError, TimeoutError):
        return None

    data = payload.get("data") if isinstance(payload, dict) else None
    if isinstance(data, list):
        models: list[str] = []
        for item in data:
            if isinstance(item, dict) and item.get("id"):
                models.append(str(item["id"]))
        return models
    return []


def detect_local_slot(
    *,
    local_base_url: str | None = None,
    local_model: str | None = None,
    probe_timeout: float = 0.6,
    probe_network: bool = True,
) -> dict[str, Any]:
    """Detect an available local MLX (`:9379/v1`) or Ollama (`:11434/v1`) slot.

    When both `local_base_url` and `local_model` are explicitly supplied (or
    `probe_network=False`), no network probe is performed.
    """
    clean_url = local_base_url.strip() if isinstance(local_base_url, str) and local_base_url.strip() else None
    clean_model = local_model.strip() if isinstance(local_model, str) and local_model.strip() else None

    if clean_url and clean_model:
        backend = "mlx" if ":9379" in clean_url else ("ollama" if ":11434" in clean_url else "custom")
        return {
            "available": True,
            "backend": backend,
            "base_url": clean_url,
            "model": clean_model,
            "models": [clean_model],
        }

    if not probe_network:
        fallback_url = clean_url or DEFAULT_OLLAMA_BASE_URL
        fallback_model = clean_model or DEFAULT_LOCAL_MODEL
        backend = "mlx" if ":9379" in fallback_url else ("ollama" if ":11434" in fallback_url else "custom")
        return {
            "available": False,
            "backend": backend,
            "base_url": fallback_url,
            "model": fallback_model,
            "models": [],
        }

    candidates: list[tuple[str, str]] = []
    if clean_url:
        backend_hint = "mlx" if ":9379" in clean_url else ("ollama" if ":11434" in clean_url else "custom")
        candidates.append((backend_hint, clean_url))
    else:
        candidates.extend(
            [
                ("mlx", DEFAULT_MLX_BASE_URL),
                ("ollama", DEFAULT_OLLAMA_BASE_URL),
            ]
        )

    for backend, url in candidates:
        models = _probe_openai_models(url, timeout=probe_timeout)
        if models is not None:
            chosen_model = clean_model or (models[0] if models else DEFAULT_LOCAL_MODEL)
            return {
                "available": True,
                "backend": backend,
                "base_url": url,
                "model": chosen_model,
                "models": models,
            }

    fallback_url = clean_url or DEFAULT_OLLAMA_BASE_URL
    fallback_model = clean_model or DEFAULT_LOCAL_MODEL
    return {
        "available": False,
        "backend": "none",
        "base_url": fallback_url,
        "model": fallback_model,
        "models": [],
    }


def create_timestamped_backup(config_path: Path) -> Path:
    """Copy `config_path` to `<path>.bak-YYYYMMDD-HHMM` (never overwriting)."""
    if config_path.is_symlink():
        raise OSError(f"Refusing to back up symlinked config file: {config_path}")
    now_dt = datetime.now()
    ts_min = now_dt.strftime("%Y%m%d-%H%M")
    backup_path = config_path.with_name(f"{config_path.name}.bak-{ts_min}")
    if backup_path.exists() or backup_path.is_symlink():
        ts_sec = now_dt.strftime("%Y%m%d-%H%M-%S")
        backup_path = config_path.with_name(f"{config_path.name}.bak-{ts_sec}")
        counter = 1
        while backup_path.exists() or backup_path.is_symlink():
            backup_path = config_path.with_name(f"{config_path.name}.bak-{ts_sec}-{counter}")
            counter += 1
    shutil.copy2(config_path, backup_path)
    try:
        os.chmod(backup_path, 0o600)
    except OSError:
        pass
    return backup_path


def _plugin_source_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "bundled" / "hermes_plugin"


def inspect_wbc_shield_plugin(hermes_home: Path) -> dict[str, Any]:
    """Inspect `<hermes_home>/plugins/wbc-shield/` without mutating disk."""
    src_dir = _plugin_source_dir()
    dest_dir = hermes_home / "plugins" / WBC_PLUGIN_NAME
    if dest_dir.is_symlink():
        try:
            if dest_dir.resolve() == src_dir.resolve():
                return {"status": "symlinked", "path": str(dest_dir), "installed": True}
        except OSError:
            pass
    if not dest_dir.is_dir():
        return {"status": "missing", "path": str(dest_dir), "installed": False}

    plugin_files = ("plugin.yaml", "__init__.py")
    all_present = True
    all_match = True
    for fname in plugin_files:
        src_file = src_dir / fname
        dst_file = dest_dir / fname
        if not dst_file.is_file():
            all_present = False
            all_match = False
            break
        if src_file.is_file() and dst_file.read_bytes() != src_file.read_bytes():
            all_match = False

    if not all_present:
        return {"status": "incomplete", "path": str(dest_dir), "installed": False}
    if all_match:
        return {"status": "installed", "path": str(dest_dir), "installed": True}
    return {"status": "outdated", "path": str(dest_dir), "installed": True}


def install_wbc_shield_plugin(
    hermes_home: Path,
    *,
    dry_run: bool = False,
    symlink: bool = False,
) -> dict[str, Any]:
    """Idempotently install/symlink bundled `wbc-shield` plugin into `<hermes_home>/plugins/wbc-shield/`."""
    src_dir = _plugin_source_dir()
    dest_dir = hermes_home / "plugins" / WBC_PLUGIN_NAME

    current = inspect_wbc_shield_plugin(hermes_home)
    if current["status"] in ("installed", "symlinked"):
        return {"status": "verified", "path": str(dest_dir), "changed": False}

    existed = dest_dir.exists() or dest_dir.is_symlink()
    if dry_run:
        return {
            "status": "would_update" if existed else "would_install",
            "path": str(dest_dir),
            "changed": True,
        }

    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    if symlink and not existed:
        os.symlink(src_dir, dest_dir)
        return {"status": "symlinked", "path": str(dest_dir), "changed": True}

    if dest_dir.is_symlink():
        dest_dir.unlink()
    dest_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("plugin.yaml", "__init__.py"):
        src_file = src_dir / fname
        if src_file.is_file():
            shutil.copy2(src_file, dest_dir / fname)
    return {
        "status": "updated" if existed else "installed",
        "path": str(dest_dir),
        "changed": True,
    }


def _extract_model_fields(model_cfg: Any) -> tuple[str | None, str | None, str | None, str]:
    """Return `(provider, model_name, base_url, model_key)` from Hermes `model:` mapping."""
    if not isinstance(model_cfg, dict):
        return None, None, None, "default"
    provider = str(model_cfg.get("provider")).strip() if model_cfg.get("provider") else None
    base_url = str(model_cfg.get("base_url")).strip() if model_cfg.get("base_url") else None
    if "default" in model_cfg and model_cfg.get("default"):
        return provider, str(model_cfg["default"]).strip(), base_url, "default"
    if "name" in model_cfg and model_cfg.get("name"):
        return provider, str(model_cfg["name"]).strip(), base_url, "name"
    model_key = "name" if "name" in model_cfg and "default" not in model_cfg else "default"
    return provider, None, base_url, model_key


def _fallback_signature(entry: Any) -> tuple[str, str, str] | None:
    if not isinstance(entry, dict):
        return None
    prov = str(entry.get("provider") or "").strip().lower()
    mod = str(entry.get("model") or entry.get("default") or entry.get("name") or "").strip().lower()
    url = str(entry.get("base_url") or "").strip().rstrip("/").lower()
    if not prov and not mod:
        return None
    return (prov, mod, url)


def _apply_local_first_routing(
    data: dict[str, Any],
    *,
    local_base_url: str,
    local_model: str,
) -> tuple[str, bool]:
    """Flip `data['model']` to local slot while preserving cloud provider as fallback (idempotent)."""
    model_cfg = data.get("model")
    if not isinstance(model_cfg, dict):
        model_cfg = {}
        data["model"] = model_cfg

    cur_provider, cur_model, cur_base_url, model_key = _extract_model_fields(model_cfg)
    already_local = is_local_route(cur_provider, cur_base_url, cur_model)

    changed = False

    if not already_local and (cur_provider or cur_model):
        # Preserve existing cloud provider as a fallback_providers entry (deduplicated)
        cloud_fb: dict[str, Any] = {}
        if cur_provider:
            cloud_fb["provider"] = cur_provider
        if cur_model:
            cloud_fb["model"] = cur_model
        if cur_base_url:
            cloud_fb["base_url"] = cur_base_url

        raw_fb = data.get("fallback_providers")
        if not isinstance(raw_fb, list):
            raw_fb = []
            data["fallback_providers"] = raw_fb

        target_sig = _fallback_signature(cloud_fb)
        existing_sigs = {_fallback_signature(item) for item in raw_fb}
        if target_sig is not None and target_sig not in existing_sigs:
            raw_fb.append(cloud_fb)
            changed = True

    # Set primary model to local slot
    target_provider = "custom"
    if model_cfg.get("provider") != target_provider:
        model_cfg["provider"] = target_provider
        changed = True
    if model_cfg.get(model_key) != local_model:
        model_cfg[model_key] = local_model
        changed = True
    if model_cfg.get("base_url") != local_base_url:
        model_cfg["base_url"] = local_base_url
        changed = True

    if not changed:
        return "verified", False
    return ("updated" if already_local else "switched_local_first"), True


def _write_yaml_atomic(config_path: Path, data: Any, *, rt_yaml: Any = None) -> None:
    if rt_yaml is not None:
        buf = io.StringIO()
        rt_yaml.dump(data, buf)
        dumped = buf.getvalue()
    else:
        dumped = yaml.safe_dump(
            data,
            sort_keys=False,
            default_flow_style=False,
            allow_unicode=True,
        )
    # Validate round-tripped YAML before replacing the live config
    yaml.safe_load(dumped)
    _write_text_atomic_0600(config_path, dumped)


def _write_text_atomic_0600(target_path: Path, content: str) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target_path.parent),
        prefix=f".{target_path.name}.",
        suffix=".tmp",
    )
    tmp_cfg = Path(tmp_name)
    try:
        try:
            os.fchmod(fd, 0o600)
        except (AttributeError, OSError):
            pass
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_cfg, target_path)
    except BaseException:
        try:
            tmp_cfg.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def capture_hermes_baseline(
    *,
    hermes_home: Path,
    run_dir: Path | str | None = None,
    profiles_before: list[dict[str, Any]] | None = None,
    dry_run: bool = False,
    reset_baseline: bool = False,
) -> dict[str, Any]:
    """Capture immutable pre-rollout baseline in `~/.whole_body_compute/run/hermes_baseline.json`."""
    resolved_run = resolve_run_dir(run_dir)
    baseline_path = resolved_run / HERMES_BASELINE_FILENAME

    if baseline_path.is_file() and not reset_baseline:
        return {
            "status": "preserved",
            "path": str(baseline_path),
            "changed": False,
        }

    if dry_run:
        return {
            "status": "would_reset" if baseline_path.is_file() else "would_capture",
            "path": str(baseline_path),
            "changed": True,
        }

    snapshot_path = resolved_run / "hermes_snapshot.json"
    snapshot_summary: dict[str, Any] | None = None
    if snapshot_path.is_file():
        try:
            snap = json.loads(snapshot_path.read_text(encoding="utf-8"))
            if isinstance(snap, dict):
                totals = snap.get("totals") if isinstance(snap.get("totals"), dict) else {}
                snapshot_summary = {
                    "generated_at": snap.get("generated_at"),
                    "total_calls": totals.get("api_calls", snap.get("total_calls")),
                    "local_calls": totals.get("local_calls", snap.get("local_calls")),
                    "local_call_pct": totals.get("local_call_pct", snap.get("local_call_pct")),
                    "api_equiv_usd": totals.get("api_equiv_usd", snap.get("api_equiv_usd")),
                    "cache_read_per_call": totals.get(
                        "cache_read_per_call", snap.get("cache_read_per_call")
                    ),
                }
        except (OSError, ValueError):
            snapshot_summary = None

    payload = {
        "schema_version": 1,
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "hermes_home": str(hermes_home),
        "profiles_before": profiles_before or [],
        "snapshot_baseline": snapshot_summary,
    }
    _write_text_atomic_0600(baseline_path, json.dumps(payload, indent=2) + "\n")
    return {
        "status": "reset" if reset_baseline else "captured",
        "path": str(baseline_path),
        "changed": True,
    }


def _smoke_test_local_agents_mcp(python_executable: str, timeout: float = 5.0) -> dict[str, Any]:
    """Quick JSON-RPC `initialize` + `tools/list` check on `wbc-local-agents-mcp`."""
    init_req = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "wbc-connect-smoke", "version": "1.0"},
            },
        }
    )
    list_req = json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    stdin_payload = f"{init_req}\n{list_req}\n"
    try:
        proc = subprocess.run(
            [python_executable, "-m", "whole_body_compute.mcp.local_agents_server"],
            input=stdin_payload,
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"ok": False, "error": str(exc)}

    tools: list[str] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if isinstance(msg, dict) and msg.get("id") == 2:
            result = msg.get("result")
            if isinstance(result, dict) and isinstance(result.get("tools"), list):
                tools = [
                    str(t.get("name"))
                    for t in result["tools"]
                    if isinstance(t, dict) and t.get("name")
                ]
    return {"ok": "local_scout" in tools, "tools": tools}


def restart_hermes_gateway(
    *,
    dry_run: bool = False,
    run_launchctl: bool | None = None,
    verify: bool = True,
    python_executable: str | None = None,
) -> dict[str, Any]:
    """Gracefully restart `ai.hermes.gateway` LaunchAgent and optionally verify MCP/plugins."""
    if dry_run:
        return {
            "label": HERMES_GATEWAY_LABEL,
            "status": "would_restart",
            "restarted": False,
            "verification": None,
        }

    should_run = (
        run_launchctl
        if run_launchctl is not None
        else (sys.platform == "darwin" and not _in_test_env())
    )
    if not should_run or sys.platform != "darwin":
        return {
            "label": HERMES_GATEWAY_LABEL,
            "status": "skipped",
            "restarted": False,
            "verification": None,
        }

    uid = os.getuid()
    domain_target = f"gui/{uid}/{HERMES_GATEWAY_LABEL}"
    try:
        probe = subprocess.run(
            ["launchctl", "print", domain_target],
            check=False,
            capture_output=True,
            timeout=5,
        )
        if probe.returncode != 0:
            return {
                "label": HERMES_GATEWAY_LABEL,
                "status": "not_loaded",
                "restarted": False,
                "verification": None,
            }
        proc = subprocess.run(
            ["launchctl", "kickstart", "-k", domain_target],
            check=False,
            capture_output=True,
            timeout=10,
        )
        restarted = proc.returncode == 0
        status = "restarted" if restarted else f"rc={proc.returncode}"
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            "label": HERMES_GATEWAY_LABEL,
            "status": f"error:{exc}",
            "restarted": False,
            "verification": None,
        }

    verification: dict[str, Any] | None = None
    if verify and restarted:
        resolved_python = python_executable or sys.executable or shutil.which("python3") or "python3"
        verification = {"mcp_smoke": _smoke_test_local_agents_mcp(resolved_python)}

    return {
        "label": HERMES_GATEWAY_LABEL,
        "status": status,
        "restarted": restarted,
        "verification": verification,
    }


def find_latest_backup(config_path: Path) -> Path | None:
    """Locate the most recent non-symlink `<config_path.name>.bak-*` backup file."""
    prefix = f"{config_path.name}.bak-"
    if not config_path.parent.is_dir():
        return None
    candidates: list[Path] = []
    for item in config_path.parent.iterdir():
        if item.name.startswith(prefix) and not item.is_symlink() and item.is_file():
            candidates.append(item)
    if not candidates:
        return None
    candidates.sort(key=lambda p: (p.name, p.stat().st_mtime), reverse=True)
    return candidates[0]


def _rollback_profile_soul(profile_dir: Path, *, dry_run: bool = False) -> dict[str, Any]:
    """Restore `SOUL.md` from its latest `.bak-*` backup or unwire injected WBC block."""
    from whole_body_compute.integrations.hermes_tuner import (
        LOCAL_SCOUT_SOUL_BEGIN,
        unwire_local_scout_soul,
    )

    soul_path = profile_dir / "SOUL.md"
    if soul_path.is_symlink():
        return {
            "soul_path": str(soul_path),
            "backup_path": None,
            "status": "error",
            "restored": False,
            "error": f"Refusing to restore over symlinked SOUL.md: {soul_path}",
        }

    soul_backup = find_latest_backup(soul_path)
    if soul_backup is not None:
        try:
            backup_text = soul_backup.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            return {
                "soul_path": str(soul_path),
                "backup_path": str(soul_backup),
                "status": "error",
                "restored": False,
                "error": f"Failed to read SOUL.md backup: {exc}",
            }
        if dry_run:
            return {
                "soul_path": str(soul_path),
                "backup_path": str(soul_backup),
                "status": "would_restore",
                "restored": True,
            }
        try:
            _write_text_atomic_0600(soul_path, backup_text)
        except OSError as exc:
            return {
                "soul_path": str(soul_path),
                "backup_path": str(soul_backup),
                "status": "error",
                "restored": False,
                "error": f"Failed to restore SOUL.md: {exc}",
            }
        return {
            "soul_path": str(soul_path),
            "backup_path": str(soul_backup),
            "status": "restored",
            "restored": True,
        }

    if soul_path.is_file():
        try:
            content = soul_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            content = ""
        if LOCAL_SCOUT_SOUL_BEGIN in content:
            unwire_res = unwire_local_scout_soul(soul_path, dry_run=dry_run)
            return {
                "soul_path": str(soul_path),
                "backup_path": None,
                "status": str(unwire_res.get("status", "unchanged")),
                "restored": bool(unwire_res.get("changed")),
            }

    return {
        "soul_path": str(soul_path),
        "backup_path": None,
        "status": "no_backup",
        "restored": False,
    }


def rollback_hermes_connect(
    *,
    hermes_home: Path | str | None = None,
    dry_run: bool = False,
    restart: bool = False,
    run_launchctl: bool | None = None,
) -> dict[str, Any]:
    """Restore the latest `.bak-*` backups for all discovered Hermes configs and SOUL.md files."""
    resolved_home = resolve_hermes_home(hermes_home)
    if not resolved_home.is_dir():
        return {
            "detected": False,
            "status": "not_found",
            "dry_run": dry_run,
            "hermes_home": str(resolved_home),
            "profiles": [],
            "gateway": None,
        }

    configs = discover_hermes_configs(resolved_home)
    profile_results: list[dict[str, Any]] = []
    any_restored = False
    any_error = False

    for entry in configs:
        name = entry["name"]
        cfg_path: Path = entry["config_path"]
        profile_dir: Path = entry["profile_dir"]
        soul_rb = _rollback_profile_soul(profile_dir, dry_run=dry_run)
        if soul_rb.get("restored"):
            any_restored = True
        if soul_rb.get("status") == "error":
            any_error = True

        if cfg_path.is_symlink():
            profile_results.append(
                {
                    "name": name,
                    "config_path": str(cfg_path),
                    "status": "error",
                    "error": f"Refusing to restore over symlinked config: {cfg_path}",
                    "soul_status": soul_rb["status"],
                    "soul_backup_path": soul_rb["backup_path"],
                }
            )
            any_error = True
            continue

        backup_path = find_latest_backup(cfg_path)
        if backup_path is None:
            profile_results.append(
                {
                    "name": name,
                    "config_path": str(cfg_path),
                    "status": "no_backup",
                    "backup_path": None,
                    "soul_status": soul_rb["status"],
                    "soul_backup_path": soul_rb["backup_path"],
                }
            )
            continue

        try:
            backup_text = backup_path.read_text(encoding="utf-8")
            parsed = yaml.safe_load(backup_text)
            if parsed is not None and not isinstance(parsed, dict):
                raise yaml.YAMLError(f"Expected YAML mapping, got {type(parsed).__name__}")
        except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
            profile_results.append(
                {
                    "name": name,
                    "config_path": str(cfg_path),
                    "backup_path": str(backup_path),
                    "status": "error",
                    "error": f"Backup validation failed: {exc}",
                    "soul_status": soul_rb["status"],
                    "soul_backup_path": soul_rb["backup_path"],
                }
            )
            any_error = True
            continue

        if dry_run:
            profile_results.append(
                {
                    "name": name,
                    "config_path": str(cfg_path),
                    "backup_path": str(backup_path),
                    "status": "would_restore",
                    "soul_status": soul_rb["status"],
                    "soul_backup_path": soul_rb["backup_path"],
                }
            )
            any_restored = True
            continue

        try:
            _write_text_atomic_0600(cfg_path, backup_text)
        except OSError as exc:
            profile_results.append(
                {
                    "name": name,
                    "config_path": str(cfg_path),
                    "backup_path": str(backup_path),
                    "status": "error",
                    "error": f"Failed to restore config: {exc}",
                    "soul_status": soul_rb["status"],
                    "soul_backup_path": soul_rb["backup_path"],
                }
            )
            any_error = True
            continue

        any_restored = True
        profile_results.append(
            {
                "name": name,
                "config_path": str(cfg_path),
                "backup_path": str(backup_path),
                "status": "restored",
                "soul_status": soul_rb["status"],
                "soul_backup_path": soul_rb["backup_path"],
            }
        )

    gateway_res: dict[str, Any] | None = None
    if restart and any_restored:
        gateway_res = restart_hermes_gateway(
            dry_run=dry_run,
            run_launchctl=run_launchctl,
            verify=False,
        )

    if any_error and not any_restored:
        overall = "error"
    elif dry_run:
        overall = "dry_run" if any_restored else "no_backups"
    elif any_restored:
        overall = "rolled_back"
    else:
        overall = "no_backups"

    return {
        "detected": True,
        "status": overall,
        "dry_run": dry_run,
        "hermes_home": str(resolved_home),
        "profiles": profile_results,
        "gateway": gateway_res,
    }


def build_hermes_observer_plist(
    *,
    hermes_home: Path,
    python_executable: str | None = None,
    log_dir: Path | None = None,
    interval_sec: int = HERMES_OBSERVER_INTERVAL_SEC,
) -> dict[str, Any]:
    """Build the hourly `com.wholebodycompute.hermes-observer` LaunchAgent plist dict."""
    resolved_python = python_executable or sys.executable or shutil.which("python3") or "python3"
    resolved_logs = log_dir or (Path.home() / ".whole_body_compute" / "logs")
    return {
        "Label": HERMES_OBSERVER_LABEL,
        "ProgramArguments": [
            resolved_python,
            "-m",
            "whole_body_compute.integrations.hermes_observer",
            "--hermes-home",
            str(hermes_home),
        ],
        "StartInterval": int(interval_sec),
        "RunAtLoad": True,
        "ProcessType": "Background",
        "LowPriorityIO": True,
        "StandardOutPath": str(resolved_logs / "hermes_observer.log"),
        "StandardErrorPath": str(resolved_logs / "hermes_observer.log"),
    }


def inspect_observer_launchagent(
    launch_agents_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Read-only inspection of `com.wholebodycompute.hermes-observer.plist`."""
    la_dir = resolve_launch_agents_dir(launch_agents_dir)
    plist_path = la_dir / f"{HERMES_OBSERVER_LABEL}.plist"
    if not plist_path.is_file():
        return {
            "label": HERMES_OBSERVER_LABEL,
            "plist_path": str(plist_path),
            "installed": False,
            "start_interval": None,
        }
    start_interval: int | None = None
    try:
        parsed = plistlib.loads(plist_path.read_bytes())
        if isinstance(parsed, dict) and parsed.get("StartInterval") is not None:
            start_interval = int(parsed["StartInterval"])
    except (OSError, ValueError, plistlib.InvalidFileException):
        pass
    return {
        "label": HERMES_OBSERVER_LABEL,
        "plist_path": str(plist_path),
        "installed": True,
        "start_interval": start_interval,
    }


def install_observer_launchagent(
    *,
    hermes_home: Path,
    launch_agents_dir: Path | str | None = None,
    python_executable: str | None = None,
    dry_run: bool = False,
    run_launchctl: bool | None = None,
) -> dict[str, Any]:
    """Install/verify the hourly `com.wholebodycompute.hermes-observer` LaunchAgent."""
    la_dir = resolve_launch_agents_dir(launch_agents_dir)
    plist_path = la_dir / f"{HERMES_OBSERVER_LABEL}.plist"
    plist_dict = build_hermes_observer_plist(
        hermes_home=hermes_home,
        python_executable=python_executable,
    )
    plist_bytes = plistlib.dumps(plist_dict, fmt=plistlib.FMT_XML, sort_keys=False)

    existed = plist_path.is_file()
    already_identical = existed and plist_path.read_bytes() == plist_bytes

    if dry_run:
        return {
            "label": HERMES_OBSERVER_LABEL,
            "plist_path": str(plist_path),
            "status": "verified" if already_identical else ("would_update" if existed else "would_install"),
            "changed": not already_identical,
            "launchctl": "skipped_dry_run",
        }

    if not already_identical:
        la_dir.mkdir(parents=True, exist_ok=True)
        Path(plist_dict["StandardOutPath"]).parent.mkdir(parents=True, exist_ok=True)
        plist_path.write_bytes(plist_bytes)

    # Determine whether to invoke launchctl
    should_run_launchctl = (
        run_launchctl
        if run_launchctl is not None
        else (sys.platform == "darwin" and launch_agents_dir is None and not _in_test_env())
    )
    launchctl_status = "skipped"
    if should_run_launchctl and sys.platform == "darwin":
        uid = os.getuid()
        domain_target = f"gui/{uid}/{HERMES_OBSERVER_LABEL}"
        try:
            subprocess.run(
                ["launchctl", "bootout", domain_target],
                check=False,
                capture_output=True,
                timeout=5,
            )
            proc = subprocess.run(
                ["launchctl", "bootstrap", f"gui/{uid}", str(plist_path)],
                check=False,
                capture_output=True,
                timeout=5,
            )
            launchctl_status = "bootstrapped" if proc.returncode == 0 else f"rc={proc.returncode}"
        except (OSError, subprocess.SubprocessError) as exc:
            launchctl_status = f"error:{exc}"

    status = "verified" if already_identical else ("updated" if existed else "installed")
    return {
        "label": HERMES_OBSERVER_LABEL,
        "plist_path": str(plist_path),
        "status": status,
        "changed": not already_identical,
        "launchctl": launchctl_status,
    }


def _parse_profiles_csv(local_first_profiles: str | list[str] | tuple[str, ...] | set[str] | None) -> list[str]:
    if not local_first_profiles:
        return []
    if isinstance(local_first_profiles, str):
        raw_items = local_first_profiles.split(",")
    else:
        raw_items = list(local_first_profiles)
    seen: set[str] = set()
    out: list[str] = []
    for item in raw_items:
        name = str(item).strip()
        if name and name not in seen:
            seen.add(name)
            out.append(name)
    return out


def connect_hermes(
    *,
    hermes_home: Path | str | None = None,
    local_first_profiles: str | list[str] | tuple[str, ...] | set[str] | None = None,
    local_model: str | None = None,
    local_base_url: str | None = None,
    dry_run: bool = False,
    install_launchagent: bool = True,
    launch_agents_dir: Path | str | None = None,
    run_launchctl: bool | None = None,
    python_executable: str | None = None,
    probe_local: bool = True,
    run_dir: Path | str | None = None,
    reset_baseline: bool = False,
    restart: bool = False,
    tune: bool = False,
    threshold_tokens: int | None = None,
    wire_soul: bool = False,
) -> dict[str, Any]:
    """Run turn-key `body connect hermes` fleet wiring across all discovered profiles."""
    resolved_home = resolve_hermes_home(hermes_home)
    if not resolved_home.is_dir():
        return {
            "detected": False,
            "status": "not_found",
            "dry_run": dry_run,
            "hermes_home": str(resolved_home),
            "profiles": [],
        }

    resolved_python = python_executable or sys.executable or shutil.which("python3") or "python3"
    requested_local_profiles = _parse_profiles_csv(local_first_profiles)
    requested_local_set = set(requested_local_profiles)

    # Detect local inference slot (only probe network if needed/enabled)
    local_slot = detect_local_slot(
        local_base_url=local_base_url,
        local_model=local_model,
        probe_network=probe_local,
    )

    # 1. Install/verify bundled wbc-shield plugin in root ~/.hermes/plugins/wbc-shield/
    plugin_res = install_wbc_shield_plugin(resolved_home, dry_run=dry_run)
    any_plugin_changed = bool(plugin_res.get("changed"))

    # 2. Discover & wire all config.yaml files + per-profile wbc-shield plugins
    configs = discover_hermes_configs(resolved_home)
    discovered_names = {c["name"] for c in configs}
    missing_local_profiles = [p for p in requested_local_profiles if p not in discovered_names]

    target_mcp_entry = {
        "command": resolved_python,
        "args": ["-m", "whole_body_compute.mcp.local_agents_server"],
    }

    profile_results: list[dict[str, Any]] = []
    profiles_before_snapshot: list[dict[str, Any]] = []
    any_config_changed = False
    any_soul_changed = False
    spend_cliff: dict[str, Any] | None = None
    compaction_tuned: list[dict[str, Any]] = []
    soul_wired: list[dict[str, Any]] = []
    effective_threshold: int | None = None

    if tune:
        from whole_body_compute.integrations.hermes_tuner import (
            analyze_hermes_spend_cliff,
            apply_hermes_compaction_tuning,
        )

        if threshold_tokens is not None and int(threshold_tokens) <= 0:
            raise ValueError(
                f"threshold_tokens must be positive, got {threshold_tokens!r}"
            )
        spend_cliff = analyze_hermes_spend_cliff(resolved_home)
        effective_threshold = (
            int(threshold_tokens)
            if threshold_tokens is not None
            else int(spend_cliff.get("recommended_threshold_tokens") or 65_000)
        )

    if wire_soul:
        from whole_body_compute.integrations.hermes_tuner import wire_local_scout_soul

    for entry in configs:
        name = entry["name"]
        cfg_path: Path = entry["config_path"]
        profile_dir: Path = entry["profile_dir"]

        # 2.0 Install/verify per-profile wbc-shield plugin directory (Hermes isolates profile plugins)
        if profile_dir.resolve() != resolved_home.resolve():
            prof_plugin_res = install_wbc_shield_plugin(profile_dir, dry_run=dry_run)
            if prof_plugin_res.get("changed"):
                any_plugin_changed = True
            prof_plugin_status = str(prof_plugin_res.get("status", "unknown"))
        else:
            prof_plugin_status = str(plugin_res.get("status", "unknown"))

        if cfg_path.is_symlink():
            profile_results.append(
                {
                    "name": name,
                    "config_path": str(cfg_path),
                    "plugin_status": prof_plugin_status,
                    "status": "error",
                    "error": f"Refusing to modify symlinked config file: {cfg_path}",
                }
            )
            continue

        try:
            loaded, rt_yaml = _load_yaml_roundtrip(cfg_path)
        except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
            profile_results.append(
                {
                    "name": name,
                    "config_path": str(cfg_path),
                    "plugin_status": prof_plugin_status,
                    "status": "error",
                    "error": f"Failed to parse YAML: {exc}",
                }
            )
            continue

        if loaded is None:
            data: Any = {}
            rt_yaml = None
        elif isinstance(loaded, dict):
            data = loaded
        else:
            profile_results.append(
                {
                    "name": name,
                    "config_path": str(cfg_path),
                    "plugin_status": prof_plugin_status,
                    "status": "error",
                    "error": f"Expected YAML mapping, got {type(loaded).__name__}",
                }
            )
            continue

        before_prov, before_mod, before_url, _ = _extract_model_fields(data.get("model"))
        profiles_before_snapshot.append(
            {
                "name": name,
                "primary_provider": before_prov,
                "primary_model": before_mod,
                "primary_base_url": before_url,
                "primary_is_local": is_local_route(before_prov, before_url, before_mod),
            }
        )

        cfg_changed = False
        planned_actions: list[str] = []

        # 2a. Register wbc-local-agents-mcp under mcp_servers without clobbering existing keys
        mcp_cfg = data.get("mcp_servers")
        if mcp_cfg is None or not isinstance(mcp_cfg, dict):
            mcp_cfg = {}
            data["mcp_servers"] = mcp_cfg

        if mcp_cfg.get(WBC_MCP_SERVER_KEY) == target_mcp_entry:
            mcp_status = "verified"
        else:
            mcp_status = "updated" if WBC_MCP_SERVER_KEY in mcp_cfg else "added"
            mcp_cfg[WBC_MCP_SERVER_KEY] = dict(target_mcp_entry)
            cfg_changed = True
            planned_actions.append(f"mcp:{mcp_status}")

        # 2b. Enable wbc-shield plugin unless explicitly disabled
        plugins_cfg = data.get("plugins")
        if plugins_cfg is None or not isinstance(plugins_cfg, dict):
            plugins_cfg = {}
            data["plugins"] = plugins_cfg
        disabled_list = plugins_cfg.get("disabled")
        disabled_set = {str(x) for x in disabled_list} if isinstance(disabled_list, list) else set()
        if WBC_PLUGIN_NAME not in disabled_set:
            enabled_list = plugins_cfg.get("enabled")
            if not isinstance(enabled_list, list):
                enabled_list = []
                plugins_cfg["enabled"] = enabled_list
            if WBC_PLUGIN_NAME not in enabled_list:
                enabled_list.append(WBC_PLUGIN_NAME)
                cfg_changed = True
                planned_actions.append("plugin:enabled")

        # 2c. Optional local-first routing flip for explicitly listed profiles
        if name in requested_local_set:
            routing_status, routing_changed = _apply_local_first_routing(
                data,
                local_base_url=local_slot["base_url"],
                local_model=local_slot["model"],
            )
            if routing_changed:
                cfg_changed = True
                planned_actions.append(f"routing:{routing_status}")
        else:
            routing_status = "unchanged"

        backup_path: Path | None = None
        if cfg_changed:
            if not dry_run:
                try:
                    backup_path = create_timestamped_backup(cfg_path)
                    _write_yaml_atomic(cfg_path, data, rt_yaml=rt_yaml)
                except OSError as exc:
                    profile_results.append(
                        {
                            "name": name,
                            "config_path": str(cfg_path),
                            "plugin_status": prof_plugin_status,
                            "status": "error",
                            "error": f"Failed to write config: {exc}",
                        }
                    )
                    continue
            any_config_changed = True

        cur_prov, cur_mod, cur_url, _ = _extract_model_fields(data.get("model"))
        primary_is_local = is_local_route(cur_prov, cur_url, cur_mod)
        fb_list = data.get("fallback_providers") if isinstance(data.get("fallback_providers"), list) else []

        # 2d. Optional empirical compaction tuning for cloud-first profiles
        compaction_res: dict[str, Any] | None = None
        if tune and not primary_is_local and effective_threshold is not None:
            tune_preview = apply_hermes_compaction_tuning(
                cfg_path,
                threshold_tokens=effective_threshold,
                dry_run=True,
            )
            if tune_preview.get("changed"):
                if not dry_run:
                    try:
                        if backup_path is None:
                            backup_path = create_timestamped_backup(cfg_path)
                        compaction_res = apply_hermes_compaction_tuning(
                            cfg_path,
                            threshold_tokens=effective_threshold,
                            dry_run=False,
                        )
                    except OSError as exc:
                        compaction_res = {
                            "config_path": str(cfg_path),
                            "status": "error",
                            "changed": False,
                            "dry_run": False,
                            "error": f"Failed to back up/tune config: {exc}",
                            "changes": {},
                        }
                else:
                    compaction_res = tune_preview
                if compaction_res.get("changed"):
                    cfg_changed = True
                    any_config_changed = True
                    planned_actions.append(f"compaction:{effective_threshold}")
            else:
                compaction_res = tune_preview
            compaction_tuned.append({"profile": name, **compaction_res})

        # 2e. Optional SOUL.md local_scout discipline wiring (with backup)
        soul_res: dict[str, Any] | None = None
        if wire_soul:
            soul_path = profile_dir / "SOUL.md"
            soul_backup_path: Path | None = None
            soul_preview = wire_local_scout_soul(soul_path, dry_run=True)
            if soul_preview.get("changed"):
                if not dry_run:
                    try:
                        if soul_path.is_file() and not soul_path.is_symlink():
                            soul_backup_path = create_timestamped_backup(soul_path)
                        soul_res = wire_local_scout_soul(soul_path, dry_run=False)
                    except OSError as exc:
                        soul_res = {
                            "soul_path": str(soul_path),
                            "status": "error",
                            "changed": False,
                            "dry_run": False,
                            "error": f"Failed to back up/wire SOUL.md: {exc}",
                        }
                else:
                    soul_res = soul_preview
                if soul_res.get("changed"):
                    any_soul_changed = True
                    planned_actions.append(f"soul:{soul_res['status']}")
            else:
                soul_res = soul_preview
            soul_entry = {
                "profile": name,
                **soul_res,
                "backup_path": str(soul_backup_path) if soul_backup_path else None,
            }
            soul_wired.append(soul_entry)
            soul_res = soul_entry

        profile_results.append(
            {
                "name": name,
                "config_path": str(cfg_path),
                "plugin_status": prof_plugin_status,
                "status": (
                    ("would_update" if cfg_changed else "verified")
                    if dry_run
                    else ("updated" if cfg_changed else "verified")
                ),
                "changed": cfg_changed,
                "planned_actions": planned_actions,
                "backup_path": str(backup_path) if backup_path else None,
                "mcp_status": mcp_status,
                "routing_status": routing_status,
                "primary_provider": cur_prov,
                "primary_model": cur_mod,
                "primary_base_url": cur_url,
                "primary_is_local": primary_is_local,
                "fallback_count": len(fb_list),
                "compaction_tuning": compaction_res,
                "soul_wiring": soul_res,
            }
        )

    # 2.5 Capture immutable pre-rollout baseline on first mutating connect (or reset)
    baseline_res: dict[str, Any] | None = None
    if any_config_changed or any_plugin_changed or reset_baseline:
        baseline_res = capture_hermes_baseline(
            hermes_home=resolved_home,
            run_dir=run_dir,
            profiles_before=profiles_before_snapshot,
            dry_run=dry_run,
            reset_baseline=reset_baseline,
        )

    # 3. Install/verify hourly observer LaunchAgent
    if install_launchagent:
        la_res = install_observer_launchagent(
            hermes_home=resolved_home,
            launch_agents_dir=launch_agents_dir,
            python_executable=resolved_python,
            dry_run=dry_run,
            run_launchctl=run_launchctl,
        )
    else:
        la_res = {
            "label": HERMES_OBSERVER_LABEL,
            "plist_path": str(resolve_launch_agents_dir(launch_agents_dir) / f"{HERMES_OBSERVER_LABEL}.plist"),
            "status": "skipped",
            "changed": False,
            "launchctl": "skipped",
        }

    # 4. Optional graceful gateway restart & verification
    gateway_res: dict[str, Any] | None = None
    if restart:
        gateway_res = restart_hermes_gateway(
            dry_run=dry_run,
            run_launchctl=run_launchctl,
            verify=True,
            python_executable=resolved_python,
        )

    any_changed = any_config_changed or any_plugin_changed or any_soul_changed or bool(la_res.get("changed"))
    if dry_run:
        overall_status = "dry_run"
    elif any_changed:
        overall_status = "configured"
    else:
        overall_status = "verified"

    return {
        "detected": True,
        "status": overall_status,
        "dry_run": dry_run,
        "hermes_home": str(resolved_home),
        "local_slot": local_slot,
        "plugin": plugin_res,
        "launchagent": la_res,
        "baseline": baseline_res,
        "gateway": gateway_res,
        "profiles": profile_results,
        "missing_local_first_profiles": missing_local_profiles,
        "spend_cliff": spend_cliff,
        "compaction_tuned": compaction_tuned,
        "soul_wired": soul_wired,
    }


def get_hermes_connect_status(
    *,
    hermes_home: Path | str | None = None,
    launch_agents_dir: Path | str | None = None,
    probe_local: bool = True,
) -> dict[str, Any]:
    """Read-only status report for `body connect hermes --status`."""
    resolved_home = resolve_hermes_home(hermes_home)
    if not resolved_home.is_dir():
        return {
            "detected": False,
            "status": "not_found",
            "hermes_home": str(resolved_home),
            "plugin": inspect_wbc_shield_plugin(resolved_home),
            "launchagent": inspect_observer_launchagent(launch_agents_dir),
            "profiles": [],
        }

    plugin_info = inspect_wbc_shield_plugin(resolved_home)
    la_info = inspect_observer_launchagent(launch_agents_dir)
    local_slot = detect_local_slot(probe_network=probe_local)

    profiles_out: list[dict[str, Any]] = []
    for entry in discover_hermes_configs(resolved_home):
        cfg_path: Path = entry["config_path"]
        profile_dir: Path = entry["profile_dir"]
        prof_plugin = (
            plugin_info
            if profile_dir.resolve() == resolved_home.resolve()
            else inspect_wbc_shield_plugin(profile_dir)
        )
        try:
            loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, yaml.YAMLError):
            loaded = None
        data = loaded if isinstance(loaded, dict) else {}

        mcp_cfg = data.get("mcp_servers") if isinstance(data.get("mcp_servers"), dict) else {}
        has_mcp = WBC_MCP_SERVER_KEY in mcp_cfg
        has_any_wbc_mcp = has_mcp or ("wbc-local-agents" in mcp_cfg)

        plugins_cfg = data.get("plugins") if isinstance(data.get("plugins"), dict) else {}
        enabled_list = plugins_cfg.get("enabled") if isinstance(plugins_cfg.get("enabled"), list) else []
        disabled_list = plugins_cfg.get("disabled") if isinstance(plugins_cfg.get("disabled"), list) else []
        shield_enabled = (WBC_PLUGIN_NAME in enabled_list) and (WBC_PLUGIN_NAME not in disabled_list)

        cur_prov, cur_mod, cur_url, _ = _extract_model_fields(data.get("model"))
        fb_list = data.get("fallback_providers") if isinstance(data.get("fallback_providers"), list) else []

        profiles_out.append(
            {
                "name": entry["name"],
                "config_path": str(cfg_path),
                "wbc_local_agents_mcp": has_mcp,
                "mcp_registered": has_any_wbc_mcp,
                "plugin_installed": bool(prof_plugin.get("installed")),
                "plugin_status": prof_plugin.get("status"),
                "shield_enabled": shield_enabled,
                "primary_provider": cur_prov,
                "primary_model": cur_mod,
                "primary_base_url": cur_url,
                "primary_is_local": is_local_route(cur_prov, cur_url, cur_mod),
                "fallback_providers": fb_list,
            }
        )

    all_ready = (
        bool(plugin_info.get("installed"))
        and bool(la_info.get("installed"))
        and bool(profiles_out)
        and all(p["wbc_local_agents_mcp"] and p["plugin_installed"] for p in profiles_out)
    )

    return {
        "detected": True,
        "status": "ready" if all_ready else "partial",
        "hermes_home": str(resolved_home),
        "local_slot": local_slot,
        "plugin": plugin_info,
        "launchagent": la_info,
        "profiles": profiles_out,
    }


def format_hermes_connect_report(result: dict[str, Any]) -> str:
    """Format terminal summary for `body connect hermes`."""
    if not result.get("detected"):
        return (
            "\nWHOLE BODY COMPUTE - HERMES FLEET SHIELD (`body connect hermes`)\n"
            + "═" * 72
            + f"\n  • Status:     NOT FOUND ({result.get('hermes_home')} does not exist)\n"
            + "  • Next Step:  Install/initialize Hermes Agent first, then re-run `body connect hermes`.\n"
        )

    dry_tag = " [DRY RUN]" if result.get("dry_run") else ""
    slot = result.get("local_slot") or {}
    plugin = result.get("plugin") or {}
    la = result.get("launchagent") or {}

    lines = [
        f"\nWHOLE BODY COMPUTE - HERMES FLEET SHIELD (`body connect hermes`){dry_tag}",
        "═" * 72,
        f"  • Hermes Home:    {result.get('hermes_home')}",
        f"  • Status:         {str(result.get('status', 'unknown')).upper()}",
        f"  • Local Slot:     {slot.get('backend', 'none')} @ {slot.get('base_url')} (model={slot.get('model')}, available={slot.get('available')})",
        f"  • Shield Plugin:  {plugin.get('status')} -> {plugin.get('path')}",
        f"  • Observer Agent: {la.get('status')} ({la.get('label')}) -> {la.get('plist_path')}",
        f"  • Profiles ({len(result.get('profiles') or [])}):",
    ]
    for p in result.get("profiles") or []:
        route_tag = "LOCAL" if p.get("primary_is_local") else "CLOUD"
        bak_note = f", backup={Path(p['backup_path']).name}" if p.get("backup_path") else ""
        lines.append(
            f"      - {p['name']}: {p.get('status')} "
            f"[mcp={p.get('mcp_status')}, routing={p.get('routing_status')}, "
            f"primary={route_tag}({p.get('primary_provider')}/{p.get('primary_model')}), "
            f"fallbacks={p.get('fallback_count', 0)}{bak_note}]"
        )

    missing = result.get("missing_local_first_profiles") or []
    if missing:
        lines.append(f"  • Warning:        Requested local-first profiles not found: {', '.join(missing)}")

    baseline = result.get("baseline")
    if isinstance(baseline, dict):
        lines.append(f"  • Baseline:       {baseline.get('status')} -> {baseline.get('path')}")

    gateway = result.get("gateway")
    if isinstance(gateway, dict):
        lines.append(f"  • Gateway:        {gateway.get('status')} ({gateway.get('label')})")

    return "\n".join(lines) + "\n"


def format_hermes_rollback_report(result: dict[str, Any]) -> str:
    """Format terminal summary for `body connect hermes --rollback`."""
    if not result.get("detected"):
        return (
            "\nWHOLE BODY COMPUTE - HERMES FLEET ROLLBACK (`body connect hermes --rollback`)\n"
            + "═" * 72
            + f"\n  • Status:     NOT FOUND ({result.get('hermes_home')} does not exist)\n"
        )
    dry_tag = " [DRY RUN]" if result.get("dry_run") else ""
    lines = [
        f"\nWHOLE BODY COMPUTE - HERMES FLEET ROLLBACK (`body connect hermes --rollback`){dry_tag}",
        "═" * 72,
        f"  • Hermes Home:    {result.get('hermes_home')}",
        f"  • Status:         {str(result.get('status', 'unknown')).upper()}",
        f"  • Profiles ({len(result.get('profiles') or [])}):",
    ]
    for p in result.get("profiles") or []:
        bak_note = f" <- {Path(p['backup_path']).name}" if p.get("backup_path") else ""
        err_note = f" ({p['error']})" if p.get("error") else ""
        lines.append(f"      - {p['name']}: {p.get('status')}{bak_note}{err_note}")
    gateway = result.get("gateway")
    if isinstance(gateway, dict):
        lines.append(f"  • Gateway:        {gateway.get('status')} ({gateway.get('label')})")
    return "\n".join(lines) + "\n"


def format_hermes_status_report(status: dict[str, Any]) -> str:
    """Format terminal summary for `body connect hermes --status`."""
    if not status.get("detected"):
        return (
            "\nWHOLE BODY COMPUTE - HERMES FLEET STATUS (`body connect hermes --status`)\n"
            + "═" * 72
            + f"\n  • Status:     NOT FOUND ({status.get('hermes_home')} does not exist)\n"
        )

    slot = status.get("local_slot") or {}
    plugin = status.get("plugin") or {}
    la = status.get("launchagent") or {}

    lines = [
        "\nWHOLE BODY COMPUTE - HERMES FLEET STATUS (`body connect hermes --status`)",
        "═" * 72,
        f"  • Hermes Home:    {status.get('hermes_home')}",
        f"  • Fleet Status:   {str(status.get('status', 'unknown')).upper()}",
        f"  • Local Slot:     {slot.get('backend', 'none')} @ {slot.get('base_url')} (model={slot.get('model')}, available={slot.get('available')})",
        f"  • Shield Plugin:  {plugin.get('status')} ({plugin.get('path')})",
        f"  • Observer Agent: {'installed' if la.get('installed') else 'missing'} ({la.get('label')}, interval={la.get('start_interval')}s)",
        f"  • Profiles ({len(status.get('profiles') or [])}):",
    ]
    for p in status.get("profiles") or []:
        route_tag = "LOCAL" if p.get("primary_is_local") else "CLOUD"
        mcp_tag = "ok" if p.get("wbc_local_agents_mcp") else "missing"
        shield_tag = "on" if p.get("shield_enabled") else "off"
        lines.append(
            f"      - {p['name']}: mcp={mcp_tag}, shield={shield_tag}, "
            f"primary={route_tag}({p.get('primary_provider')}/{p.get('primary_model')}), "
            f"fallbacks={len(p.get('fallback_providers') or [])}"
        )

    return "\n".join(lines) + "\n"


__all__ = [
    "DEFAULT_HERMES_HOME",
    "DEFAULT_LOCAL_MODEL",
    "DEFAULT_MLX_BASE_URL",
    "DEFAULT_OLLAMA_BASE_URL",
    "HERMES_BASELINE_FILENAME",
    "HERMES_GATEWAY_LABEL",
    "HERMES_OBSERVER_INTERVAL_SEC",
    "HERMES_OBSERVER_LABEL",
    "WBC_MCP_SERVER_KEY",
    "WBC_PLUGIN_NAME",
    "build_hermes_observer_plist",
    "capture_hermes_baseline",
    "connect_hermes",
    "create_timestamped_backup",
    "detect_local_slot",
    "discover_hermes_configs",
    "find_latest_backup",
    "format_hermes_connect_report",
    "format_hermes_rollback_report",
    "format_hermes_status_report",
    "get_hermes_connect_status",
    "inspect_observer_launchagent",
    "inspect_wbc_shield_plugin",
    "install_observer_launchagent",
    "install_wbc_shield_plugin",
    "resolve_hermes_home",
    "resolve_launch_agents_dir",
    "resolve_run_dir",
    "restart_hermes_gateway",
    "rollback_hermes_connect",
]
