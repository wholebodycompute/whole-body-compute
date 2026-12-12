"""Table-driven connector for the 7 Google AI Ultra pilot coding agents.

Supports `hermes`, `opencode`, `pi`, `omp`, `openclaw`, `amp`, and `fx` (plus
`"all"`): wires `wbc-local-agents` MCP (`local_scout` $0.00 AST/Metal slicer)
with `AI_AGENT=<slug>`, optionally configures `--local-metal` (`:9379/v1` MLX
or `:11434/v1` Ollama), creates timestamped `.bak-YYYYMMDD-HHMMSS` (`0o600`)
backups before modifying existing files, supports `--dry-run`, `--status`, and
`--rollback`, and NEVER reads, mutates, or deletes any OAuth/auth/Keychain
credentials.
"""

from __future__ import annotations

import copy
import json
import os
import re
import shutil
import sys
import tempfile
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from whole_body_compute.integrations.hermes_connect import (
    _load_yaml_roundtrip,
    _probe_openai_models,
    _write_text_atomic_0600,
    _write_yaml_atomic,
    connect_hermes,
    discover_hermes_configs,
    find_latest_backup,
    get_hermes_connect_status,
    rollback_hermes_connect,
)

PILOT_AGENTS: tuple[str, ...] = (
    "hermes",
    "opencode",
    "pi",
    "omp",
    "openclaw",
    "amp",
    "fx",
)
MCP_SERVER_KEY = "wbc-local-agents"
LOCAL_METAL_PROVIDER_KEY = "wbc-local-metal"
DEFAULT_MLX_BASE_URL = "http://127.0.0.1:9379/v1"
DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434/v1"
DEFAULT_LOCAL_METAL_MODEL = "body-coder-mlx"

_FORBIDDEN_CREDENTIAL_NAMES = re.compile(
    r"(^auth(\.|$)|oauth|credential|keychain|\.key$|\.pem$)",
    re.IGNORECASE,
)


def _assert_safe_config_path(path: Path) -> None:
    """Refuse any path resembling an auth/OAuth/credential file."""
    if _FORBIDDEN_CREDENTIAL_NAMES.search(path.name):
        raise ValueError(f"Refusing to touch credential/auth file: {path}")


def _resolve_home(home_dir: Path | str | None = None) -> Path:
    return Path(home_dir).expanduser() if home_dir is not None else Path.home()


def _resolve_pi_agent_dir(home: Path, *, isolated_home: bool) -> Path:
    if not isolated_home:
        pi_coding = os.environ.get("PI_CODING_AGENT_DIR", "").strip()
        if pi_coding:
            return Path(pi_coding).expanduser()
        pi_cfg = os.environ.get("PI_CONFIG_DIR", "").strip()
        if pi_cfg:
            p = Path(pi_cfg).expanduser()
            return (p / "agent") if (p.name == ".pi" or (p / "agent").is_dir()) else p
    return home / ".pi" / "agent"


def _resolve_mcp_command(python_executable: str | None = None) -> tuple[str, list[str]]:
    binary = shutil.which("wbc-local-agents-mcp")
    if binary:
        return binary, []
    py = python_executable or sys.executable or shutil.which("python3") or "python3"
    return py, ["-m", "whole_body_compute.mcp.local_agents_server"]


_MACOS_SYSTEM_ROOT_SYMLINKS = frozenset({"/var", "/tmp", "/etc"})


def _has_symlink_in_chain(path: Path) -> bool:
    """Return True if `path` or any non-system parent directory is a symlink."""
    if path.is_symlink() or path.parent.is_symlink():
        return True
    for anc in path.parents:
        if os.name == "posix" and sys.platform == "darwin" and str(anc) in _MACOS_SYSTEM_ROOT_SYMLINKS:
            continue
        if anc.is_symlink():
            return True
    return False


def create_timestamped_backup(config_path: Path) -> Path:
    """Atomically back up `config_path` to `<path>.bak-YYYYMMDD-HHMMSS` with `0o600` permissions."""
    if _has_symlink_in_chain(config_path):
        raise OSError(f"Refusing to back up symlinked config file or parent: {config_path}")
    _assert_safe_config_path(config_path)
    raw_bytes = config_path.read_bytes()
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup_path = config_path.with_name(f"{config_path.name}.bak-{ts}")
    counter = 1
    while backup_path.exists() or backup_path.is_symlink():
        backup_path = config_path.with_name(f"{config_path.name}.bak-{ts}-{counter}")
        counter += 1
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{backup_path.name}.",
        suffix=".tmp",
        dir=str(backup_path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        os.chmod(fd, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(raw_bytes)
        if backup_path.is_symlink():
            raise OSError(f"Refusing symlinked backup target: {backup_path}")
        os.replace(tmp_path, backup_path)
        os.chmod(backup_path, 0o600)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return backup_path


def detect_local_metal_slot(
    *,
    local_base_url: str | None = None,
    local_model: str | None = None,
    probe_network: bool = True,
    probe_timeout: float = 0.6,
) -> dict[str, Any]:
    """Detect `:9379/v1` (`body-coder-mlx`) or explicit `--local-base-url` (e.g. `:11434/v1`)."""
    clean_url = (
        local_base_url.strip()
        if isinstance(local_base_url, str) and local_base_url.strip()
        else None
    )
    clean_model = (
        local_model.strip()
        if isinstance(local_model, str) and local_model.strip()
        else None
    )

    def _backend_for(url: str) -> str:
        if ":9379" in url:
            return "mlx"
        if ":11434" in url:
            return "ollama"
        return "custom"

    if clean_url and clean_model:
        return {
            "available": True,
            "backend": _backend_for(clean_url),
            "base_url": clean_url,
            "model": clean_model,
            "models": [clean_model],
        }

    target_url = clean_url or DEFAULT_MLX_BASE_URL
    if probe_network:
        models = _probe_openai_models(target_url, timeout=probe_timeout)
        if models is not None:
            chosen = clean_model or (
                DEFAULT_LOCAL_METAL_MODEL
                if DEFAULT_LOCAL_METAL_MODEL in models
                else (models[0] if models else DEFAULT_LOCAL_METAL_MODEL)
            )
            return {
                "available": True,
                "backend": _backend_for(target_url),
                "base_url": target_url,
                "model": chosen,
                "models": models,
            }

    return {
        "available": False,
        "backend": _backend_for(target_url),
        "base_url": target_url,
        "model": clean_model or DEFAULT_LOCAL_METAL_MODEL,
        "models": [],
    }


def _strip_jsonc_comments(raw: str) -> str:
    """Strip `//` and `/* */` comments outside JSON string literals."""
    out: list[str] = []
    i = 0
    n = len(raw)
    in_str = False
    escape = False
    while i < n:
        ch = raw[i]
        if in_str:
            out.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
        elif ch == "/" and i + 1 < n and raw[i + 1] == "/":
            while i < n and raw[i] != "\n":
                i += 1
        elif ch == "/" and i + 1 < n and raw[i + 1] == "*":
            i += 2
            while i + 1 < n and not (raw[i] == "*" and raw[i + 1] == "/"):
                i += 1
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _load_json_mapping(path: Path) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8")
    if not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except ValueError:
        parsed = json.loads(_strip_jsonc_comments(raw))
    if not isinstance(parsed, dict):
        raise TypeError(f"Expected JSON object in {path}, got {type(parsed).__name__}")
    return parsed


def _apply_config_file(
    path: Path,
    *,
    fmt: str,
    mutate_fn: Callable[[dict[str, Any]], None],
    dry_run: bool,
) -> dict[str, Any]:
    """Idempotently load, backup (`0o600`), mutate, and atomically write a JSON/YAML file."""
    _assert_safe_config_path(path)
    if _has_symlink_in_chain(path):
        return {
            "path": str(path),
            "status": "error",
            "changed": False,
            "error": f"Refusing to modify symlinked config or parent: {path}",
        }

    existed = path.is_file()
    rt_yaml: Any = None
    try:
        if existed:
            if fmt == "yaml":
                loaded, rt_yaml = _load_yaml_roundtrip(path)
                if loaded is None:
                    data: dict[str, Any] = {}
                    rt_yaml = None
                elif isinstance(loaded, dict):
                    data = loaded
                else:
                    raise TypeError(f"Expected YAML mapping in {path}, got {type(loaded).__name__}")
            else:
                data = _load_json_mapping(path)
        else:
            data = {}
    except (OSError, UnicodeDecodeError, ValueError, TypeError, yaml.YAMLError) as exc:
        return {
            "path": str(path),
            "status": "error",
            "changed": False,
            "error": str(exc),
        }

    before = copy.deepcopy(dict(data))
    mutate_fn(data)
    changed = (not existed) or (dict(data) != before)
    if not changed:
        return {"path": str(path), "status": "verified", "changed": False, "backup_path": None}

    if dry_run:
        return {
            "path": str(path),
            "status": "would_update" if existed else "would_create",
            "changed": True,
            "backup_path": None,
        }

    backup_path: Path | None = None
    try:
        if existed:
            backup_path = create_timestamped_backup(path)
        if fmt == "yaml":
            _write_yaml_atomic(path, data, rt_yaml=rt_yaml)
        else:
            _write_text_atomic_0600(path, json.dumps(data, indent=2) + "\n")
    except OSError as exc:
        return {
            "path": str(path),
            "status": "error",
            "changed": False,
            "error": str(exc),
        }

    return {
        "path": str(path),
        "status": "updated" if existed else "created",
        "changed": True,
        "backup_path": str(backup_path) if backup_path else None,
    }


def _merge_env(container: dict[str, Any], env_key: str, slug: str) -> dict[str, str]:
    existing = container.get(MCP_SERVER_KEY)
    prev_env = existing.get(env_key) if isinstance(existing, dict) else None
    merged = {str(k): str(v) for k, v in prev_env.items()} if isinstance(prev_env, dict) else {}
    merged["AI_AGENT"] = slug
    return merged


def _ensure_dict(parent: dict[str, Any], key: str) -> dict[str, Any]:
    val = parent.get(key)
    if not isinstance(val, dict):
        val = {}
        parent[key] = val
    return val


def _build_mcp_mutations(
    slug: str,
    home: Path,
    *,
    isolated_home: bool,
    cmd: str,
    args: list[str],
    local_metal: bool,
    base_url: str,
    model: str,
) -> tuple[list[Path], list[tuple[Path, str, Callable[[dict[str, Any]], None]]]]:
    """Return `(detect_dirs, [(config_path, fmt, mutate_fn), ...])` for non-Hermes agents."""
    pi_agent_dir = _resolve_pi_agent_dir(home, isolated_home=isolated_home)

    if slug == "opencode":
        cfg = home / ".config" / "opencode" / "opencode.json"

        def _mut_opencode(data: dict[str, Any]) -> None:
            mcp = _ensure_dict(data, "mcp")
            servers = _ensure_dict(mcp, "servers")
            legacy_entry = mcp.pop(MCP_SERVER_KEY, None)
            if isinstance(legacy_entry, dict) and MCP_SERVER_KEY not in servers:
                servers[MCP_SERVER_KEY] = legacy_entry
            servers[MCP_SERVER_KEY] = {
                "type": "local",
                "command": [cmd, *args],
                "enabled": True,
                "environment": _merge_env(servers, "environment", "opencode"),
            }
            if local_metal:
                prov_root = _ensure_dict(data, "provider")
                metal_prov = _ensure_dict(prov_root, LOCAL_METAL_PROVIDER_KEY)
                models_map = _ensure_dict(metal_prov, "models")
                models_map[model] = {"name": f"{model} (WBC Local Metal)"}
                metal_prov.update(
                    {
                        "npm": "@ai-sdk/openai-compatible",
                        "name": "WBC Local Metal ($0)",
                        "options": {"baseURL": base_url, "apiKey": "wbc-local"},
                        "models": models_map,
                    }
                )
                data["model"] = f"{LOCAL_METAL_PROVIDER_KEY}/{model}"

        return [cfg.parent, home / ".local" / "share" / "opencode"], [(cfg, "json", _mut_opencode)]

    if slug == "pi":
        mcp_path = pi_agent_dir / "mcp.json"
        models_path = pi_agent_dir / "models.json"

        def _mut_pi_mcp(data: dict[str, Any]) -> None:
            servers = _ensure_dict(data, "mcpServers")
            servers[MCP_SERVER_KEY] = {
                "command": cmd,
                "args": list(args),
                "env": _merge_env(servers, "env", "pi"),
            }

        ops: list[tuple[Path, str, Callable[[dict[str, Any]], None]]] = [
            (mcp_path, "json", _mut_pi_mcp)
        ]
        if local_metal:

            def _mut_pi_models(data: dict[str, Any]) -> None:
                provs = _ensure_dict(data, "providers")
                provs[LOCAL_METAL_PROVIDER_KEY] = {
                    "baseUrl": base_url,
                    "api": "openai-completions",
                    "apiKey": "wbc-local",
                    "models": [
                        {
                            "id": model,
                            "name": f"{model} (WBC Local Metal)",
                            "contextWindow": 32768,
                            "maxTokens": 8192,
                        }
                    ],
                }

            ops.append((models_path, "json", _mut_pi_models))
        return [pi_agent_dir, home / ".pi"], ops

    if slug == "omp":
        omp_agent = home / ".omp" / "agent"

        def _mut_omp_mcp(data: dict[str, Any]) -> None:
            servers = _ensure_dict(data, "mcpServers")
            servers[MCP_SERVER_KEY] = {
                "command": cmd,
                "args": list(args),
                "env": _merge_env(servers, "env", "omp"),
            }

        ops = [(omp_agent / "mcp.json", "json", _mut_omp_mcp)]
        profiles_dir = home / ".omp" / "profiles"
        if profiles_dir.is_dir() and not profiles_dir.is_symlink():
            for entry in sorted(profiles_dir.iterdir(), key=lambda p: p.name):
                if entry.is_symlink():
                    continue
                if entry.is_dir() and not (entry / "agent").is_symlink():
                    ops.append((entry / "agent" / "mcp.json", "json", _mut_omp_mcp))
        if local_metal:

            def _mut_omp_models_yml(data: dict[str, Any]) -> None:
                provs = _ensure_dict(data, "providers")
                provs[LOCAL_METAL_PROVIDER_KEY] = {
                    "baseUrl": base_url,
                    "api": "openai-completions",
                    "apiKey": "wbc-local",
                    "models": [
                        {
                            "id": model,
                            "name": f"{model} (WBC Local Metal)",
                            "reasoning": False,
                            "contextWindow": 131072,
                            "maxTokens": 8192,
                        }
                    ],
                }
                roles = _ensure_dict(data, "modelRoles")
                roles["default"] = f"{LOCAL_METAL_PROVIDER_KEY}/{model}"

            def _mut_omp_models_json(data: dict[str, Any]) -> None:
                provs = _ensure_dict(data, "providers")
                provs[LOCAL_METAL_PROVIDER_KEY] = {
                    "baseUrl": base_url,
                    "api": "openai-completions",
                    "apiKey": "wbc-local",
                    "models": [
                        {
                            "id": model,
                            "name": f"{model} (WBC Local Metal)",
                            "reasoning": False,
                            "contextWindow": 131072,
                            "maxTokens": 8192,
                        }
                    ],
                }

            ops.append((omp_agent / "models.yml", "yaml", _mut_omp_models_yml))
            ops.append((omp_agent / "models.json", "json", _mut_omp_models_json))
        return [omp_agent, home / ".omp"], ops

    if slug == "openclaw":
        cfg = home / ".openclaw" / "openclaw.json"

        def _mut_openclaw(data: dict[str, Any]) -> None:
            mcp = _ensure_dict(data, "mcp")
            servers = _ensure_dict(mcp, "servers")
            servers[MCP_SERVER_KEY] = {
                "command": cmd,
                "args": list(args),
                "env": _merge_env(servers, "env", "openclaw"),
            }
            if local_metal:
                models_blk = _ensure_dict(data, "models")
                models_blk["mode"] = "merge"
                provs = _ensure_dict(models_blk, "providers")
                provs[LOCAL_METAL_PROVIDER_KEY] = {
                    "baseUrl": base_url,
                    "apiKey": "wbc-local",
                    "api": "openai-completions",
                    "models": [{"id": model, "name": f"{model} (WBC Local Metal)"}],
                }
                agents_blk = _ensure_dict(data, "agents")
                defaults_blk = _ensure_dict(agents_blk, "defaults")
                model_blk = _ensure_dict(defaults_blk, "model")
                model_blk["primary"] = f"{LOCAL_METAL_PROVIDER_KEY}/{model}"

        return [cfg.parent], [(cfg, "json", _mut_openclaw)]

    if slug == "amp":
        cfg = home / ".config" / "amp" / "settings.json"

        def _mut_amp(data: dict[str, Any]) -> None:
            servers = _ensure_dict(data, "amp.mcpServers")
            servers[MCP_SERVER_KEY] = {
                "command": cmd,
                "args": list(args),
                "env": _merge_env(servers, "env", "amp"),
            }

        return [cfg.parent], [(cfg, "json", _mut_amp)]

    if slug == "fx":
        cfg = home / ".fx" / "mcp.json"
        settings_cfg = home / ".fx" / "settings.json"

        def _mut_fx(data: dict[str, Any]) -> None:
            mcp = _ensure_dict(data, "mcp")
            mcp[MCP_SERVER_KEY] = {
                "type": "stdio",
                "command": cmd,
                "args": list(args),
                "env": _merge_env(mcp, "env", "fx"),
            }
            if isinstance(data.get("mcpServers"), dict):
                ms = data["mcpServers"]
                ms[MCP_SERVER_KEY] = {
                    "command": cmd,
                    "args": list(args),
                    "env": _merge_env(ms, "env", "fx"),
                }

        ops_fx: list[tuple[Path, str, Callable[[dict[str, Any]], None]]] = [
            (cfg, "json", _mut_fx)
        ]
        if local_metal:

            def _mut_fx_settings(data: dict[str, Any]) -> None:
                provs = _ensure_dict(data, "providers")
                provs[LOCAL_METAL_PROVIDER_KEY] = {
                    "protocol": "openai-chat-completions",
                    "base_url": base_url,
                    "auth": {"type": "none"},
                }
                if not data.get("provider"):
                    data["provider"] = LOCAL_METAL_PROVIDER_KEY
                if not data.get("model"):
                    data["model"] = model

            ops_fx.append((settings_cfg, "json", _mut_fx_settings))

        return [cfg.parent], ops_fx

    raise ValueError(f"Unknown pilot agent target: {slug!r}")


def _normalize_targets(targets: str | Sequence[str] | None) -> tuple[list[str], bool]:
    if targets is None or targets == "all":
        return list(PILOT_AGENTS), True
    raw_items = [s.strip().lower() for s in targets.split(",")] if isinstance(targets, str) else [str(s).strip().lower() for s in targets]
    cleaned = [item for item in raw_items if item]
    if not cleaned:
        raise ValueError("No connect target specified.")
    if "all" in cleaned:
        return list(PILOT_AGENTS), True
    unknown = [t for t in cleaned if t not in PILOT_AGENTS]
    if unknown:
        raise ValueError(f"Unknown connect target(s): {', '.join(unknown)}. Valid: all, {', '.join(PILOT_AGENTS)}")
    deduped: list[str] = []
    for item in cleaned:
        if item not in deduped:
            deduped.append(item)
    return deduped, False


def _known_agent_config_paths(slug: str, home: Path, *, isolated_home: bool) -> list[tuple[Path, str]]:
    _, ops = _build_mcp_mutations(
        slug,
        home,
        isolated_home=isolated_home,
        cmd="python3",
        args=[],
        local_metal=True,
        base_url=DEFAULT_MLX_BASE_URL,
        model=DEFAULT_LOCAL_METAL_MODEL,
    )
    return [(p, fmt) for p, fmt, _ in ops]


def connect_pilot_agents(
    targets: str | Sequence[str] = "all",
    *,
    home_dir: Path | str | None = None,
    hermes_home: Path | str | None = None,
    launch_agents_dir: Path | str | None = None,
    run_dir: Path | str | None = None,
    local_metal: bool = False,
    local_model: str | None = None,
    local_base_url: str | None = None,
    local_first_profiles: str | Sequence[str] | None = None,
    dry_run: bool = False,
    create_missing: bool = False,
    probe_local: bool = True,
    python_executable: str | None = None,
    install_launchagent: bool = True,
    run_launchctl: bool | None = None,
    restart: bool = False,
    reset_baseline: bool = False,
    tune: bool = False,
    threshold_tokens: int | None = None,
    wire_soul: bool = False,
) -> dict[str, Any]:
    """Wire `wbc-local-agents` MCP (and optional `--local-metal`) across pilot harnesses."""
    selected, is_all = _normalize_targets(targets)
    isolated = home_dir is not None
    home = _resolve_home(home_dir)
    cmd, args = _resolve_mcp_command(python_executable)
    slot = detect_local_metal_slot(
        local_base_url=local_base_url,
        local_model=local_model,
        probe_network=probe_local,
    )

    agents_out: dict[str, Any] = {}
    files_modified: list[str] = []
    backups_created: list[str] = []
    errors: list[str] = []
    any_detected = False
    any_changed = False

    for slug in selected:
        if slug == "hermes":
            eff_hermes_home = Path(hermes_home).expanduser() if hermes_home is not None else (home / ".hermes" if isolated else None)
            eff_la_dir = launch_agents_dir if launch_agents_dir is not None else (home / "Library" / "LaunchAgents" if isolated else None)
            eff_run_dir = run_dir if run_dir is not None else (home / ".whole_body_compute" / "run" if isolated else None)

            eff_profiles = local_first_profiles
            if local_metal and (eff_profiles is None or str(eff_profiles).strip().lower() == "all"):
                discovered = discover_hermes_configs(eff_hermes_home)
                eff_profiles = ",".join(c["name"] for c in discovered) if discovered else None

            h_res = connect_hermes(
                hermes_home=eff_hermes_home,
                local_first_profiles=eff_profiles,
                local_model=slot["model"] if (local_metal or local_model) else local_model,
                local_base_url=slot["base_url"] if (local_metal or local_base_url) else local_base_url,
                dry_run=dry_run,
                install_launchagent=install_launchagent,
                launch_agents_dir=eff_la_dir,
                run_launchctl=run_launchctl,
                python_executable=python_executable,
                probe_local=probe_local,
                run_dir=eff_run_dir,
                reset_baseline=reset_baseline,
                restart=restart,
                tune=tune,
                threshold_tokens=threshold_tokens,
                wire_soul=wire_soul,
            )
            agents_out["hermes"] = h_res
            if h_res.get("detected"):
                any_detected = True
            for p in h_res.get("profiles") or []:
                if p.get("changed"):
                    any_changed = True
                    files_modified.append(str(p.get("config_path")))
                if p.get("backup_path"):
                    backups_created.append(str(p["backup_path"]))
                if p.get("status") == "error" and p.get("error"):
                    errors.append(f"hermes:{p.get('name')}: {p['error']}")
            continue

        detect_dirs, ops = _build_mcp_mutations(
            slug,
            home,
            isolated_home=isolated,
            cmd=cmd,
            args=args,
            local_metal=local_metal,
            base_url=slot["base_url"],
            model=slot["model"],
        )
        binary_found = (not isolated) and bool(shutil.which(slug))
        dir_or_file_found = any(d.is_dir() for d in detect_dirs) or any(p.is_file() for p, _, _ in ops)
        detected = dir_or_file_found or binary_found
        should_wire = detected or (not is_all) or create_missing

        if not should_wire:
            agents_out[slug] = {
                "agent": slug,
                "detected": False,
                "status": "not_found",
                "local_metal": local_metal,
                "files": [],
            }
            continue

        any_detected = True
        file_results: list[dict[str, Any]] = []
        agent_errors: list[str] = []
        agent_changed = False
        for cfg_path, fmt, mut_fn in ops:
            f_res = _apply_config_file(cfg_path, fmt=fmt, mutate_fn=mut_fn, dry_run=dry_run)
            file_results.append(f_res)
            if f_res.get("changed"):
                agent_changed = True
                any_changed = True
                files_modified.append(f_res["path"])
            if f_res.get("backup_path"):
                backups_created.append(f_res["backup_path"])
            if f_res.get("status") == "error":
                msg = f"{slug}: {f_res.get('error')}"
                agent_errors.append(msg)
                errors.append(msg)

        if agent_errors:
            agent_status = "error"
        elif dry_run:
            agent_status = "would_update" if agent_changed else "verified"
        elif agent_changed:
            agent_status = "configured"
        else:
            agent_status = "verified"

        agents_out[slug] = {
            "agent": slug,
            "detected": detected or create_missing or (not is_all),
            "status": agent_status,
            "changed": agent_changed,
            "local_metal": local_metal,
            "local_metal_mode": ("mcp_only" if (local_metal and slug == "amp") else ("enabled" if local_metal else "off")),
            "files": file_results,
        }

    if errors and not any_changed and not dry_run:
        overall = "error"
    elif errors:
        overall = "partial_error"
    elif not any_detected:
        overall = "not_found"
    elif dry_run:
        overall = "dry_run"
    elif any_changed:
        overall = "configured"
    else:
        overall = "verified"

    return {
        "ok": (overall in ("configured", "verified", "dry_run")),
        "detected": any_detected,
        "status": overall,
        "dry_run": dry_run,
        "local_metal": local_metal,
        "local_slot": slot,
        "mcp_command": {"command": cmd, "args": args},
        "targets": selected,
        "agents": agents_out,
        "files_modified": files_modified,
        "backups_created": backups_created,
        "errors": errors,
    }


def get_pilot_agents_status(
    targets: str | Sequence[str] | None = None,
    *,
    home_dir: Path | str | None = None,
    hermes_home: Path | str | None = None,
    launch_agents_dir: Path | str | None = None,
    probe_local: bool = True,
) -> dict[str, Any]:
    """Read-only status check across all 7 Google AI Ultra pilot harnesses."""
    selected, _ = _normalize_targets(targets)
    isolated = home_dir is not None
    home = _resolve_home(home_dir)
    slot = detect_local_metal_slot(probe_network=probe_local)

    agents_out: dict[str, Any] = {}
    detected_agents: list[str] = []
    configured_agents: list[str] = []
    local_metal_agents: list[str] = []

    for slug in selected:
        if slug == "hermes":
            eff_h = Path(hermes_home).expanduser() if hermes_home is not None else (home / ".hermes" if isolated else None)
            eff_la = launch_agents_dir if launch_agents_dir is not None else (home / "Library" / "LaunchAgents" if isolated else None)
            hst = get_hermes_connect_status(hermes_home=eff_h, launch_agents_dir=eff_la, probe_local=probe_local)
            profiles = hst.get("profiles") or []
            mcp_ok = bool(hst.get("detected")) and bool(profiles) and all(p.get("mcp_registered") for p in profiles)
            local_ok = bool(profiles) and any(p.get("primary_is_local") for p in profiles)
            if hst.get("detected"):
                detected_agents.append("hermes")
            if mcp_ok:
                configured_agents.append("hermes")
            if local_ok:
                local_metal_agents.append("hermes")
            agents_out["hermes"] = {**hst, "mcp_configured": mcp_ok, "local_metal_configured": local_ok}
            continue

        detect_dirs, ops = _build_mcp_mutations(
            slug,
            home,
            isolated_home=isolated,
            cmd="python3",
            args=[],
            local_metal=True,
            base_url=slot["base_url"],
            model=slot["model"],
        )
        binary_found = (not isolated) and bool(shutil.which(slug))
        cfg_paths = [p for p, _, _ in ops]
        detected = binary_found or any(d.is_dir() for d in detect_dirs) or any(p.is_file() for p in cfg_paths)

        mcp_ok = False
        local_ok = slug == "amp"
        backups: list[str] = []
        for p, fmt in [(path, f) for path, f, _ in ops]:
            bak = find_latest_backup(p)
            if bak is not None:
                backups.append(str(bak))
            if not p.is_file():
                continue
            try:
                loaded = (yaml.safe_load(p.read_text(encoding="utf-8")) or {}) if fmt == "yaml" else _load_json_mapping(p)
            except (OSError, UnicodeDecodeError, ValueError, TypeError, yaml.YAMLError):
                continue
            if not isinstance(loaded, dict):
                continue
            if slug == "opencode":
                mcp_blk = loaded.get("mcp")
                servers_blk = mcp_blk.get("servers") if isinstance(mcp_blk, dict) else None
                mcp_ok = isinstance(servers_blk, dict) and (MCP_SERVER_KEY in servers_blk)
                prov_blk = loaded.get("provider")
                local_ok = isinstance(prov_blk, dict) and (LOCAL_METAL_PROVIDER_KEY in prov_blk)
            elif slug in ("pi", "omp") and p.name == "mcp.json":
                if MCP_SERVER_KEY in (loaded.get("mcpServers") or {}):
                    mcp_ok = True
            elif slug in ("pi", "omp") and p.name in ("models.json", "models.yml"):
                if LOCAL_METAL_PROVIDER_KEY in (loaded.get("providers") or {}):
                    local_ok = True
            elif slug == "openclaw":
                mcp_ok = MCP_SERVER_KEY in ((loaded.get("mcp") or {}).get("servers") or {})
                local_ok = LOCAL_METAL_PROVIDER_KEY in (((loaded.get("models") or {}).get("providers")) or {})
            elif slug == "amp":
                mcp_ok = MCP_SERVER_KEY in (loaded.get("amp.mcpServers") or {})
            elif slug == "fx" and p.name == "mcp.json":
                mcp_ok = MCP_SERVER_KEY in (loaded.get("mcp") or {}) or MCP_SERVER_KEY in (loaded.get("mcpServers") or {})
            elif slug == "fx" and p.name == "settings.json":
                local_ok = LOCAL_METAL_PROVIDER_KEY in (loaded.get("providers") or {})

        if slug in ("pi", "omp"):
            models_check = any(
                (p.name in ("models.json", "models.yml") and p.is_file())
                for p in cfg_paths
            )
            if not models_check:
                local_ok = False

        if detected:
            detected_agents.append(slug)
        if mcp_ok:
            configured_agents.append(slug)
        if mcp_ok and local_ok:
            local_metal_agents.append(slug)

        agents_out[slug] = {
            "agent": slug,
            "detected": detected,
            "mcp_configured": mcp_ok,
            "local_metal_configured": (local_ok if slug != "amp" else mcp_ok),
            "config_paths": [str(p) for p in cfg_paths if p.is_file()],
            "backups_available": backups,
        }

    if not detected_agents:
        overall = "not_found"
    elif set(detected_agents).issubset(set(configured_agents)):
        overall = "ready"
    else:
        overall = "partial"

    return {
        "detected": bool(detected_agents),
        "status": overall,
        "targets": selected,
        "detected_agents": detected_agents,
        "configured_agents": configured_agents,
        "local_metal_agents": local_metal_agents,
        "local_slot": slot,
        "agents": agents_out,
    }


def rollback_pilot_agents(
    targets: str | Sequence[str] = "all",
    *,
    home_dir: Path | str | None = None,
    hermes_home: Path | str | None = None,
    dry_run: bool = False,
    restart: bool = False,
    run_launchctl: bool | None = None,
) -> dict[str, Any]:
    """Restore the latest `.bak-*` backup for each targeted pilot harness."""
    selected, _ = _normalize_targets(targets)
    isolated = home_dir is not None
    home = _resolve_home(home_dir)

    agents_out: dict[str, Any] = {}
    restored_files: list[str] = []
    any_detected = False
    any_restored = False
    any_error = False

    for slug in selected:
        if slug == "hermes":
            eff_h = Path(hermes_home).expanduser() if hermes_home is not None else (home / ".hermes" if isolated else None)
            hrb = rollback_hermes_connect(
                hermes_home=eff_h,
                dry_run=dry_run,
                restart=restart,
                run_launchctl=run_launchctl,
            )
            agents_out["hermes"] = hrb
            if hrb.get("detected"):
                any_detected = True
            for p in hrb.get("profiles") or []:
                if p.get("status") in ("restored", "would_restore"):
                    any_restored = True
                    restored_files.append(str(p.get("config_path")))
                if p.get("status") == "error":
                    any_error = True
            continue

        file_results: list[dict[str, Any]] = []
        for cfg_path, fmt in _known_agent_config_paths(slug, home, isolated_home=isolated):
            if _has_symlink_in_chain(cfg_path):
                file_results.append({"path": str(cfg_path), "status": "error", "error": "Symlinked config or parent"})
                any_error = True
                continue
            backup = find_latest_backup(cfg_path)
            if backup is None:
                continue
            any_detected = True
            try:
                text = backup.read_text(encoding="utf-8")
                if fmt == "yaml":
                    parsed = yaml.safe_load(text)
                    if parsed is not None and not isinstance(parsed, dict):
                        raise ValueError("Backup YAML is not a mapping")
                else:
                    _ = json.loads(_strip_jsonc_comments(text)) if text.strip() else {}
            except (OSError, UnicodeDecodeError, ValueError, yaml.YAMLError) as exc:
                file_results.append({"path": str(cfg_path), "backup_path": str(backup), "status": "error", "error": str(exc)})
                any_error = True
                continue

            if dry_run:
                file_results.append({"path": str(cfg_path), "backup_path": str(backup), "status": "would_restore"})
                any_restored = True
                restored_files.append(str(cfg_path))
                continue

            _write_text_atomic_0600(cfg_path, text)
            file_results.append({"path": str(cfg_path), "backup_path": str(backup), "status": "restored"})
            any_restored = True
            restored_files.append(str(cfg_path))

        agents_out[slug] = {
            "agent": slug,
            "detected": bool(file_results),
            "status": ("dry_run" if dry_run and file_results else ("restored" if file_results else "no_backups")),
            "files": file_results,
        }

    if any_error and not any_restored:
        overall = "error"
    elif dry_run:
        overall = "dry_run" if any_restored else "no_backups"
    elif any_restored:
        overall = "rolled_back"
    else:
        overall = "no_backups"

    return {
        "ok": (overall in ("rolled_back", "dry_run", "no_backups")),
        "detected": any_detected or any_restored,
        "status": overall,
        "dry_run": dry_run,
        "targets": selected,
        "agents": agents_out,
        "restored_files": restored_files,
    }


def format_pilot_connect_report(result: dict[str, Any]) -> str:
    """Format terminal summary for `body connect <all|agent>`."""
    dry_tag = " [DRY RUN]" if result.get("dry_run") else ""
    slot = result.get("local_slot") or {}
    mcp = result.get("mcp_command") or {}
    lines = [
        f"\nWHOLE BODY COMPUTE - PILOT AGENTS CONNECT (`body connect`){dry_tag}",
        "═" * 72,
        f"  • Status:      {str(result.get('status', 'unknown')).upper()}",
        f"  • MCP Server:  {mcp.get('command')} {' '.join(mcp.get('args') or [])}".rstrip(),
        f"  • Local Metal: {'ON' if result.get('local_metal') else 'OFF'} ({slot.get('base_url')} | model={slot.get('model')} | live={slot.get('available')})",
        "  • Agents:",
    ]
    for slug, info in (result.get("agents") or {}).items():
        st = str(info.get("status", "unknown"))
        if slug == "hermes":
            profs = len(info.get("profiles") or [])
            lines.append(f"      - {slug:<10} {st} (profiles={profs})")
        else:
            files = ", ".join(Path(f["path"]).name for f in (info.get("files") or [])) or "-"
            lines.append(f"      - {slug:<10} {st} (files={files})")
    if result.get("errors"):
        lines.append("  • Errors:      " + "; ".join(result["errors"]))
    return "\n".join(lines) + "\n"


def format_pilot_status_report(status: dict[str, Any]) -> str:
    """Format terminal summary for `body connect <all|agent> --status`."""
    slot = status.get("local_slot") or {}
    lines = [
        "\nWHOLE BODY COMPUTE - PILOT AGENTS STATUS (`body connect --status`)",
        "═" * 72,
        f"  • Status:      {str(status.get('status', 'unknown')).upper()}",
        f"  • Local Metal: {slot.get('base_url')} (model={slot.get('model')}, live={slot.get('available')})",
        "  • Agents:",
    ]
    for slug, info in (status.get("agents") or {}).items():
        det = "detected" if info.get("detected") else "absent"
        mcp = "ok" if info.get("mcp_configured") else "missing"
        lm = "on" if info.get("local_metal_configured") else "off"
        lines.append(f"      - {slug:<10} {det:<9} mcp={mcp:<7} local_metal={lm}")
    return "\n".join(lines) + "\n"


def format_pilot_rollback_report(result: dict[str, Any]) -> str:
    """Format terminal summary for `body connect <all|agent> --rollback`."""
    dry_tag = " [DRY RUN]" if result.get("dry_run") else ""
    lines = [
        f"\nWHOLE BODY COMPUTE - PILOT AGENTS ROLLBACK{dry_tag}",
        "═" * 72,
        f"  • Status:      {str(result.get('status', 'unknown')).upper()}",
        f"  • Restored:    {len(result.get('restored_files') or [])} file(s)",
    ]
    for slug, info in (result.get("agents") or {}).items():
        lines.append(f"      - {slug:<10} {info.get('status', 'unknown')}")
    return "\n".join(lines) + "\n"


__all__ = [
    "DEFAULT_LOCAL_METAL_MODEL",
    "DEFAULT_MLX_BASE_URL",
    "DEFAULT_OLLAMA_BASE_URL",
    "LOCAL_METAL_PROVIDER_KEY",
    "MCP_SERVER_KEY",
    "PILOT_AGENTS",
    "connect_pilot_agents",
    "create_timestamped_backup",
    "detect_local_metal_slot",
    "format_pilot_connect_report",
    "format_pilot_rollback_report",
    "format_pilot_status_report",
    "get_pilot_agents_status",
    "rollback_pilot_agents",
]
