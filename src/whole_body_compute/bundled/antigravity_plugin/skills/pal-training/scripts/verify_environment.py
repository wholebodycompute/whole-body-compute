"""
Environment & 5-Organ Daemon Health Checker for the `pal-training` Skill.
Verifies Whole Body Compute data directory (`~/.whole_body_compute`), Foveal Vision socket,
Sovereign Foveal Memory (`:9382` / optional `:3030` Screenpipe), optional VoiceFi Pal HUD (`:5141`),
and macOS Accessibility permissions.
"""

from __future__ import annotations

import json
import os
import shutil
import urllib.request
from pathlib import Path
from typing import Any


def resolve_wbc_data_dir() -> Path:
    env_dir = os.environ.get("WBC_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    home = Path.home()
    wbc = home / ".whole_body_compute"
    if wbc.exists():
        return wbc
    vf = home / ".voicefi"
    if vf.exists():
        return vf
    return wbc


def check_endpoint(name: str, url: str) -> dict[str, Any]:
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            data = resp.read().decode("utf-8")
            try:
                parsed: Any = json.loads(data)
            except json.JSONDecodeError:
                parsed = data[:100]
            return {"name": name, "status": "ONLINE", "http_code": resp.status, "payload": parsed}
    except (OSError, ValueError) as exc:
        return {"name": name, "status": "OFFLINE", "error": str(exc)}


def main() -> int:
    print("=" * 64)
    print("PAL-TRAINING - WHOLE BODY COMPUTE ENVIRONMENT & DAEMON CHECK")
    print("=" * 64)

    wbc_dir = resolve_wbc_data_dir()
    foveal_sock = Path(
        os.environ.get("WBC_FOVEAL_SOCKET_PATH") or (wbc_dir / "foveal.sock")
    ).expanduser()
    body_bin = shutil.which("body")
    sock_online = foveal_sock.exists()

    print(f"• WBC Data Dir:             [{wbc_dir}]")
    print(f"• `body` CLI Binary:        [{'FOUND' if body_bin else 'MISSING'}]")
    print(
        f"• Foveal Socket (`Eyes`):   [{'ONLINE' if sock_online else 'COLD (on-demand AX active)'}] ({foveal_sock})"
    )

    # 1. Sovereign Foveal Memory (:9382) or optional Screenpipe (:3030)
    fm_check = check_endpoint("Sovereign Foveal Memory", "http://127.0.0.1:9382/health")
    if fm_check["status"] == "ONLINE":
        print("• Foveal Memory (:9382):    [ONLINE]")
    else:
        sp_check = check_endpoint("Screenpipe OCR Server", "http://127.0.0.1:3030/search?limit=1")
        print(f"• Foveal Memory (:9382):    [OFFLINE] (Screenpipe :3030 {sp_check['status']})")

    # 2. Optional VoiceFi Pal HUD Bridge (:5141)
    pal_check = check_endpoint(
        "VoiceFi Pal Training API", "http://127.0.0.1:5141/api/pal/training/status"
    )
    if pal_check["status"] == "ONLINE":
        payload = pal_check["payload"] if isinstance(pal_check["payload"], dict) else {}
        active = payload.get("active", False)
        steps = payload.get("step_count", 0)
        print(f"• VoiceFi Pal HUD (:5141):  [ONLINE] (Active: {active}, Steps: {steps})")
    else:
        print(
            "• VoiceFi Pal HUD (:5141):  [OPTIONAL / OFFLINE] (Direct `PalTrainer` Python/CLI mode ready)"
        )

    # 3. macOS Accessibility Check
    has_ax = False
    try:
        from ApplicationServices import AXIsProcessTrusted

        has_ax = bool(AXIsProcessTrusted())
    except (ImportError, OSError):
        has_ax = False
    ax_status = "ENABLED" if has_ax else "ATTENTION NEEDED (Check System Settings > Accessibility)"
    print(f"• macOS Accessibility:      [{ax_status}]")

    print("=" * 64)
    ready = has_ax and (bool(body_bin) or wbc_dir.exists())
    if ready:
        print("✓ Whole Body Compute is ready for Pal demonstration recording & compilation.")
        print("=" * 64)
        return 0
    print("⚠️ Grant macOS Accessibility permission and ensure `body` is installed before recording.")
    print("=" * 64)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
