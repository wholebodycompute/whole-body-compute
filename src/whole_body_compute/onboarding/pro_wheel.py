"""Companion Pro Wheel Verification, Extraction & Installer (`whole-body-compute-pro`).

Split from `whole_body_compute.onboarding.pro_loader` to keep both modules cleanly
under the 750-line budget while preserving lazy startup imports (no eager `zipfile`
or `urllib.request` loading when importing `pro_loader`).
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

from whole_body_compute._lazy_regex import lazy_compile

_SAFE_WHEEL_NAME_RE = lazy_compile(r"^[A-Za-z0-9._-]+-[0-9][A-Za-z0-9._-]*-py3-none-any\.whl$")
_DIST_INFO_DIR_RE = lazy_compile(r"^whole_body_compute_pro-[0-9][A-Za-z0-9._-]*\.dist-info$")
_SHA256_HEX_RE = lazy_compile(r"^[0-9a-f]{64}$")


def verify_pro_wheel_archive(wheel_path: Path) -> dict[str, Any]:
    """
    Strictly audit a `whole-body-compute-pro` `.whl` archive BEFORE any installer executes:
      1. Rejects duplicate zip entries, zip symlinks, path traversal, `.pth`, and `sitecustomize.py`.
      2. Enforces strict namespace confinement (`whole_body_compute_pro/` + `whole_body_compute_pro-<ver>.dist-info/`).
      3. Verifies 100% PEP 427 `RECORD` coverage with non-empty `sha256=` digests and exact byte sizes.
    """
    import csv
    import zipfile

    from whole_body_compute.onboarding import pro_loader

    with zipfile.ZipFile(wheel_path, "r") as zf:
        infos = zf.infolist()
        names = [info.filename for info in infos]
        if len(names) != len(set(names)):
            raise ValueError(f"Wheel '{wheel_path.name}' contains duplicate zip entries.")

        if not any(n.startswith(f"{pro_loader.PRO_NAMESPACE}/") and not n.endswith("/") for n in names):
            raise ValueError(f"Wheel '{wheel_path.name}' does not contain `{pro_loader.PRO_NAMESPACE}` package.")

        dist_infos: set[str] = set()
        for info in infos:
            member = info.filename
            mode = info.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise ValueError(f"Symlink entry forbidden in wheel archive: {member}")
            if "\\" in member or member.startswith("/") or ".." in member.split("/"):
                raise ValueError(f"Unsafe path in wheel archive: {member}")
            if member.lower().endswith(".pth"):
                raise ValueError(f"Executable .pth startup file forbidden in wheel archive: {member}")

            top_segment = member.split("/", 1)[0]
            if top_segment == pro_loader.PRO_NAMESPACE:
                continue
            if _DIST_INFO_DIR_RE.match(top_segment):
                dist_infos.add(top_segment)
                continue
            raise ValueError(
                f"Foreign top-level entry '{member}' forbidden in `{pro_loader.PRO_PACKAGE_NAME}` wheel."
            )

        if len(dist_infos) != 1:
            raise ValueError(
                f"Wheel '{wheel_path.name}' must contain exactly 1 whole_body_compute_pro .dist-info directory."
            )

        dist_info_dir = next(iter(dist_infos))
        record_arc = f"{dist_info_dir}/RECORD"
        if record_arc not in names:
            raise ValueError(f"Wheel '{wheel_path.name}' is missing PEP 427 {record_arc}.")

        expected_hashes: dict[str, tuple[str, int]] = {}
        record_text = zf.read(record_arc).decode("utf-8")
        reader = csv.reader(io.StringIO(record_text))
        for row in reader:
            if not row or not row[0]:
                continue
            arc_path = row[0]
            hash_spec = row[1] if len(row) > 1 else ""
            size_spec = row[2] if len(row) > 2 else ""
            if arc_path == record_arc:
                continue
            if not hash_spec.startswith("sha256=") or not hash_spec.split("=", 1)[1]:
                raise ValueError(
                    f"Wheel RECORD entry '{arc_path}' is missing required sha256= digest."
                )
            if not size_spec.isdigit():
                raise ValueError(
                    f"Wheel RECORD entry '{arc_path}' is missing exact byte length."
                )
            expected_hashes[arc_path] = (hash_spec.split("=", 1)[1], int(size_spec))

        verified_files = 0
        for member in names:
            if member.endswith("/") or member == record_arc:
                continue
            if member not in expected_hashes:
                raise ValueError(
                    f"Unrecorded file '{member}' in wheel '{wheel_path.name}' (missing from RECORD)."
                )
            data = zf.read(member)
            exp_b64, exp_len = expected_hashes[member]
            actual_b64 = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
            if actual_b64 != exp_b64:
                raise ValueError(f"Wheel RECORD SHA-256 mismatch for '{member}'.")
            if len(data) != exp_len:
                raise ValueError(f"Wheel RECORD byte length mismatch for '{member}'.")
            verified_files += 1

    return {"dist_info": dist_info_dir, "verified_files": verified_files}


def _verify_and_extract_wheel_purelib(wheel_path: Path, target_dir: Path) -> None:
    """Validate PEP 427 RECORD SHA-256 digests and atomically extract a pure-Python Pro wheel."""
    import zipfile

    from whole_body_compute.onboarding import pro_loader

    verify_pro_wheel_archive(wheel_path)
    target_root = target_dir.resolve()
    target_root.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(wheel_path, "r") as zf:
        names = zf.namelist()
        for member in names:
            dest = (target_root / member).resolve()
            if not dest.is_relative_to(target_root):
                raise ValueError(f"Unsafe path traversal detected in wheel entry: {member}")

        # Remove stale whole_body_compute_pro package & dist-info directories before clean extraction
        stale_pkg = target_root / pro_loader.PRO_NAMESPACE
        if stale_pkg.is_dir():
            shutil.rmtree(stale_pkg)
        for existing in target_root.glob("whole_body_compute_pro-*.dist-info"):
            if existing.is_dir():
                shutil.rmtree(existing)

        for member in names:
            if member.endswith("/"):
                (target_root / member).mkdir(parents=True, exist_ok=True)
                continue
            dest = target_root / member
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(zf.read(member))


def install_pro_wheel(
    wheel_path: Path | str,
    python_executable: str | None = None,
    target_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Audit and install a `whole-body-compute-pro` `.whl` archive into the active environment."""
    import sysconfig
    import zipfile
    from pathlib import Path

    from whole_body_compute.core.env import wbc_path_env
    from whole_body_compute.onboarding import pro_loader

    src_whl = Path(wheel_path).expanduser().resolve()
    if not src_whl.is_file():
        raise ValueError(f"Pro wheel file not found: {src_whl}")
    if src_whl.suffix.lower() != ".whl":
        raise ValueError(f"Expected a .whl archive, got: {src_whl.name}")

    py_exe = python_executable or sys.executable
    env_target = target_dir or wbc_path_env("WBC_PRO_INSTALL_TARGET")
    installer_used = "purelib_pep427"

    with tempfile.TemporaryDirectory(prefix="wbc-pro-whl-stage-") as stage_tmp:
        os.chmod(stage_tmp, 0o700)
        whl = Path(stage_tmp) / src_whl.name
        shutil.copy2(src_whl, whl)
        os.chmod(whl, 0o600)

        if not zipfile.is_zipfile(whl):
            raise ValueError(f"Invalid wheel archive (not a valid zip file): {src_whl.name}")

        # Mandatory pre-install cryptographic & namespace confinement verification on isolated staged copy
        verify_pro_wheel_archive(whl)

        if env_target:
            dest_dir = Path(env_target).expanduser().resolve()
            _verify_and_extract_wheel_purelib(whl, dest_dir)
            if str(dest_dir) not in sys.path:
                sys.path.append(str(dest_dir))
            installer_used = "target_pep427"
        else:
            installed_ok = False
            uv_bin = shutil.which("uv")
            if uv_bin:
                proc_uv = subprocess.run(
                    [uv_bin, "pip", "install", "--python", py_exe, "--no-deps", "--reinstall", str(whl)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if proc_uv.returncode == 0:
                    installed_ok = True
                    installer_used = "uv_pip"

            if not installed_ok:
                proc_pip = subprocess.run(
                    [py_exe, "-m", "pip", "install", "--no-deps", "--force-reinstall", "--no-index", str(whl)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if proc_pip.returncode == 0:
                    installed_ok = True
                    installer_used = "pip"

            if not installed_ok:
                # Fallback for minimal/pip-less venvs or PEP 668 externally-managed environments
                if Path(py_exe).resolve() == Path(sys.executable).resolve():
                    purelib = Path(sysconfig.get_path("purelib"))
                else:
                    probe = subprocess.run(
                        [py_exe, "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
                        capture_output=True,
                        text=True,
                        check=True,
                    )
                    purelib = Path(probe.stdout.strip())
                try:
                    _verify_and_extract_wheel_purelib(whl, purelib)
                    installer_used = "purelib_pep427"
                except PermissionError:
                    user_sp = pro_loader._get_user_pro_site_packages()
                    _verify_and_extract_wheel_purelib(whl, user_sp)
                    if str(user_sp) not in sys.path:
                        sys.path.append(str(user_sp))
                    installer_used = "user_site_pep427"

    pro_loader.clear_pro_module_cache(unload_sys_modules=True)
    plugin_state = pro_loader.discover_pro_plugin_status()
    return {
        "installed": True,
        "status": "installed",
        "installer": installer_used,
        "wheel_name": src_whl.name,
        "version": plugin_state.get("version"),
        "entry_points": plugin_state.get("entry_points", []),
    }


def _extract_wheel_filename_from_headers(headers: Any, default_version: str) -> str:
    """Resolve a sanitized PEP 427 wheel filename from HTTP response headers."""
    from pathlib import Path

    candidates: list[str] = []
    if headers is not None:
        x_name = headers.get("X-Wheel-Filename")
        if x_name:
            candidates.append(str(x_name).strip())
        c_disp = headers.get("Content-Disposition") or ""
        m = re.search(r'filename="?([^";\r\n]+)"?', str(c_disp))
        if m:
            candidates.append(m.group(1).strip())

    for cand in candidates:
        base = Path(cand).name
        if _SAFE_WHEEL_NAME_RE.match(base):
            return base

    clean_ver = re.sub(r"[^A-Za-z0-9._-]", "", default_version or "0.1.0") or "0.1.0"
    return f"whole_body_compute_pro-{clean_ver}-py3-none-any.whl"


def download_and_install_pro_wheel(
    polar_key: str,
    wheel_url: str | None = None,
    version: str | None = None,
    activation_id: str | None = None,
    python_executable: str | None = None,
    target_dir: Path | str | None = None,
    timeout: float = 20.0,
) -> dict[str, Any]:
    """Exchange a verified Polar license key at the Cloudflare Worker gate and install the Pro wheel."""
    import urllib.error
    import urllib.parse
    import urllib.request
    from pathlib import Path

    from whole_body_compute import __version__ as wbc_version
    from whole_body_compute.core.env import wbc_str_env
    from whole_body_compute.onboarding import pro_loader

    clean_key = (polar_key or "").strip()
    if not clean_key:
        raise ValueError("License key is required to download whole-body-compute-pro.")

    target_ver = (version or wbc_version or "0.1.0").strip()
    raw_url = (wheel_url or wbc_str_env("WBC_PRO_WHEEL_URL", pro_loader.DEFAULT_PRO_WHEEL_URL)).strip()
    parsed = pro_loader.validate_http_endpoint_url(raw_url, label="WBC_PRO_WHEEL_URL")

    query_params = dict(urllib.parse.parse_qsl(parsed.query, keep_blank_values=True))
    if "version" not in query_params and not parsed.path.endswith(".whl"):
        query_params["version"] = target_ver
    final_url = urllib.parse.urlunsplit(
        (
            parsed.scheme,
            parsed.netloc,
            parsed.path,
            urllib.parse.urlencode(query_params),
            parsed.fragment,
        )
    )

    headers: dict[str, str] = {
        "Authorization": f"Bearer {clean_key}",
        "Accept": "application/octet-stream, application/zip, application/json",
        "User-Agent": f"WholeBodyCompute/{target_ver}",
    }
    if activation_id:
        headers["X-Polar-Activation-Id"] = str(activation_id).strip()

    req = urllib.request.Request(final_url, headers=headers, method="GET")
    opener = pro_loader._build_safe_wheel_opener()

    try:
        with opener.open(req, timeout=timeout) as resp:
            wheel_bytes = resp.read(pro_loader.MAX_WHEEL_BYTES + 1)
            if len(wheel_bytes) > pro_loader.MAX_WHEEL_BYTES:
                raise RuntimeError(
                    f"Pro wheel response exceeded maximum allowed size ({pro_loader.MAX_WHEEL_BYTES // (1024 * 1024)} MiB)."
                )
            resp_headers = resp.headers
    except urllib.error.HTTPError as err:
        detail = f"HTTP {err.code}"
        try:
            err_payload = json.loads(err.read(65536).decode("utf-8", errors="ignore"))
            if isinstance(err_payload, dict):
                detail = str(err_payload.get("error") or err_payload.get("detail") or detail)
        except (OSError, ValueError, TypeError):
            detail = f"HTTP {err.code}"
        raise RuntimeError(f"Pro wheel gate rejected download ({detail}).") from err
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise RuntimeError(f"Failed to download Pro wheel from gate: {exc}") from exc

    raw_expected_sha = (resp_headers.get("X-Wheel-SHA256") if resp_headers else None) or ""
    expected_sha256 = raw_expected_sha.strip().lower()
    if not expected_sha256:
        raise RuntimeError("Pro wheel gate response missing required X-Wheel-SHA256 integrity header.")
    if not _SHA256_HEX_RE.match(expected_sha256):
        raise RuntimeError("Pro wheel gate returned malformed X-Wheel-SHA256 header.")
    actual_sha256 = hashlib.sha256(wheel_bytes).hexdigest().lower()
    if actual_sha256 != expected_sha256:
        raise RuntimeError("Downloaded Pro wheel failed SHA-256 integrity verification.")

    wheel_filename = _extract_wheel_filename_from_headers(resp_headers, default_version=target_ver)
    with tempfile.TemporaryDirectory(prefix="wbc_pro_wheel_") as tmp_dir:
        tmp_whl = Path(tmp_dir) / wheel_filename
        tmp_whl.write_bytes(wheel_bytes)
        res = install_pro_wheel(
            wheel_path=tmp_whl,
            python_executable=python_executable,
            target_dir=target_dir,
        )
        res["source"] = "remote_gate"
        return res
