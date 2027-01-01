"""Dynamic Pro Plugin Bridge & Wheel Installer (`whole-body-compute-pro`).

Bridges Open-Core Pro stubs (`whole_body_compute.*`) to the proprietary
`whole-body-compute-pro` companion wheel via Python entry points
(`whole_body_compute.pro_modules`) when an active `pro`, `team`, or
`enterprise` license is verified by `LicenseManager`.
"""

from __future__ import annotations

import functools
import importlib
import os
import re
import sys
from types import ModuleType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import ssl
    import urllib.parse
    from pathlib import Path

from whole_body_compute._lazy_regex import lazy_compile

PRO_PACKAGE_NAME = "whole-body-compute-pro"
PRO_NAMESPACE = "whole_body_compute_pro"
PRO_ENTRY_POINT_GROUP = "whole_body_compute.pro_modules"
DEFAULT_PRO_WHEEL_URL = "https://pro.wholebodycompute.com/v1/wheel"
MAX_WHEEL_BYTES = 50 * 1024 * 1024  # 50 MiB upper bound for companion wheel download

PRO_MODULE_KEYS: tuple[str, ...] = (
    "rem_sleep",
    "dot_memory",
    "radix_cache",
    "agent_loop",
    "cognitive_sentry",
    "cognitive_capsules",
    "cognitive_glymphatic",
    "telemetry_server",
    "chore_router",
)

PRO_SUBPACKAGES: tuple[str, ...] = (
    "cognitive_capsules_pro",
    "dot_memory_pro",
    "telemetry_pro",
)
_SAFE_PRO_SUBMOD_RE = lazy_compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

OPEN_CORE_MODULE_PATHS: dict[str, str] = {
    "rem_sleep": "whole_body_compute.local.rem_sleep",
    "dot_memory": "whole_body_compute.local.dot_memory",
    "radix_cache": "whole_body_compute.local.radix_cache",
    "agent_loop": "whole_body_compute.local.agent_loop",
    "cognitive_sentry": "whole_body_compute.organs.cognitive_sentry",
    "cognitive_capsules": "whole_body_compute.organs.cognitive_capsules",
    "cognitive_glymphatic": "whole_body_compute.organs.cognitive_glymphatic",
    "telemetry_server": "whole_body_compute.telemetry_server",
    "chore_router": "whole_body_compute.proxy.chore_router",
}

ACTIVE_PRO_TIERS = ("pro", "team", "enterprise")
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

UPGRADE_MESSAGE: str = (
    "Requires Whole Body Compute Pro ($29/mo). "
    "Run: body license --activate <POLAR_KEY> or visit https://wholebodycompute.com/pricing"
)

_LOADED_PRO_MODULES: dict[str, ModuleType] = {}
_LICENSE_ACTIVE_CACHE: dict[tuple[str, str, str], tuple[int, bool]] = {}


class ProUpgradeRequiredError(NotImplementedError):
    """Raised when a Pro/Team capability is invoked without an active Pro+ license or plugin."""


def _normalize_dist_name(name: str) -> str:
    """Normalize a Python distribution name per PEP 503."""
    return re.sub(r"[-_.]+", "-", (name or "").strip()).lower()


def validate_http_endpoint_url(url: str, label: str = "Endpoint URL") -> urllib.parse.SplitResult:
    """Validate that an endpoint URL uses `https://` or loopback-only `http://`."""
    import urllib.parse

    clean = (url or "").strip()
    if not clean:
        raise ValueError(f"{label} cannot be empty.")
    parsed = urllib.parse.urlsplit(clean)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if scheme not in ("https", "http") or not host:
        raise ValueError(
            f"Unsupported URL scheme in {label} ('{parsed.scheme or 'none'}'). Use https:// (or loopback http://)."
        )
    if scheme == "http" and host not in LOOPBACK_HOSTS:
        raise ValueError(
            f"Insecure non-loopback HTTP URL rejected for {label} ('{host}'). Use https://."
        )
    return parsed


_SYSTEM_CA_BUNDLE_CANDIDATES: tuple[str, ...] = (
    "/etc/ssl/cert.pem",
    "/etc/ssl/certs/ca-certificates.crt",
    "/etc/pki/tls/certs/ca-bundle.crt",
)


def build_fallback_ssl_context() -> ssl.SSLContext | None:
    """Return an `ssl.SSLContext` backed by `certifi` or system CA bundles when Python's default store is empty.

    macOS python.org installers ship OpenSSL with zero linked root CAs (`x509_ca == 0`) unless
    `Install Certificates.command` was run or `SSL_CERT_FILE` is set. Returning `None` when
    default CAs are already loaded preserves standard `urllib.request.urlopen` behavior and
    existing test mocks.
    """
    import ssl

    try:
        default_ctx = ssl.create_default_context()
        if int(default_ctx.cert_store_stats().get("x509_ca", 0)) > 0:
            return None
    except (OSError, ssl.SSLError, ValueError):
        pass

    ca_candidates: list[str] = []
    try:
        import certifi  # type: ignore[import-not-found]

        certifi_path = certifi.where()
        if certifi_path:
            ca_candidates.append(str(certifi_path))
    except (ImportError, OSError, AttributeError):
        pass
    ca_candidates.extend(_SYSTEM_CA_BUNDLE_CANDIDATES)

    for ca_path in ca_candidates:
        if not ca_path or not os.path.isfile(ca_path):
            continue
        try:
            ctx = ssl.create_default_context(cafile=ca_path)
            if int(ctx.cert_store_stats().get("x509_ca", 0)) > 0:
                return ctx
        except (OSError, ssl.SSLError, ValueError):
            continue
    return None


def _build_safe_wheel_opener() -> Any:
    """Lazily construct an `urllib.request.OpenerDirector` enforcing redirect safety."""
    import urllib.error
    import urllib.parse
    import urllib.request

    class _SafeWheelRedirectHandler(urllib.request.HTTPRedirectHandler):
        """Prevent `https -> http` downgrades and strip license credentials on cross-origin redirects."""

        def redirect_request(  # type: ignore[override]
            self,
            req: urllib.request.Request,
            fp: Any,
            code: int,
            msg: str,
            headers: Any,
            newurl: str,
        ) -> urllib.request.Request | None:
            orig = urllib.parse.urlsplit(req.full_url)
            dest_full = urllib.parse.urljoin(req.full_url, newurl)
            dest = validate_http_endpoint_url(dest_full, label="Redirect URL")
            if orig.scheme.lower() == "https" and dest.scheme.lower() != "https":
                raise urllib.error.URLError("Refusing HTTPS-to-HTTP downgrade redirect during wheel download.")

            new_req = super().redirect_request(req, fp, code, msg, headers, dest_full)
            if new_req is None:
                return None

            if (orig.scheme.lower(), orig.netloc.lower()) != (dest.scheme.lower(), dest.netloc.lower()):
                for sensitive in (
                    "Authorization",
                    "authorization",
                    "X-Polar-License-Key",
                    "x-polar-license-key",
                    "X-Polar-Activation-Id",
                    "x-polar-activation-id",
                ):
                    new_req.headers.pop(sensitive, None)
                    new_req.unredirected_hdrs.pop(sensitive, None)
            return new_req

    handlers: list[Any] = [_SafeWheelRedirectHandler()]
    fallback_ctx = build_fallback_ssl_context()
    if fallback_ctx is not None:
        handlers.append(urllib.request.HTTPSHandler(context=fallback_ctx))
    return urllib.request.build_opener(*handlers)


_DEFAULT_PACKAGE_ROOT_STR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@functools.lru_cache(maxsize=8)
def _is_open_core_stubbed_cached(root_str: str) -> bool:
    from pathlib import Path

    probe = Path(root_str).resolve() / "local" / "dot_memory.py"
    if not probe.is_file():
        return False
    try:
        head = probe.read_text(encoding="utf-8", errors="ignore")[:2048]
    except OSError:
        return False
    return "__wbc_pro_stub__" in head or "Open-Core Pro Feature Stub" in head


def is_open_core_stubbed(package_root: Path | None = None) -> bool:
    """Return True if the installed `whole_body_compute` tree uses Open-Core Pro stubs."""
    root_str = str(package_root) if package_root is not None else _DEFAULT_PACKAGE_ROOT_STR
    return _is_open_core_stubbed_cached(root_str)


def _get_user_pro_site_packages() -> Path:
    """Return user-writable fallback directory for PEP 668 / read-only Python installations."""
    from pathlib import Path

    try:
        from whole_body_compute.procedural_telemetry import get_wbc_data_dir

        return (get_wbc_data_dir() / "pro_site_packages").expanduser().resolve()
    except (ImportError, OSError, ValueError, RuntimeError):
        return (Path.home() / ".whole_body_compute" / "pro_site_packages").expanduser().resolve()


def _ensure_pro_install_paths() -> None:
    """Ensure `WBC_PRO_INSTALL_TARGET` and user fallback plugin dir are present on `sys.path`."""
    from whole_body_compute.core.env import wbc_path_env

    candidates: list[Path] = []
    env_target = wbc_path_env("WBC_PRO_INSTALL_TARGET")
    if env_target is not None:
        candidates.append(env_target.resolve())
    user_sp = _get_user_pro_site_packages()
    if user_sp.is_dir():
        candidates.append(user_sp)

    added = False
    for cand in candidates:
        cand_str = str(cand)
        if cand.is_dir() and not cand.is_symlink() and cand_str not in sys.path:
            try:
                if hasattr(os, "getuid") and cand.stat().st_uid not in (os.getuid(), 0):
                    continue
            except OSError:
                continue
            sys.path.append(cand_str)
            added = True
    if added:
        importlib.invalidate_caches()


def _resolve_package_root_from_stub(stub_file: str | None) -> Path | None:
    """Locate the `whole_body_compute` directory owning a given stub file path."""
    if not stub_file:
        return None
    from pathlib import Path

    p = Path(stub_file).resolve()
    for parent in p.parents:
        if parent.name == "whole_body_compute" and (parent / "license.py").is_file():
            return parent
    return None


def _file_mtime_ns(path: Path) -> int:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return -1


def is_pro_license_active(
    license_path: Path | None = None,
    stub_file: str | None = None,
) -> bool:
    """Check whether the active license tier unlocks Pro (`pro`, `team`, `enterprise`)."""
    from pathlib import Path

    from whole_body_compute.core.env import wbc_env
    from whole_body_compute.license import LicenseManager, _is_verified_dev_override

    dev_override = _is_verified_dev_override()
    stub_pkg_root = _resolve_package_root_from_stub(stub_file)
    this_pkg_root = Path(__file__).resolve().parents[1]

    mgr = LicenseManager(license_path=license_path)
    resolved_lic = str(mgr.license_path)
    mtime_sig = _file_mtime_ns(mgr.license_path)
    cache_key = (resolved_lic, dev_override, str(stub_pkg_root or ""))

    cached = _LICENSE_ACTIVE_CACHE.get(cache_key)
    if cached is not None and cached[0] == mtime_sig:
        return cached[1]

    # If a stub was loaded directly via spec_from_file_location out of an exported tree
    # while sys.modules['whole_body_compute'] points to the dev monorepo, honor the exported
    # tree's community default unless an explicit license file or verified dev key is active.
    if (
        stub_pkg_root is not None
        and stub_pkg_root != this_pkg_root
        and license_path is None
        and not wbc_env("WBC_LICENSE_PATH")
        and not dev_override
        and mtime_sig == -1
    ):
        _LICENSE_ACTIVE_CACHE[cache_key] = (mtime_sig, False)
        return False

    tier = mgr.get_active_tier() if hasattr(mgr, "get_active_tier") else str(mgr.get_status().get("tier", "community"))
    is_active = tier.lower() in ACTIVE_PRO_TIERS
    _LICENSE_ACTIVE_CACHE[cache_key] = (mtime_sig, is_active)
    return is_active


def discover_pro_plugin_status() -> dict[str, Any]:
    """Inspect installed `whole-body-compute-pro` wheel metadata and entry points."""
    import importlib.metadata
    import importlib.util

    from whole_body_compute import __version__ as wbc_version

    _ensure_pro_install_paths()
    in_tree = not is_open_core_stubbed()
    dist_version: str | None = None
    discovered_eps: list[str] = []

    try:
        dist_version = importlib.metadata.version(PRO_PACKAGE_NAME)
    except (importlib.metadata.PackageNotFoundError, OSError, ValueError):
        dist_version = None

    try:
        eps = importlib.metadata.entry_points(group=PRO_ENTRY_POINT_GROUP)
        valid_eps: set[str] = set()
        for ep in eps:
            if not str(ep.value).startswith(f"{PRO_NAMESPACE}."):
                continue
            ep_dist = getattr(ep, "dist", None)
            if ep_dist is not None and _normalize_dist_name(getattr(ep_dist, "name", "")) != PRO_PACKAGE_NAME:
                continue
            valid_eps.add(ep.name)
        discovered_eps = sorted(valid_eps)
    except (OSError, ValueError, TypeError):
        discovered_eps = []

    ns_spec_found = False
    if dist_version is None and not discovered_eps:
        try:
            spec = importlib.util.find_spec(PRO_NAMESPACE)
            ns_spec_found = spec is not None
            if ns_spec_found:
                pro_init = importlib.import_module(PRO_NAMESPACE)
                dist_version = getattr(pro_init, "__version__", wbc_version)
        except (ImportError, OSError, ValueError, AttributeError):
            ns_spec_found = False

    dist_installed = bool(dist_version is not None or discovered_eps or ns_spec_found)
    version_mismatch = bool(dist_version is not None and dist_version != wbc_version)
    if dist_installed:
        mode = "pro_wheel"
    elif in_tree:
        mode = "in_tree_monorepo"
    else:
        mode = "open_core_stub"

    return {
        "installed": bool(dist_installed or in_tree),
        "distribution_installed": dist_installed,
        "in_tree_monorepo": in_tree,
        "version": dist_version,
        "expected_version": wbc_version,
        "version_mismatch": version_mismatch,
        "entry_points": discovered_eps,
        "mode": mode,
    }


def clear_pro_module_cache(unload_sys_modules: bool = False) -> None:
    """Invalidate cached Pro module references, license lookup cache, and Python import finders."""
    _LOADED_PRO_MODULES.clear()
    _LICENSE_ACTIVE_CACHE.clear()
    _is_open_core_stubbed_cached.cache_clear()
    importlib.invalidate_caches()
    if unload_sys_modules:
        to_remove = [
            mod_name
            for mod_name in list(sys.modules.keys())
            if mod_name == PRO_NAMESPACE or mod_name.startswith(f"{PRO_NAMESPACE}.")
        ]
        for mod_name in to_remove:
            sys.modules.pop(mod_name, None)


def _resolve_pro_module_target(module_key: str, stub_file: str | None = None) -> str | None:
    """Resolve top-level or `_pro` subpackage stub keys into canonical `whole_body_compute_pro.<target>` names."""
    if module_key in PRO_MODULE_KEYS or module_key in PRO_SUBPACKAGES:
        return module_key
    if "." in module_key:
        pkg_part, sub_part = module_key.split(".", 1)
        if pkg_part in PRO_SUBPACKAGES and _SAFE_PRO_SUBMOD_RE.match(sub_part):
            return module_key
        return None
    if stub_file and _SAFE_PRO_SUBMOD_RE.match(module_key):
        from pathlib import Path

        parent_name = Path(stub_file).resolve().parent.name
        if parent_name in PRO_SUBPACKAGES:
            return parent_name if module_key == parent_name else f"{parent_name}.{module_key}"
    return None


def _is_missing_pro_package_error(exc: ModuleNotFoundError, module_key: str) -> bool:
    """Return True if `exc` simply means `whole_body_compute_pro` is not installed (vs a broken 3rd-party dep)."""
    missing_name = getattr(exc, "name", None)
    top_sub = module_key.split(".", 1)[0]
    return missing_name in (
        None,
        PRO_NAMESPACE,
        f"{PRO_NAMESPACE}.{top_sub}",
        f"{PRO_NAMESPACE}.{module_key}",
    )


def _import_pro_backend_module(module_key: str) -> ModuleType | None:
    """Import `whole_body_compute_pro.<module_key>` via pinned entry points or direct namespace."""
    import importlib.metadata

    _ensure_pro_install_paths()
    cached = _LOADED_PRO_MODULES.get(module_key)
    if cached is not None and getattr(cached, "__name__", "") in sys.modules:
        return cached

    expected_target = f"{PRO_NAMESPACE}.{module_key}"
    for attempt in range(2):
        # 1. Primary path: PEP 621 / importlib.metadata entry points (pinned to whole-body-compute-pro)
        try:
            eps = importlib.metadata.entry_points(group=PRO_ENTRY_POINT_GROUP)
            for ep in eps:
                if ep.name != module_key:
                    continue
                ep_val = str(ep.value).split(":", 1)[0].strip()
                if ep_val != expected_target:
                    continue
                ep_dist = getattr(ep, "dist", None)
                if ep_dist is not None and _normalize_dist_name(getattr(ep_dist, "name", "")) != PRO_PACKAGE_NAME:
                    continue
                loaded = ep.load()
                if isinstance(loaded, ModuleType):
                    _LOADED_PRO_MODULES[module_key] = loaded
                    return loaded
        except ModuleNotFoundError as exc:
            if not _is_missing_pro_package_error(exc, module_key):
                raise
        except (OSError, ValueError, AttributeError):
            pass

        # 2. Secondary path: direct namespace import (`whole_body_compute_pro.<module_key>`)
        try:
            loaded = importlib.import_module(expected_target)
            _LOADED_PRO_MODULES[module_key] = loaded
            return loaded
        except ModuleNotFoundError as exc:
            if not _is_missing_pro_package_error(exc, module_key):
                raise
            if attempt == 0:
                importlib.invalidate_caches()
                continue
        except (OSError, ValueError, RuntimeError):
            break

    return None


def load_pro_module(
    module_key: str,
    license_path: Path | None = None,
    stub_file: str | None = None,
) -> ModuleType | None:
    """
    Dynamically resolve and return the proprietary Pro module for `module_key`
    ONLY if:
      1. Active `LicenseManager` tier is `pro`, `team`, or `enterprise`, AND
      2. `whole-body-compute-pro` is installed (discovered via entry points or namespace).
    Returns `None` when unlicensed or when the Pro wheel is not installed.
    """
    target_key = _resolve_pro_module_target(module_key, stub_file=stub_file)
    if target_key is None:
        return None
    if not is_pro_license_active(license_path=license_path, stub_file=stub_file):
        return None
    return _import_pro_backend_module(target_key)


def load_pro_features_module(
    license_path: Path | None = None,
) -> ModuleType | None:
    """Resolve the Features attribution module from source or the licensed Pro wheel.

    Tries `whole_body_compute.features` first so maintainer checkouts and test
    monkeypatches work unchanged; in open-core installs it loads
    `whole_body_compute_pro.features` only when an active Pro+ license is present.
    """
    try:
        return importlib.import_module("whole_body_compute.features")
    except ModuleNotFoundError:
        pass
    if not is_pro_license_active(license_path=license_path):
        return None
    _ensure_pro_install_paths()
    try:
        return importlib.import_module(f"{PRO_NAMESPACE}.features")
    except (ModuleNotFoundError, ImportError, OSError, ValueError, RuntimeError):
        return None


def verify_pro_wheel_archive(wheel_path: Path) -> dict[str, Any]:
    """Audit a `whole-body-compute-pro` `.whl` archive (lazy forward to `onboarding.pro_wheel`)."""
    from whole_body_compute.onboarding.pro_wheel import (
        verify_pro_wheel_archive as _impl,
    )

    return _impl(wheel_path)


def _verify_and_extract_wheel_purelib(wheel_path: Path, target_dir: Path) -> None:
    """Validate PEP 427 RECORD digests and extract a pure-Python Pro wheel."""
    from whole_body_compute.onboarding.pro_wheel import (
        _verify_and_extract_wheel_purelib as _impl,
    )

    return _impl(wheel_path, target_dir)


def install_pro_wheel(
    wheel_path: Path | str,
    python_executable: str | None = None,
    target_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Audit and install a `whole-body-compute-pro` `.whl` archive into the active environment."""
    from whole_body_compute.onboarding.pro_wheel import install_pro_wheel as _impl

    return _impl(wheel_path=wheel_path, python_executable=python_executable, target_dir=target_dir)


def _extract_wheel_filename_from_headers(headers: Any, default_version: str) -> str:
    """Resolve a sanitized PEP 427 wheel filename from HTTP response headers."""
    from whole_body_compute.onboarding.pro_wheel import (
        _extract_wheel_filename_from_headers as _impl,
    )

    return _impl(headers, default_version)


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
    from whole_body_compute.onboarding.pro_wheel import (
        download_and_install_pro_wheel as _impl,
    )

    return _impl(
        polar_key=polar_key,
        wheel_url=wheel_url,
        version=version,
        activation_id=activation_id,
        python_executable=python_executable,
        target_dir=target_dir,
        timeout=timeout,
    )
