"""
Local `claude -p` Subprocess Route Adapter for `body proxy` (`127.0.0.1:9381`).

Executes Anthropic `/v1/messages` payloads (both `stream: false` JSON and
`stream: true` SSE) locally through the authenticated `claude` CLI while:
- Stripping `ANTHROPIC_BASE_URL`, `ANTHROPIC_PROXIES`, `WBC_PROXY_*`, and loopback
  proxy env vars so `claude -p` can NEVER recursively call `127.0.0.1:9381`
- Enforcing strict loopback peer IP + zero non-loopback `X-Forwarded-For` /
  `CF-Connecting-IP` / `True-Client-IP` origin checks (`403` otherwise)
- Piping transcripts via `stdin` (never `argv`, avoiding OS `ARG_MAX` & `ps` leaks)
- Deduplicating incremental `stream_event` text deltas vs. final `assistant`/`result`
  NDJSON summaries and reporting token usage for `proxy_finops_ledger`
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import ipaddress
import json
import os
import re
import secrets
import stat
import time
import uuid
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from whole_body_compute.core.env import (
    wbc_bool_env,
    wbc_data_dir,
    wbc_path_env,
    wbc_str_env,
)
from whole_body_compute.proxy.pricing import (
    CLAUDE_CLI_MODEL_SLUGS,
    is_claude_cli_model_slug,
    is_local_model_slug,
)
from whole_body_compute.redaction import redact_secrets

MAX_ARGV_SYSTEM_BYTES = 16_384
_SAFE_ANTHROPIC_MODEL_RE = re.compile(r"^claude-[a-z0-9.\-]{1,64}$", re.IGNORECASE)
_CLAUDE_CLI_SHORT_ALIASES = frozenset({"sonnet", "opus", "haiku", "fable"})
_UNCONDITIONAL_STRIP_ENV_LOWER = frozenset(
    {
        "anthropic_base_url",
        "anthropic_proxies",
        "anthropic_api_url",
        "claudecode",
        "claude_code_sse_port",
    }
)
_PROXY_URL_ENV_LOWER = frozenset(
    {
        "http_proxy",
        "https_proxy",
        "all_proxy",
    }
)
_DUMMY_API_KEYS_LOWER = frozenset(
    {
        "dummy",
        "local",
        "none",
        "null",
        "test",
        "placeholder",
        "claude-cli",
        "claude_cli",
        "claude-code",
        "claude_code",
        "wbc-local",
    }
)
_FORWARDED_IP_HEADERS = (
    "x-forwarded-for",
    "cf-connecting-ip",
    "true-client-ip",
    "x-real-ip",
)


class ClaudeCLIError(RuntimeError):
    """Raised when `claude -p` fails before a streaming response has committed."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 502,
        error_type: str = "api_error",
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_type = error_type

    def to_anthropic_error(self) -> dict[str, Any]:
        return build_anthropic_error_envelope(self.error_type, self.message)


class ClaudeCLIRecursionError(ClaudeCLIError):
    """Raised when recursion markers indicate `claude -p` looped back into proxy."""

    def __init__(
        self, message: str = "Recursive claude-cli subprocess invocation blocked."
    ) -> None:
        super().__init__(message, status_code=403, error_type="permission_error")


def build_anthropic_error_envelope(error_type: str, message: str) -> dict[str, Any]:
    """Construct a standard Anthropic `/v1/messages` JSON error payload."""
    clean_msg = redact_secrets(str(message or "Claude CLI execution failed")).strip()
    if len(clean_msg) > 600:
        clean_msg = clean_msg[:597] + "..."
    return {
        "type": "error",
        "error": {
            "type": error_type,
            "message": clean_msg,
        },
    }


def is_loopback_ip(raw_ip: str) -> bool:
    """Return True strictly for IPv4/IPv6 loopback (`127.0.0.0/8`, `::1`)."""
    candidate = (raw_ip or "").strip()
    if not candidate:
        return False
    if candidate.startswith("[") and "]" in candidate:
        candidate = candidate[1 : candidate.index("]")]
    if "%" in candidate:
        candidate = candidate.split("%", 1)[0]
    try:
        addr = ipaddress.ip_address(candidate)
    except ValueError:
        return False
    if addr.is_loopback:
        return True
    mapped = getattr(addr, "ipv4_mapped", None)
    return bool(mapped is not None and mapped.is_loopback)


def _extract_rfc7239_for_tokens(forwarded_val: str) -> list[str]:
    tokens: list[str] = []
    for match in re.finditer(
        r"for\s*=\s*(\"[^\"]+\"|[^;,\s]+)", forwarded_val, flags=re.IGNORECASE
    ):
        raw = match.group(1).strip().strip('"')
        if raw.startswith("[") and "]" in raw:
            raw = raw[1 : raw.index("]")]
        elif raw.count(":") == 1 and "." in raw:
            raw = raw.rsplit(":", 1)[0]
        tokens.append(raw)
    return tokens


def verify_claude_cli_request_safety(
    *,
    remote: str | None,
    headers: Mapping[str, str],
    peername: Any = None,
) -> tuple[bool, str]:
    """
    Verify that a `claude-cli` request originates strictly from local loopback with
    zero external proxy forwarding headers and zero subprocess recursion markers.
    """
    norm_headers = {str(k).lower(): str(v).strip() for k, v in headers.items()}

    subproc_hdr = norm_headers.get("x-wbc-subprocess", "").lower()
    if subproc_hdr in ("1", "true", "yes"):
        return (
            False,
            "Recursive subprocess request rejected (x-wbc-subprocess header present).",
        )

    peer_ip: str | None = None
    if (
        isinstance(peername, tuple)
        and len(peername) >= 1
        and isinstance(peername[0], str)
    ):
        peer_ip = peername[0]
        if not is_loopback_ip(peer_ip):
            return (
                False,
                f"claude-cli route is restricted to loopback peers (got {peer_ip}).",
            )

    remote_ip = (remote or "").strip()
    if remote_ip:
        if not is_loopback_ip(remote_ip):
            return (
                False,
                f"claude-cli route is restricted to loopback peers (got {remote_ip}).",
            )
    elif peer_ip is None:
        return False, "claude-cli route requires a verified loopback peer address."

    for hdr_name in _FORWARDED_IP_HEADERS:
        raw_val = norm_headers.get(hdr_name, "")
        if not raw_val:
            continue
        hops = [part.strip() for part in raw_val.split(",") if part.strip()]
        if not hops or not all(is_loopback_ip(hop) for hop in hops):
            return (
                False,
                f"claude-cli route forbids non-loopback forwarded origin ({hdr_name}).",
            )

    fwd_rfc = norm_headers.get("forwarded", "")
    if fwd_rfc:
        for_ips = _extract_rfc7239_for_tokens(fwd_rfc)
        if not for_ips or not all(is_loopback_ip(ip) for ip in for_ips):
            return (
                False,
                "claude-cli route forbids non-loopback Forwarded header origin.",
            )

    return True, "ok"


def _read_trusted_token_file(target: Path) -> str | None:
    """Read `target` only if it is a regular, non-symlink file owned by the current UID."""
    try:
        st = os.lstat(target)
    except FileNotFoundError:
        return None
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid():
        raise PermissionError(f"Refusing untrusted claude-cli token path: {target}")
    raw = target.read_text(encoding="utf-8").strip()
    if raw:
        with contextlib.suppress(OSError):
            os.chmod(target, 0o600)
        return raw
    return None


def get_or_create_claude_cli_proxy_token(token_path: Path | None = None) -> str:
    """Return `WBC_CLAUDE_CLI_TOKEN` or a persistent `0600` hex token at `claude_cli_proxy.token`."""
    env_tok = os.environ.get("WBC_CLAUDE_CLI_TOKEN", "").strip()
    if env_tok:
        return env_tok

    target = token_path or wbc_path_env("WBC_CLAUDE_CLI_TOKEN_PATH") or (wbc_data_dir() / "claude_cli_proxy.token")
    parent = target.parent
    parent.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(parent, 0o700)

    existing = _read_trusted_token_file(target)
    if existing:
        return existing

    token = secrets.token_hex(32)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(target), flags, 0o600)
    except FileExistsError:
        existing = _read_trusted_token_file(target)
        if existing:
            return existing
        tmp_path = target.with_name(f".{target.name}.tmp.{os.getpid()}.{secrets.token_hex(4)}")
        fd = os.open(str(tmp_path), flags, 0o600)
        try:
            with contextlib.suppress(OSError):
                os.fchmod(fd, 0o600)
            os.write(fd, (token + "\n").encode("utf-8"))
        finally:
            os.close(fd)
        os.replace(tmp_path, target)
        with contextlib.suppress(OSError):
            os.chmod(target, 0o600)
        return token

    try:
        with contextlib.suppress(OSError):
            os.fchmod(fd, 0o600)
        os.write(fd, (token + "\n").encode("utf-8"))
    finally:
        os.close(fd)
    with contextlib.suppress(OSError):
        os.chmod(target, 0o600)
    return token


def verify_claude_cli_token_auth(
    headers: Mapping[str, str],
    *,
    expected_token: str | None = None,
    require_token: bool | None = None,
) -> tuple[bool, str]:
    """Enforce opt-in local `0600` bearer/`X-WBC-Claude-Token` auth on the `:9381` `claude-cli` route."""
    if require_token is not None:
        enforced = require_token
    elif "WBC_CLAUDE_CLI_REQUIRE_TOKEN" in os.environ:
        enforced = wbc_bool_env("WBC_CLAUDE_CLI_REQUIRE_TOKEN")
    else:
        enforced = bool(wbc_str_env("WBC_CLAUDE_CLI_TOKEN"))

    if not enforced:
        return True, "ok"

    tok = (expected_token or get_or_create_claude_cli_proxy_token()).strip()
    norm_headers = {str(k).lower(): str(v).strip() for k, v in headers.items()}
    candidate = norm_headers.get("x-wbc-claude-token", "")
    if not candidate:
        candidate = norm_headers.get("x-api-key", "")
    if not candidate:
        auth_val = norm_headers.get("authorization", "")
        if auth_val.lower().startswith("bearer "):
            candidate = auth_val[7:].strip()

    if not candidate or not tok or not hmac.compare_digest(candidate, tok):
        return (
            False,
            "Unauthorized: valid local 0600 X-WBC-Claude-Token required for claude-cli route.",
        )
    return True, "ok"


def _points_to_local_proxy(url_val: str, proxy_port: int = 9381) -> bool:
    low = (url_val or "").strip().lower()
    if not low:
        return False
    loopback_markers = (
        "127.0.0.1",
        "localhost",
        "[::1]",
        "::1",
        "0.0.0.0",
        f":{int(proxy_port)}",
    )
    return any(marker in low for marker in loopback_markers)


def build_sanitized_claude_env(
    base_env: Mapping[str, str] | None = None,
    *,
    proxy_port: int = 9381,
) -> dict[str, str]:
    """
    Construct a child process environment for `claude -p` that strips
    `ANTHROPIC_BASE_URL`, `ANTHROPIC_PROXIES`, `ANTHROPIC_API_KEY` (unless
    `WBC_CLAUDE_CLI_KEEP_API_KEY=1` is set with a non-dummy key), `WBC_PROXY_*`,
    and loopback HTTP(S) proxy variables so `claude -p` NEVER loops back into
    `body proxy` or silently bills per-token Console API credits.
    """
    src = os.environ if base_env is None else base_env
    keep_api_key = False
    for k, v in src.items():
        up_k = k.upper()
        if up_k == "WBC_CLAUDE_CLI_SUBPROCESS" and str(v).strip() == "1":
            raise ClaudeCLIRecursionError(
                "Refusing to spawn `claude -p` inside an active "
                "WBC_CLAUDE_CLI_SUBPROCESS=1 environment."
            )
        if up_k == "WBC_CLAUDE_CLI_KEEP_API_KEY" and str(v or "").strip() == "1":
            keep_api_key = True

    sanitized: dict[str, str] = {}
    for key, val in src.items():
        low_key = key.lower()
        if low_key in _UNCONDITIONAL_STRIP_ENV_LOWER:
            continue
        if low_key == "wbc_claude_cli_keep_api_key":
            continue
        if low_key.startswith("wbc_proxy_"):
            continue
        if low_key in _PROXY_URL_ENV_LOWER and _points_to_local_proxy(
            val, proxy_port=proxy_port
        ):
            continue
        if low_key == "anthropic_api_key":
            trimmed = str(val or "").strip().lower()
            is_dummy = (
                not trimmed
                or trimmed in _DUMMY_API_KEYS_LOWER
                or trimmed.startswith(("wbc-", "sk-wbc-", "sk-local-", "dummy-"))
            )
            if not keep_api_key or is_dummy:
                continue
        sanitized[key] = str(val)

    sanitized["WBC_CLAUDE_CLI_SUBPROCESS"] = "1"
    return sanitized


sanitize_claude_cli_env = build_sanitized_claude_env


def extract_system_prompt(body: Mapping[str, Any]) -> str:
    """Flatten Anthropic `system` (string or content block list) into clean text."""
    system = body.get("system")
    if isinstance(system, str):
        return system.strip()
    if isinstance(system, list):
        parts: list[str] = []
        for blk in system:
            if isinstance(blk, str) and blk.strip():
                parts.append(blk.strip())
            elif isinstance(blk, dict):
                btype = str(blk.get("type") or "text").lower()
                if btype in ("thinking", "redacted_thinking"):
                    continue
                txt = blk.get("text")
                if isinstance(txt, str) and txt.strip():
                    parts.append(txt.strip())
        return "\n\n".join(parts)
    return ""


def _flatten_content_blocks(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content or "")

    chunks: list[str] = []
    for blk in content:
        if isinstance(blk, str):
            if blk:
                chunks.append(blk)
            continue
        if not isinstance(blk, dict):
            continue
        btype = str(blk.get("type") or "text").lower()
        if btype in ("thinking", "redacted_thinking"):
            continue
        if btype == "text":
            txt = blk.get("text")
            if isinstance(txt, str) and txt:
                chunks.append(txt)
        elif btype == "document":
            title = str(blk.get("title") or "document")
            src = blk.get("source")
            if isinstance(src, dict) and isinstance(src.get("data"), str):
                stype = str(src.get("type") or "").lower()
                if stype in ("text", "content", "plain_text") or str(
                    src.get("media_type") or ""
                ).startswith("text/"):
                    chunks.append(
                        f'<document title="{title}">\n{src["data"]}\n</document>'
                    )
                else:
                    chunks.append(f"[Attached document: {title}]")
            elif isinstance(blk.get("text"), str):
                chunks.append(f'<document title="{title}">\n{blk["text"]}\n</document>')
        elif btype == "tool_use":
            name = str(blk.get("name") or "tool")
            tid = str(blk.get("id") or "")
            inp = json.dumps(blk.get("input") or {}, ensure_ascii=False)
            chunks.append(f'<tool_use id="{tid}" name="{name}">\n{inp}\n</tool_use>')
        elif btype == "tool_result":
            tid = str(blk.get("tool_use_id") or "")
            inner = _flatten_content_blocks(blk.get("content"))
            chunks.append(f'<tool_result tool_use_id="{tid}">\n{inner}\n</tool_result>')
        elif isinstance(blk.get("text"), str) and blk.get("text"):
            chunks.append(str(blk["text"]))
    return "\n\n".join(chunks)


def flatten_messages_to_stdin(
    body: Mapping[str, Any],
    *,
    inline_system: str = "",
) -> str:
    """
    Flatten Anthropic `messages` (and oversized `inline_system` when >16KB) into
    a structured prompt string suitable for piping to `claude -p` via `stdin`.
    """
    raw_messages = body.get("messages")
    turns: list[tuple[str, str]] = []
    if isinstance(raw_messages, list):
        for msg in raw_messages:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role") or "user").strip().lower() or "user"
            text = _flatten_content_blocks(msg.get("content")).strip()
            if text:
                turns.append((role, text))

    sections: list[str] = []
    if inline_system.strip():
        sections.append(
            f"<system_instructions>\n{inline_system.strip()}\n</system_instructions>"
        )

    if not turns:
        sections.append("")
        return "\n\n".join(s for s in sections if s)

    if len(turns) == 1 and turns[0][0] == "user" and not sections:
        return turns[0][1]

    if len(turns) == 1 and turns[0][0] == "user":
        sections.append(turns[0][1])
        return "\n\n".join(sections)

    history_turns = turns[:-1]
    last_role, last_text = turns[-1]
    if history_turns:
        hist_lines = ["<conversation_history>"]
        for r_name, r_text in history_turns:
            hist_lines.append(f'<turn role="{r_name}">\n{r_text}\n</turn>')
        hist_lines.append("</conversation_history>")
        sections.append("\n".join(hist_lines))

    if last_role == "user":
        sections.append(last_text)
    else:
        sections.append(f'<turn role="{last_role}">\n{last_text}\n</turn>')

    return "\n\n".join(sections)


def resolve_forwardable_claude_model(model: str) -> str | None:
    """
    Return a safe `--model` value when `model` is a real Anthropic Claude model slug,
    or `None` when `model` is synthetic (`claude-cli` / `claude-code`) or non-Claude.
    """
    cleaned = (model or "").strip()
    if not cleaned:
        return None
    low = cleaned.lower()
    for prefix in ("claude-cli/", "claude_cli/", "claude-code/", "claude_code/"):
        if low.startswith(prefix):
            cleaned = cleaned[len(prefix) :].strip()
            low = cleaned.lower()
            break
    if (
        low in CLAUDE_CLI_MODEL_SLUGS
        or is_claude_cli_model_slug(low)
        or is_local_model_slug(low)
    ):
        return None
    if low in _CLAUDE_CLI_SHORT_ALIASES:
        return low
    if _SAFE_ANTHROPIC_MODEL_RE.match(cleaned):
        return cleaned
    return None


def prepare_claude_cli_invocation(
    body: Mapping[str, Any],
    *,
    claude_bin: str = "claude",
    stream: bool = False,
    max_argv_system_bytes: int = MAX_ARGV_SYSTEM_BYTES,
    disable_builtin_tools: bool = True,
    no_session_persistence: bool = True,
) -> tuple[list[str], bytes, str]:
    """
    Build `(argv, stdin_bytes, system_prompt_text)` for `create_subprocess_exec`.
    User transcripts are NEVER placed in `argv`; oversized system prompts (>16KB) are
    inlined into `stdin` so OS `ARG_MAX` limits can never be exceeded.
    """
    argv: list[str] = [claude_bin, "-p"]
    if stream:
        argv.extend(
            [
                "--output-format",
                "stream-json",
                "--verbose",
                "--include-partial-messages",
            ]
        )
    else:
        argv.extend(["--output-format", "json"])

    if no_session_persistence:
        argv.append("--no-session-persistence")
    if disable_builtin_tools:
        argv.extend(["--tools", ""])

    fwd_model = resolve_forwardable_claude_model(str(body.get("model") or ""))
    if fwd_model:
        argv.extend(["--model", fwd_model])

    system_text = extract_system_prompt(body)
    inline_system = ""
    if system_text:
        if len(system_text.encode()) <= max_argv_system_bytes:
            argv.extend(["--system-prompt", system_text])
        else:
            inline_system = system_text

    stdin_prompt = flatten_messages_to_stdin(body, inline_system=inline_system)
    return argv, stdin_prompt.encode(), system_text


def _estimate_tokens_from_text(text: str) -> int:
    encoded = (text or "").encode()
    if not encoded:
        return 0
    return max(1, len(encoded) // 4)


def _extract_usage_tuple(obj: Mapping[str, Any]) -> tuple[int, int, int, int]:
    """Extract `(uncached_in, cache_write, cache_read, output)` from CLI JSON."""
    usage = obj.get("usage")
    if isinstance(usage, dict):
        u_in = int(usage.get("input_tokens") or 0)
        cw = int(usage.get("cache_creation_input_tokens") or 0)
        cr = int(usage.get("cache_read_input_tokens") or 0)
        out = int(usage.get("output_tokens") or 0)
        if u_in or cw or cr or out:
            return u_in, cw, cr, out

    model_usage = obj.get("modelUsage")
    if isinstance(model_usage, dict):
        u_in = cw = cr = out = 0
        for m_stats in model_usage.values():
            if not isinstance(m_stats, dict):
                continue
            u_in += int(m_stats.get("inputTokens") or m_stats.get("input_tokens") or 0)
            cw += int(
                m_stats.get("cacheCreationInputTokens")
                or m_stats.get("cache_creation_input_tokens")
                or 0
            )
            cr += int(
                m_stats.get("cacheReadInputTokens")
                or m_stats.get("cache_read_input_tokens")
                or 0
            )
            out += int(m_stats.get("outputTokens") or m_stats.get("output_tokens") or 0)
        if u_in or cw or cr or out:
            return u_in, cw, cr, out

    return 0, 0, 0, 0


def _extract_subscription_equiv_usd(obj: Mapping[str, Any]) -> float:
    """
    Extract `claude` CLI's reported USD equivalent (`total_cost_usd` if `> 0`, else
    sum of `costUSD` inside `modelUsage`), returning `0.0` on errors or absence.
    """
    if obj.get("is_error") is True:
        return 0.0

    raw_total = obj.get("total_cost_usd")
    if isinstance(raw_total, (int, float)) and not isinstance(raw_total, bool):
        if float(raw_total) > 0.0:
            return round(float(raw_total), 6)
    elif isinstance(raw_total, str):
        with contextlib.suppress(ValueError):
            val = float(raw_total.strip())
            if val > 0.0:
                return round(val, 6)

    model_usage = obj.get("modelUsage")
    if isinstance(model_usage, Mapping):
        summed = 0.0
        for m_stats in model_usage.values():
            if not isinstance(m_stats, Mapping):
                continue
            raw_c = m_stats.get("costUSD")
            if raw_c is None:
                raw_c = m_stats.get("cost_usd")
            if isinstance(raw_c, (int, float)) and not isinstance(raw_c, bool):
                if float(raw_c) > 0.0:
                    summed += float(raw_c)
            elif isinstance(raw_c, str):
                with contextlib.suppress(ValueError):
                    val = float(raw_c.strip())
                    if val > 0.0:
                        summed += val
        if summed > 0.0:
            return round(summed, 6)
    return 0.0


def _extract_assistant_text_from_message(msg: Mapping[str, Any]) -> str:
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            str(blk.get("text") or "")
            for blk in content
            if isinstance(blk, dict) and blk.get("type") == "text" and blk.get("text")
        ]
        return "".join(parts)
    return ""


def _parse_cli_json_stdout(raw_stdout: str) -> dict[str, Any] | None:
    text = (raw_stdout or "").strip()
    if not text:
        return None
    with contextlib.suppress(json.JSONDecodeError, TypeError, ValueError):
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
        if isinstance(parsed, list):
            for item in reversed(parsed):
                if isinstance(item, dict) and item.get("type") == "result":
                    return item
            for item in reversed(parsed):
                if isinstance(item, dict):
                    return item

    for line in reversed(text.splitlines()):
        ln = line.strip()
        if not ln.startswith("{"):
            continue
        with contextlib.suppress(json.JSONDecodeError, TypeError, ValueError):
            obj = json.loads(ln)
            if isinstance(obj, dict):
                return obj
    return None


def _format_sse_frame(event: str, payload: dict[str, Any]) -> bytes:
    return (
        f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode()
    )


async def _kill_and_reap(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    with contextlib.suppress(ProcessLookupError, OSError):
        proc.kill()
    with contextlib.suppress(OSError, RuntimeError):
        await proc.wait()


async def _feed_stdin(stdin: asyncio.StreamWriter | None, data: bytes) -> None:
    if stdin is None:
        return
    try:
        if data:
            stdin.write(data)
            await stdin.drain()
    except (BrokenPipeError, ConnectionResetError, OSError):
        pass
    finally:
        with contextlib.suppress(OSError, RuntimeError):
            stdin.close()
            if hasattr(stdin, "wait_closed"):
                await stdin.wait_closed()


async def _drain_stderr(
    stderr: asyncio.StreamReader | None, max_bytes: int = 32_768
) -> str:
    if stderr is None:
        return ""
    chunks: list[bytes] = []
    total = 0
    with contextlib.suppress(OSError, RuntimeError):
        while True:
            chunk = await stderr.read(4096)
            if not chunk:
                break
            if total < max_bytes:
                keep = chunk[: max_bytes - total]
                chunks.append(keep)
                total += len(keep)
    return b"".join(chunks).decode("utf-8", errors="replace")


@dataclass
class ClaudeCLIResult:
    """Completed non-streaming `claude -p` execution result."""

    response: dict[str, Any]
    status_code: int
    routed_model: str
    uncached_input_tokens: int = 0
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0
    output_tokens: int = 0
    subscription_equiv_usd: float = 0.0


@dataclass
class ClaudeCLIStreamState:
    """Mutable telemetry accumulator populated during `stream_messages_sse`."""

    routed_model: str = "claude-cli"
    uncached_input_tokens: int = 0
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0
    output_tokens: int = 0
    subscription_equiv_usd: float = 0.0
    status_code: int = 200


class ClaudeCLIRunner:
    """
    Bounded-concurrency async adapter that executes Anthropic `/v1/messages`
    requests via `claude -p` with anti-fork-bomb environment isolation.
    """

    def __init__(
        self,
        *,
        claude_bin: str = "claude",
        max_concurrent: int = 2,
        max_concurrency: int | None = None,
        timeout_s: float = 180.0,
        proxy_port: int = 9381,
        max_argv_system_bytes: int = MAX_ARGV_SYSTEM_BYTES,
        disable_builtin_tools: bool = True,
        no_session_persistence: bool = True,
    ) -> None:
        eff_conc = max_concurrency if max_concurrency is not None else max_concurrent
        self.claude_bin = claude_bin or "claude"
        self.max_concurrent = max(1, int(eff_conc or 2))
        self.max_concurrency = self.max_concurrent
        self.timeout_s = max(1.0, float(timeout_s or 180.0))
        self.proxy_port = int(proxy_port or 9381)
        self.max_argv_system_bytes = max(
            256, int(max_argv_system_bytes or MAX_ARGV_SYSTEM_BYTES)
        )
        self.disable_builtin_tools = bool(disable_builtin_tools)
        self.no_session_persistence = bool(no_session_persistence)
        self._semaphore = asyncio.Semaphore(self.max_concurrent)

    def _response_model_label(
        self, requested_model: str, cli_model: str | None = None
    ) -> str:
        if cli_model and str(cli_model).strip():
            return str(cli_model).strip()
        req = (requested_model or "").strip()
        return req if req else "claude-cli"

    async def run_messages(
        self,
        body: Mapping[str, Any],
        *,
        base_env: Mapping[str, str] | None = None,
    ) -> ClaudeCLIResult:
        """Execute a non-streaming (`stream: false`) `/v1/messages` request."""
        requested_model = str(body.get("model") or "").strip()
        try:
            child_env = build_sanitized_claude_env(base_env, proxy_port=self.proxy_port)
        except ClaudeCLIRecursionError as exc:
            return ClaudeCLIResult(
                response=exc.to_anthropic_error(),
                status_code=exc.status_code,
                routed_model="claude-cli",
            )

        argv, stdin_bytes, system_text = prepare_claude_cli_invocation(
            body,
            claude_bin=self.claude_bin,
            stream=False,
            max_argv_system_bytes=self.max_argv_system_bytes,
            disable_builtin_tools=self.disable_builtin_tools,
            no_session_persistence=self.no_session_persistence,
        )

        async with self._semaphore:
            try:
                proc = await asyncio.create_subprocess_exec(
                    *argv,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    env=child_env,
                    limit=8 * 1024 * 1024,
                )
            except FileNotFoundError:
                err = build_anthropic_error_envelope(
                    "api_error",
                    f"Claude CLI binary '{self.claude_bin}' not found on PATH.",
                )
                return ClaudeCLIResult(
                    response=err, status_code=503, routed_model="claude-cli"
                )
            except OSError as exc:
                err = build_anthropic_error_envelope(
                    "api_error", f"Failed to start Claude CLI: {exc}"
                )
                return ClaudeCLIResult(
                    response=err, status_code=502, routed_model="claude-cli"
                )

            try:
                stdout_b, stderr_b = await asyncio.wait_for(
                    proc.communicate(stdin_bytes),
                    timeout=self.timeout_s,
                )
            except TimeoutError:
                await _kill_and_reap(proc)
                err = build_anthropic_error_envelope(
                    "timeout_error",
                    f"Claude CLI timed out after {self.timeout_s:.1f}s.",
                )
                return ClaudeCLIResult(
                    response=err, status_code=504, routed_model="claude-cli"
                )
            except asyncio.CancelledError:
                await _kill_and_reap(proc)
                raise
            except OSError as exc:
                await _kill_and_reap(proc)
                err = build_anthropic_error_envelope(
                    "api_error", f"Claude CLI failed: {exc}"
                )
                return ClaudeCLIResult(
                    response=err, status_code=502, routed_model="claude-cli"
                )

        stdout_text = (stdout_b or b"").decode("utf-8", errors="replace")
        stderr_text = (stderr_b or b"").decode("utf-8", errors="replace")
        parsed = _parse_cli_json_stdout(stdout_text)

        if proc.returncode != 0 or (
            isinstance(parsed, dict) and parsed.get("is_error") is True
        ):
            err_detail = ""
            if isinstance(parsed, dict):
                if isinstance(parsed.get("result"), str) and parsed["result"].strip():
                    err_detail = parsed["result"].strip()
                elif isinstance(parsed.get("error"), dict):
                    err_detail = str(parsed["error"].get("message") or "")
            if not err_detail:
                err_detail = (
                    stderr_text.strip()
                    or stdout_text.strip()
                    or f"exit code {proc.returncode}"
                )
            err = build_anthropic_error_envelope(
                "api_error", f"claude -p error: {err_detail}"
            )
            return ClaudeCLIResult(
                response=err, status_code=502, routed_model="claude-cli"
            )

        result_text = ""
        cli_model: str | None = None
        stop_reason = "end_turn"
        u_in = cw_tok = cr_tok = out_tok = 0
        sub_equiv_usd = 0.0

        if isinstance(parsed, dict):
            u_in, cw_tok, cr_tok, out_tok = _extract_usage_tuple(parsed)
            sub_equiv_usd = _extract_subscription_equiv_usd(parsed)
            if isinstance(parsed.get("model"), str):
                cli_model = parsed["model"]
            elif isinstance(parsed.get("modelUsage"), dict) and parsed["modelUsage"]:
                cli_model = str(next(iter(parsed["modelUsage"].keys())))

            if isinstance(parsed.get("stop_reason"), str) and parsed["stop_reason"]:
                stop_reason = parsed["stop_reason"]

            if isinstance(parsed.get("result"), str):
                result_text = parsed["result"]
            elif isinstance(parsed.get("content"), list):
                result_text = _extract_assistant_text_from_message(parsed)
            elif isinstance(parsed.get("message"), dict):
                msg_obj = parsed["message"]
                result_text = _extract_assistant_text_from_message(msg_obj)
                if not cli_model and isinstance(msg_obj.get("model"), str):
                    cli_model = msg_obj["model"]
                if not (u_in or cw_tok or cr_tok or out_tok):
                    u_in, cw_tok, cr_tok, out_tok = _extract_usage_tuple(msg_obj)
        else:
            result_text = stdout_text.strip()

        if (u_in + cw_tok + cr_tok) == 0:
            prompt_combined = (
                f"{system_text}\n{stdin_bytes.decode('utf-8', errors='replace')}"
                if system_text
                else stdin_bytes.decode("utf-8", errors="replace")
            )
            u_in = max(1, _estimate_tokens_from_text(prompt_combined))
        if out_tok == 0 and result_text:
            out_tok = max(1, _estimate_tokens_from_text(result_text))

        resp_model = self._response_model_label(requested_model, cli_model)
        anth_message: dict[str, Any] = {
            "id": f"msg_wbc_cli_{uuid.uuid4().hex[:16]}",
            "type": "message",
            "role": "assistant",
            "model": resp_model,
            "content": [{"type": "text", "text": result_text}],
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {
                "input_tokens": u_in,
                "cache_creation_input_tokens": cw_tok,
                "cache_read_input_tokens": cr_tok,
                "output_tokens": out_tok,
            },
        }
        return ClaudeCLIResult(
            response=anth_message,
            status_code=200,
            routed_model="claude-cli",
            uncached_input_tokens=u_in,
            cache_write_tokens=cw_tok,
            cache_read_tokens=cr_tok,
            output_tokens=out_tok,
            subscription_equiv_usd=sub_equiv_usd,
        )

    async def stream_messages_sse(
        self,
        body: Mapping[str, Any],
        *,
        state: ClaudeCLIStreamState | None = None,
        base_env: Mapping[str, str] | None = None,
    ) -> AsyncIterator[bytes]:
        """
        Execute `claude -p --output-format stream-json --verbose` with partial
        messages and yield Anthropic SSE frames on-the-fly without duplicating text.
        Raises `ClaudeCLIError` if startup fails before any SSE frame is emitted.
        """
        st = state if state is not None else ClaudeCLIStreamState()
        requested_model = str(body.get("model") or "").strip()
        try:
            child_env = build_sanitized_claude_env(base_env, proxy_port=self.proxy_port)
        except ClaudeCLIRecursionError as exc:
            st.status_code = exc.status_code
            raise

        argv, stdin_bytes, system_text = prepare_claude_cli_invocation(
            body,
            claude_bin=self.claude_bin,
            stream=True,
            max_argv_system_bytes=self.max_argv_system_bytes,
            disable_builtin_tools=self.disable_builtin_tools,
            no_session_persistence=self.no_session_persistence,
        )

        prompt_combined = (
            f"{system_text}\n{stdin_bytes.decode('utf-8', errors='replace')}"
            if system_text
            else stdin_bytes.decode("utf-8", errors="replace")
        )
        est_input_tok = max(1, _estimate_tokens_from_text(prompt_combined))

        async with self._semaphore:
            try:
                proc = await asyncio.create_subprocess_exec(
                    *argv,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    env=child_env,
                    limit=8 * 1024 * 1024,
                )
            except FileNotFoundError as exc:
                st.status_code = 503
                raise ClaudeCLIError(
                    f"Claude CLI binary '{self.claude_bin}' not found on PATH.",
                    status_code=503,
                ) from exc
            except OSError as exc:
                st.status_code = 502
                raise ClaudeCLIError(
                    f"Failed to start Claude CLI: {exc}", status_code=502
                ) from exc

            stdin_task = asyncio.create_task(_feed_stdin(proc.stdin, stdin_bytes))
            stderr_task = asyncio.create_task(_drain_stderr(proc.stderr))
            deadline = time.monotonic() + self.timeout_s

            msg_id = f"msg_wbc_cli_{uuid.uuid4().hex[:16]}"
            cli_model: str | None = None
            stop_reason = "end_turn"
            started_sse = False
            saw_incremental_deltas = False
            emitted_text = ""
            u_in = cw_tok = cr_tok = out_tok = 0
            sub_equiv_usd = 0.0
            cli_reported_error: str | None = None

            def _ensure_open_frames() -> list[bytes]:
                nonlocal started_sse
                if started_sse:
                    return []
                started_sse = True
                init_in = u_in if (u_in + cw_tok + cr_tok) > 0 else est_input_tok
                resp_model = self._response_model_label(requested_model, cli_model)
                return [
                    _format_sse_frame(
                        "message_start",
                        {
                            "type": "message_start",
                            "message": {
                                "id": msg_id,
                                "type": "message",
                                "role": "assistant",
                                "model": resp_model,
                                "content": [],
                                "stop_reason": None,
                                "stop_sequence": None,
                                "usage": {
                                    "input_tokens": init_in,
                                    "cache_creation_input_tokens": cw_tok,
                                    "cache_read_input_tokens": cr_tok,
                                    "output_tokens": 0,
                                },
                            },
                        },
                    ),
                    _format_sse_frame(
                        "content_block_start",
                        {
                            "type": "content_block_start",
                            "index": 0,
                            "content_block": {"type": "text", "text": ""},
                        },
                    ),
                ]

            def _emit_delta_text(text_piece: str) -> list[bytes]:
                nonlocal emitted_text
                if not text_piece:
                    return []
                frames = _ensure_open_frames()
                emitted_text += text_piece
                frames.append(
                    _format_sse_frame(
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": 0,
                            "delta": {"type": "text_delta", "text": text_piece},
                        },
                    )
                )
                return frames

            def _update_usage_from(obj: Mapping[str, Any]) -> None:
                nonlocal u_in, cw_tok, cr_tok, out_tok
                cand_in, cand_cw, cand_cr, cand_out = _extract_usage_tuple(obj)
                if cand_in:
                    u_in = cand_in
                if cand_cw:
                    cw_tok = cand_cw
                if cand_cr:
                    cr_tok = cand_cr
                if cand_out:
                    out_tok = cand_out

            def _handle_ndjson_line(raw_line: str) -> list[bytes]:
                nonlocal \
                    cli_model, \
                    stop_reason, \
                    saw_incremental_deltas, \
                    sub_equiv_usd, \
                    cli_reported_error
                ln = raw_line.strip()
                if not ln:
                    return []
                try:
                    obj = json.loads(ln)
                except (json.JSONDecodeError, TypeError, ValueError):
                    return []
                if not isinstance(obj, dict):
                    return []

                ev_type = str(obj.get("type") or "")
                _update_usage_from(obj)
                cand_cost = _extract_subscription_equiv_usd(obj)
                if cand_cost > 0.0:
                    sub_equiv_usd = cand_cost

                if ev_type == "system":
                    if isinstance(obj.get("model"), str) and obj["model"]:
                        cli_model = obj["model"]
                    return []

                inner = (
                    obj.get("event")
                    if ev_type == "stream_event" and isinstance(obj.get("event"), dict)
                    else obj
                )
                inner_type = str(inner.get("type") or "")

                if inner_type == "message_start":
                    msg_meta = inner.get("message")
                    if isinstance(msg_meta, dict):
                        if isinstance(msg_meta.get("model"), str) and msg_meta["model"]:
                            cli_model = msg_meta["model"]
                        _update_usage_from(msg_meta)
                    return _ensure_open_frames()

                if inner_type == "content_block_delta":
                    delta = inner.get("delta")
                    if isinstance(delta, dict) and delta.get("type") == "text_delta":
                        txt = str(delta.get("text") or "")
                        if txt:
                            saw_incremental_deltas = True
                            return _emit_delta_text(txt)
                    return []

                if inner_type == "message_delta":
                    _update_usage_from(inner)
                    delta = inner.get("delta")
                    if (
                        isinstance(delta, dict)
                        and isinstance(delta.get("stop_reason"), str)
                        and delta["stop_reason"]
                    ):
                        stop_reason = delta["stop_reason"]
                    return []

                if ev_type == "assistant":
                    msg_obj = (
                        obj.get("message")
                        if isinstance(obj.get("message"), dict)
                        else obj
                    )
                    if isinstance(msg_obj.get("model"), str) and msg_obj["model"]:
                        cli_model = msg_obj["model"]
                    _update_usage_from(msg_obj)
                    full_txt = _extract_assistant_text_from_message(msg_obj)
                    if full_txt:
                        if not emitted_text:
                            return _emit_delta_text(full_txt)
                        if full_txt.startswith(emitted_text) and len(full_txt) > len(
                            emitted_text
                        ):
                            return _emit_delta_text(full_txt[len(emitted_text) :])
                    return []

                if ev_type == "result":
                    if (
                        isinstance(obj.get("modelUsage"), dict)
                        and obj["modelUsage"]
                        and not cli_model
                    ):
                        cli_model = str(next(iter(obj["modelUsage"].keys())))
                    if obj.get("is_error") is True:
                        sub_equiv_usd = 0.0
                        cli_reported_error = str(
                            obj.get("result") or "Claude CLI stream error"
                        )
                        return []
                    res_txt = str(obj.get("result") or "")
                    if res_txt:
                        if not emitted_text:
                            return _emit_delta_text(res_txt)
                        if res_txt.startswith(emitted_text) and len(res_txt) > len(
                            emitted_text
                        ):
                            return _emit_delta_text(res_txt[len(emitted_text) :])
                    return []

                return []

            try:
                assert proc.stdout is not None
                buf = ""
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError()
                    chunk = await asyncio.wait_for(
                        proc.stdout.read(16_384), timeout=remaining
                    )
                    if not chunk:
                        break
                    buf += chunk.decode("utf-8", errors="replace")
                    while "\n" in buf:
                        line, buf = buf.split("\n", 1)
                        for frame in _handle_ndjson_line(line):
                            yield frame

                if buf.strip():
                    for frame in _handle_ndjson_line(buf):
                        yield frame

                remaining = max(0.5, deadline - time.monotonic())
                await asyncio.wait_for(proc.wait(), timeout=remaining)
                await asyncio.gather(stdin_task, stderr_task, return_exceptions=True)
                stderr_text = (
                    stderr_task.result()
                    if stderr_task.done() and not stderr_task.cancelled()
                    else ""
                )

                if proc.returncode != 0 or cli_reported_error:
                    detail = (
                        cli_reported_error
                        or stderr_text.strip()
                        or f"exit code {proc.returncode}"
                    )
                    st.status_code = 502
                    st.subscription_equiv_usd = 0.0
                    if not started_sse:
                        raise ClaudeCLIError(
                            f"claude -p error: {detail}", status_code=502
                        )
                    yield _format_sse_frame(
                        "error",
                        build_anthropic_error_envelope(
                            "api_error", f"claude -p error: {detail}"
                        ),
                    )
                    return

                for frame in _ensure_open_frames():
                    yield frame

                if (u_in + cw_tok + cr_tok) == 0:
                    u_in = est_input_tok
                if out_tok == 0 and emitted_text:
                    out_tok = max(1, _estimate_tokens_from_text(emitted_text))

                st.routed_model = "claude-cli"
                st.uncached_input_tokens = u_in
                st.cache_write_tokens = cw_tok
                st.cache_read_tokens = cr_tok
                st.output_tokens = out_tok
                st.subscription_equiv_usd = sub_equiv_usd
                st.status_code = 200

                yield _format_sse_frame(
                    "content_block_stop", {"type": "content_block_stop", "index": 0}
                )
                yield _format_sse_frame(
                    "message_delta",
                    {
                        "type": "message_delta",
                        "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                        "usage": {
                            "input_tokens": u_in,
                            "cache_creation_input_tokens": cw_tok,
                            "cache_read_input_tokens": cr_tok,
                            "output_tokens": out_tok,
                        },
                    },
                )
                yield _format_sse_frame("message_stop", {"type": "message_stop"})
            except TimeoutError as exc:
                await _kill_and_reap(proc)
                st.status_code = 504
                st.subscription_equiv_usd = 0.0
                if not started_sse:
                    raise ClaudeCLIError(
                        f"Claude CLI timed out after {self.timeout_s:.1f}s.",
                        status_code=504,
                        error_type="timeout_error",
                    ) from exc
                yield _format_sse_frame(
                    "error",
                    build_anthropic_error_envelope(
                        "timeout_error",
                        f"Claude CLI timed out after {self.timeout_s:.1f}s.",
                    ),
                )
            except OSError as exc:
                await _kill_and_reap(proc)
                st.status_code = 502
                st.subscription_equiv_usd = 0.0
                if not started_sse:
                    raise ClaudeCLIError(
                        f"Claude CLI failed: {exc}",
                        status_code=502,
                    ) from exc
                yield _format_sse_frame(
                    "error",
                    build_anthropic_error_envelope(
                        "api_error",
                        f"Claude CLI failed: {exc}",
                    ),
                )
            finally:
                if not stdin_task.done():
                    stdin_task.cancel()
                if not stderr_task.done():
                    stderr_task.cancel()
                await _kill_and_reap(proc)
                await asyncio.gather(stdin_task, stderr_task, return_exceptions=True)


__all__ = [
    "MAX_ARGV_SYSTEM_BYTES",
    "ClaudeCLIError",
    "ClaudeCLIRecursionError",
    "ClaudeCLIResult",
    "ClaudeCLIRunner",
    "ClaudeCLIStreamState",
    "build_anthropic_error_envelope",
    "build_sanitized_claude_env",
    "extract_system_prompt",
    "flatten_messages_to_stdin",
    "is_loopback_ip",
    "prepare_claude_cli_invocation",
    "resolve_forwardable_claude_model",
    "sanitize_claude_cli_env",
    "verify_claude_cli_request_safety",
]
