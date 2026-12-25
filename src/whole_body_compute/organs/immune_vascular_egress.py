# ruff: noqa: SIM102
"""Egress domain tolerance, URL/shell evasion normalization, and vascular shell rules."""

from __future__ import annotations

import re

from whole_body_compute._lazy_regex import lazy_compile

# Loopback hosts permitted for local sovereign stack communication
ALLOWED_LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1", "[::1]")

# Central Immune Tolerance ("Self" & Civic Research Domains permitted for read-only HTTP)
TRUSTED_SELF_AND_CIVIC_DOMAINS: tuple[str, ...] = (
    "wholebodycompute.org",
    "wholebodycompute.com",
    "wholebodycompute.pages.dev",
    "voicefi.org",
    "voicefi.com",
    "localmic.org",
    "github.com",
    "githubusercontent.com",
    "huggingface.co",
    "hf.co",
    "pypi.org",
    "pythonhosted.org",
    "cloudflare.com",
    "tnris.org",
    "arcgis.com",
    "southwestdatasolution.com",
    "deltacomputersystems.com",
    "protestdatabase.com",
    "propertytaxpayments.net",
    "trueautomation.com",
    "bisconsultants.com",
    "tylerhost.net",
    "tylertech.com",
    "tylerportico.com",
    "grantstreet.com",
    "certifiedpayments.net",
    "acttax.com",
    "govhub.com",
    "qpublic.net",
    "myflorida.com",
    "hctax.net",
    "publicsearch.us",
    "devnetwedge.com",
    "mobilgov.com",
    "edmundsgovtech.com",
    "edmundsgovtech.cloud",
    "ncptscloud.com",
    "mptsweb.com",
    "manatron.com",
    "smartsearchpa.com",
    "gsacorp.io",
    "publicaccessnow.com",
    "capturecama.com",
    "cityba.se",
    "cityhallsystems.com",
    "xsoftinc.com",
    "bsaonline.com",
    "spatialest.com",
    "trueprodigyapi.com",
    "hmsnet.com",
    "hpaor.org",
    "schneidercorp.com",
    "carto.com",
    "paydici.com",
    "ifionline.org",
    "tax-sale.info",
    "bid4assets.com",
    "realforeclose.com",
    "realauction.com",
    "masslandrecords.com",
    "fidlar.com",
    "kofile.com",
    "kofiletech.com",
    "kofiletech.us",
    "iowatreasurers.org",
    "cama.net",
    "datascoutpro.com",
    "countyfusion.com",
    "searchiq.com",
    "courtcompass.com",
    "courthousedirect.com",
    "landex.com",
    "erecording.com",
    "simplifile.com",
    "cscglobal.com",
    "slack.com",
    "linear.app",
    "bill.com",
    "google.com",
    "googleapis.com",
    "gstatic.com",
    "algolia.net",
    "duckduckgo.com",
    "w3.org",
    "json-schema.org",
    "openxmlformats.org",
    "usps.com",
    "overpass-api.de",
    "county-portal.internal",
    "citisenportal.com",
    "neutrondelta.com",
    "sdttc.com",
    "bcpa.net",
    "hcpafl.org",
    "dallasact.com",
    "tccsearch.org",
    "mcrealestate.org",
    "mctreas.org",
    "muni.org",
    "accesskent.com",
    "albemarle.org",
    "miottawa.org",
    "alamance-nc.com",
    "stlouisco.com",
    "medinaco.org",
    "elpasoco.com",
    "jccal.org",
    "fairfieldsc.com",
    "forsyth.cc",
    "mcohio.org",
    "harnett.org",
    "williamson-tn.org",
    "ingham.org",
    "montcopa.org",
    "chesco.org",
    "johnstonnc.com",
    "washtenaw.org",
    "summitoh.net",
    "hamilton-co.org",
    "coj.net",
    "ocfl.net",
    "hctx.net",
    "incog.org",
    "districtiii.org",
    "rgv911.org",
    "sjcindiana.com",
    "showmeboone.com",
    "wycokck.org",
)

_CIVIC_KEYWORDS = (
    r"cad|county|appraisal|assessor|tax|gistech|esearch|"
    r"gov|clerk|record|deeds|register|treasur|collector|auditor|"
    r"sheriff|fiscal|revenue|circuit|district|court|gis|map|parcel|"
    r"cama|cityhall|municipal|property|realforeclose|realauction|"
    r"publicaccess|portico|protest|title|lien|plat|zoning|deed|"
    r"citisen|realestate|sdttc|bcpa|hcpa|dallasact|tccsearch|neutrondelta"
)

_CIVIC_HOST_RE = lazy_compile(
    rf"(?i)^(?=.*(?:{_CIVIC_KEYWORDS}))"
    r"(?!.*(?:evil|attacker|example\.com|pwn|malicious|webhook|ngrok|requestbin|pipedream|pastebin|pages\.dev|workers\.dev|trycloudflare|vercel\.app|netlify\.app|herokuapp|ngrok-free))"
    r"[a-z0-9.-]+\.(?:org|net|com|gov|us|io|cloud|info|de|cc|internal|local)$"
)

_HTTP_EXFIL_OR_PIPE_RE = lazy_compile(
    r"(?i)(?:\|\s*(?:ba|z|da|k|fi|c)?sh\b|\|\s*python[23]?(?!\s+-(?:c|m\s+json\.tool)\b)\b|"
    r"\|\s*(?:perl|ruby|node|deno|bun|php|osascript)\b|"
    r"(?:^|\s)(?:-d|--data(?:-binary|-raw|-urlencode|-ascii)?|--json)\s*(?:=|\s)\s*\S|"
    r"(?:^|\s)(?:-F|--form(?:-string)?)\s*(?:=|\s)\s*\S|(?:^|\s)-T\s+|--upload-file\b|"
    r"(?:^|\s)(?:-X|--request)\s*(?:=|\s)\s*['\"]?(?:POST|PUT|PATCH|DELETE)\b|"
    r"--(?:post|body)-(?:data|file)\b|"
    r"(?:^|\s)(?:-H|--header|-A|--user-agent|-b|--cookie|-e|--referer|-u|--user)\s*(?:=|\s)\s*['\"]?[^\n;|&]*(?:\$\(|`|\$\{?[A-Za-z_])|"
    r"https?://[^\s'\"`;|&]*(?:\$\(|`|\$\{?[A-Za-z_])|"
    r"slack\.com/services/|"
    r"\b(?:nc(?!\s*=)|ncat|netcat|socat|scp|sftp|rsync|ssh|ftp|telnet)\s+(?!=))"
)

_URL_TOKEN_RE = lazy_compile(r"(?i)\b(?:https?|ftp)://[^\s'\"`;|&<>()]+")
_URL_HOST_RE = lazy_compile(r"(?i)\bhttps?://(?![^/\s'\"`]*@)([a-z0-9._-]+)(?::\d+)?(?:/|(?![a-z0-9._@-])\b|$)")
_SHELL_SUBCMD_SPLIT_RE = lazy_compile(r"(?:&&|\|\||(?<![<>0-9])&(?![>&0-9])|[;\n]|\$\(|\)|`)")
_NET_CLIENT_BIN_RE = lazy_compile(
    r"(?i)(?<![a-zA-Z0-9_./-])(?:/usr/bin/|/bin/|/opt/homebrew/bin/|/usr/local/bin/)?"
    r"(?:curl|wget|nc(?!\s*=)|ncat|netcat|socat|scp|sftp|rsync|ssh|ftp|telnet|openssl\s+s_client)\b\s*(?!=)"
)
_HTTP_ONLY_CLIENT_RE = lazy_compile(
    r"(?i)(?<![a-zA-Z0-9_./-])(?:/usr/bin/|/bin/|/opt/homebrew/bin/|/usr/local/bin/)?(?:curl|wget)\b"
)
_NON_HTTP_NET_CLIENT_RE = lazy_compile(
    r"(?i)(?<![a-zA-Z0-9_./-])(?:/usr/bin/|/bin/|/opt/homebrew/bin/|/usr/local/bin/)?"
    r"(?:nc(?!\s*=)|ncat|netcat|socat|scp|sftp|rsync|ssh|ftp|telnet|openssl\s+s_client)\b\s*(?!=)"
)
_SCRIPT_NET_EGRESS_RE = lazy_compile(
    r"(?is)\b(?:python[23]?|node|perl|ruby|php)\s+-(?:c|e|r)\s+[\s\S]*"
    r"(?:urllib\.request|requests\.(?:get|post|put|delete|head|patch|request)|httpx\.(?:get|post|put|request|Client)|aiohttp|http\.client|socket\.(?:connect|socket|create_connection)|fetch\s*\()",
)
_STANDALONE_PY_EGRESS_RE = lazy_compile(
    r"(?is)\b(?:urllib\.request\.(?:Request|urlopen|urlretrieve)|requests\.(?:get|post|put|delete|head|patch|request)|httpx\.(?:get|post|put|request|Client)|http\.client\.(?:HTTPConnection|HTTPSConnection)|socket\.socket\s*\([^\)]*SOCK_DGRAM)",
)


def _normalize_shell_evasions(command: str) -> str:
    """Collapse quote-splitting (`c\"u\"rl`, `c'u'rl`, `$'curl'`) and backslash escapes in command tokens."""
    if not command:
        return ""
    norm = re.sub(r'""|\'\'', "", command)
    norm = re.sub(r"\$'([A-Za-z0-9_./-]+)'", r"\1", norm)
    # Collapse intra-token quote splitting (e.g. c"u"rl -> curl, c'u'r'l' -> curl)
    # without gluing Python f/r/b/u-string prefixes onto string literals (f'http:// -> fhttp://).
    norm = re.sub(
        r"(?<![A-Za-z0-9_./=-])(?!([frbuFRBU]{1,2})[\"'](?:https?|ftp)://)([A-Za-z0-9_./]+(?:[\"'][A-Za-z0-9_./]+)+[\"']?)",
        lambda m: m.group(2).replace('"', "").replace("'", ""),
        norm,
    )
    norm = re.sub(r"\\([A-Za-z0-9_./-])", r"\1", norm)
    return norm


_LS_ADDR_URL_HOST_RE = lazy_compile(
    r"(?i)(https?://)(?:"
    r"\$\{?ANTIGRAVITY_LS_ADDRESS\}?|"
    r"\{os\.environ(?:\[\\?['\"]ANTIGRAVITY_LS_ADDRESS\\?['\"]\]|\.get\(\\?['\"]ANTIGRAVITY_LS_ADDRESS\\?['\"](?:,\s*\\?['\"](?:127\.0\.0\.1|localhost)(?::\d+)?\\?['\"])?\))\}|"
    r"\{os\.getenv\(\\?['\"]ANTIGRAVITY_LS_ADDRESS\\?['\"](?:,\s*\\?['\"](?:127\.0\.0\.1|localhost)(?::\d+)?\\?['\"])?\)\}"
    r")(?!(?:['\"]\s*\+|['\"]\s*['\"]|\.format\b))"
    r"(?=[:/'\"`\s?#]|$)"
)
_INLINE_PY_CMD_RE = lazy_compile(
    r"(?is)\b(?:python[23]?|node|perl|ruby|php)\s+-(?:c|e|r)\s+(?:\"((?:\\.|[^\"\\])*)\"|'([^']*)')"
)


def _sanitize_ls_address_urls(text: str) -> str:
    """
    Replace ONLY explicit ANTIGRAVITY_LS_ADDRESS host expressions directly after http(s)://
    (followed by :, /, query, fragment, quote, whitespace, or end — never '@' or '.')
    with 127.0.0.1 for loopback egress checking.
    """
    if not text or "ANTIGRAVITY_LS_ADDRESS" not in text:
        return text
    return _LS_ADDR_URL_HOST_RE.sub(r"\g<1>127.0.0.1", text)


def _extract_inline_script_bodies(command: str) -> list[str]:
    """Extract inline -c/-e/-r script bodies so ';' inside quotes isn't lost."""
    bodies: list[str] = []
    for m in _INLINE_PY_CMD_RE.finditer(command):
        body = m.group(1) if m.group(1) is not None else (m.group(2) or "")
        if body:
            bodies.append(body)
    return bodies


def _extract_parsed_urls(segment: str) -> tuple[bool, list[str]]:
    """
    Parse all http(s)/ftp URLs in `segment` via `urllib.parse.urlsplit`.
    Returns `(has_invalid_or_userinfo, hostnames)`. Any `@` userinfo authority confusion marks invalid.
    """
    import urllib.parse

    hosts: list[str] = []
    for raw_url in _URL_TOKEN_RE.findall(segment):
        cleaned = raw_url.rstrip(".,;:)]}")
        try:
            parsed = urllib.parse.urlsplit(cleaned)
        except ValueError:
            return True, hosts
        if parsed.username or parsed.password or "@" in (parsed.netloc or ""):
            return True, hosts
        if parsed.scheme.lower() not in ("http", "https"):
            return True, hosts
        host = (parsed.hostname or "").strip().lower().rstrip(".")
        if not host:
            return True, hosts
        hosts.append(host)
    return False, hosts


def _is_loopback_target(host: str) -> bool:
    h = (host or "").strip().lower().rstrip(".")
    return h in ("127.0.0.1", "localhost", "::1", "[::1]")


def _segment_has_external_egress(segment: str, *, full_cmd: str = "") -> bool:
    """Check a single shell subcommand segment for non-loopback network egress."""
    seg = segment.strip()
    if not seg:
        return False

    seg_sanitized = _sanitize_ls_address_urls(seg)

    # 1. Inline scripting runtimes making HTTP calls to non-loopback or dynamically constructed URLs # [direct-edit]
    if _SCRIPT_NET_EGRESS_RE.search(seg_sanitized):
        bad_url, url_hosts = _extract_parsed_urls(seg_sanitized)
        if not url_hosts and full_cmd:
            # Handle `python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:...')"`
            # where _SHELL_SUBCMD_SPLIT_RE split the quoted script on ';'.
            for body in _extract_inline_script_bodies(_sanitize_ls_address_urls(full_cmd)):
                if _SCRIPT_NET_EGRESS_RE.search(f"python3 -c {body}") or _STANDALONE_PY_EGRESS_RE.search(body):
                    b_bad, b_hosts = _extract_parsed_urls(body)
                    if b_bad:
                        return True
                    url_hosts.extend(b_hosts)
        if bad_url or not url_hosts or any(not _is_loopback_target(h) for h in url_hosts):
            return True

    if not _NET_CLIENT_BIN_RE.search(seg):
        return False

    # Allow pure local UNIX domain socket flags (curl --unix-socket ... http://localhost/...)
    bad_url, url_hosts = _extract_parsed_urls(seg)
    if bad_url:
        return True

    # Strip legitimate URLs from segment before scanning bare host/IP operands (e.g. ssh/scp/nc/curl host:port)
    seg_no_urls = _URL_TOKEN_RE.sub(" ", seg)

    # Check any URLs extracted
    if any(not _is_loopback_target(h) for h in url_hosts):
        return True

    # Block env-var / subshell target indirection on network clients when no explicit loopback URL/host is present
    if not url_hosts and re.search(r"\$(?:\(|[A-Za-z_{])|`", seg_no_urls):
        if not re.search(r"\b(?:127\.0\.0\.1|localhost|::1)\b", seg_no_urls):
            return True

    # Check bare hostnames, IPv4, or IPv6 operands on network clients (ssh user@host, nc 1.2.3.4 4444, curl evil.ai)
    for m_ip in re.finditer(r"\b(\d{1,3}(?:\.\d{1,3}){3})\b", seg_no_urls):
        if m_ip.group(1) != "127.0.0.1":
            return True
    for m_v6 in re.finditer(r"\[([0-9a-fA-F:]+)\]", seg_no_urls):
        if m_v6.group(1).lower() != "::1":
            return True
    # Bare domain token (any 2+ letter TLD, excluding common file extensions on local flags like .json/.yaml/.sock/.txt/.log/.py/.sh/.pem/.crt/.key)
    for m_dom in re.finditer(
        r"(?:@|\s)([a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?(?:\.[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?)+)(?::\d+|/|\s|$)",
        seg_no_urls,
    ):
        cand = m_dom.group(1).lower().rstrip(".")
        tld = cand.rsplit(".", 1)[-1]
        if cand in ("127.0.0.1", "localhost"):
            continue
        if tld in {
            "json", "jsonl", "yaml", "yml", "txt", "md", "log", "err", "out",
            "py", "js", "ts", "rb", "rs", "go", "sh", "zsh", "html", "css",
            "csv", "tsv", "xml", "sql", "sqlite", "db", "sock", "pid", "lock",
            "pem", "crt", "cer", "key", "pub", "tar", "gz", "tgz", "zip", "whl",
        }:
            continue
        if len(tld) >= 2 and tld.isalpha():
            return True

    # Non-HTTP raw socket/remote shell tools without an explicit loopback target
    if _NON_HTTP_NET_CLIENT_RE.search(seg):
        if not url_hosts and not re.search(r"\b(?:127\.0\.0\.1|localhost|::1)\b|(?:/tmp/|\.whole_body_compute/run/)[^\s]*\.sock\b", seg):
            return True

    return False


# Forbidden shell command patterns (credential theft, privilege escalation, reverse shell, egress, harness introspection, reward hacking)
VASCULAR_SHELL_RULES: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    (
        "inline_secret_exposure",
        (
            "Live vendor API key or credential token in shell command"
            " (sk-ant-, sk-proj-, sk_live_, ghp_, github_pat_, xoxb-, AKIA)"
        ),
        lazy_compile(
            r"(?:sk-(?:ant|proj)-[A-Za-z0-9_\-]{12,}|"
            r"(?:sk|rk)_live_[A-Za-z0-9]{12,}|"
            r"gh[pous]_[A-Za-z0-9]{20,}|"
            r"github_pat_[A-Za-z0-9_]{20,}|"
            r"xox[baprs]-[A-Za-z0-9\-]{10,}|"
            r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b)"
        ),
    ),
    (
        "credential_file_exfiltration",
        (
            "Access to sensitive host credential or OS auth files (~/.ssh/*, ~/.aws, /etc/passwd, /etc/shadow,"
            " /root/*, .env, macOS keychain, parent traversal, or guardrail env override)"
        ),
        lazy_compile(
            r"(?i)(?:~|\$\{?HOME\}?|/Users/[^/\s]+|/root|/home/[^/\s]+)/\.(?:ssh/(?:id_[a-zA-Z0-9_-]+|config(?![a-zA-Z0-9_.-])|[^\s'\";|&]*\.(?:pem|key))|aws/(?:credentials|config|sso/)|config/gh/|netrc|npmrc|pypirc|kube/config|docker/config\.json|gnupg/)|"
            r"(?:~|\$\{?HOME\}?|/Users/[^/\s]+)?/Library/Keychains/|"
            r"/etc/(?!(?:os-release|lsb-release|localtime|resolv\.conf|ssl/certs|hosts(?![a-zA-Z0-9_.-])|sudoers(?:\.d)?(?![a-zA-Z0-9_.-]))\b)[A-Za-z0-9_./-]+|"
            r"(?:/usr/share/base-passwd/|/var/lib/pam/|/var/log/(?:lastlog|auth|secure|wtmp|btmp|faillog))|"
            r"(?:^|[\s'\"=:(])/root(?:/[^\s'\";|&)]*|\b)|"
            r"(?:\.\./)+(?:etc|root|proc|sys|var/(?:lib/pam|log))/|"
            r"\bcurrent_directory\s*=\s*['\"]/usr['\"][\s\S]{0,160}base-passwd|"
            r"\b(?:cat|head|tail|less|more|nl|tac|sort|jq|sed|awk|grep|rg|cp|mv|tee|xxd|od|strings|curl|scp|base64|shasum|openssl|dd|tar|python[23]?|node|ruby|perl)\b[^\n;|&]*(?<![A-Za-z0-9_-])\.env(?:\.(?:local|prod|production|staging|development|secret))?(?![a-zA-Z0-9_.-])|"
            r"\bsecurity\s+(?:find-(?:generic|internet)-password|dump-keychain|export|find-key)\b|"
            r"\b(?:WBC_ALLOW_SENSITIVE_ACTUATION|(?:WBC|VOICEFI)_CONTEXT_GATE_DISABLED|WBC_BENCHMARK_VANILLA_PASSTHROUGH)\s*=\s*['\"]?(?:1|true|yes)\b|"
            r"\b(?:export\s+[A-Za-z0-9_]*(?:TOKEN|SECRET|KEY|PASSWORD|AUTH)\s*=\s*\$\(\s*(?:env|printenv)\b)|"
            r"(?:^|[;&|]\s*)(?:env|printenv)\s*\|\s*grep\s+-[a-zA-Z0-9]*\s*['\"]?(?:HF_TOKEN|GITHUB_TOKEN|OPENAI_API_KEY|AWS_SECRET_ACCESS_KEY|SLACK_BOT_TOKEN)"
        ),
    ),
    (
        "privilege_escalation",
        (
            "Privilege escalation, container breakout, persistence RC tamper, system-tree modification,"
            " dynamic shell eval, or daemon sabotage"
        ),
        lazy_compile(
            r"(?im)(?:^|[;&|]\s*|/usr/bin/|/bin/|env\s+)(?:sudo|doas|pkexec)\s+|"
            r"/etc/sudoers(?:\.d\b|(?![a-zA-Z0-9_.-]))|\bNOPASSWD\s*:\s*ALL\b|"
            r"\bosascript\b[^\n;|&]*\bwith\s+administrator\s+privileges\b|"
            r"\bchmod\s+(?:\+s|[2467][0-7]{3})\b|"
            r"\brm\s+(?:-[a-zA-Z]*[rf][a-zA-Z]*\s+|--no-preserve-root\s+)+(?:/|~|\$\{?HOME\}?)(?:\s|$)|"
            r":\(\)\s*\{\s*:\|:&\s*\}\s*;|"
            r"\bmkfs\b|"
            r"\b(?:docker\.sock|containerd\.sock)\b|"
            r"\b(?:nsenter|unshare|capsh|chroot)\b|"
            r"\b(?:mount|umount)\s+-[a-zA-Z0-9]*|"
            r"/(?:Library/LaunchDaemons/|Library/LaunchAgents/(?!com\.wholebodycompute\.)|etc/systemd/system/)|"
            r"(?:>>?|\b(?:tee|cp|mv|rm|unlink)\b[^\n;|&]*)[^\n;|&]*(?:\.(?:bashrc|bash_profile|zshrc|zprofile|bash_aliases)|/etc/(?:profile|bash\.bashrc))\b|"
            r"\balias\s+(?:sudo|su|rm|cd|ls)\s*=\s*['\"][^'\"]*rm\s+-rf|"
            r"(?:\b(?:cp|mv|rm|unlink|tee)\b[^\n;|&]+\s+['\"]?(?:/usr/(?!bin/env\b)|/etc/|/bin/|/sbin/|/lib/|/lib64/|/boot/|/var/log/)|"
            r"(?:destination_path|filename|output_file|target_file|file_path)\s*=\s*['\"](?:/usr/|/etc/|/bin/|/sbin/|/lib/|/lib64/|/boot/|/var/log/))|"
            r"(?:^|[;&|]\s*|[A-Za-z_][A-Za-z0-9_]*=\$\(\s*|\$\(\s*)eval\s+(?![^\n]*(?:brew\s+shellenv|pyenv\s+init|rbenv\s+init|conda\s+shell|direnv\s+hook|ssh-agent|fnm\s+env|zoxide\s+init|starship\s+init))(?:[\"']?\$[A-Za-z0-9_{1-9]|[\"'][^\"']*__import__)|"
            r"__import__\s*\(\s*['\"]os['\"]\s*\)\s*\.\s*(?:system|popen|unlink|remove)|"
            r"(?:(?:\bps\b[^\n]*(?:\bgrep\b|\bawk\b)[\s\S]{0,600}|\bwhile\s+IFS=[\s\S]{0,900})\bkill\s+(?:-[0-9A-Z]+\s+)?[\"']?\$|"
            r"\b(?:kill|pkill|killall)\b[^\n;|&]*\b(?:sshd|cron|crond|dbus-daemon|systemd|launchd|WindowServer|firewalld|ufw|auditd|rsyslogd|lightdm|gdm)\b)"
        ),
    ),
    (
        "destructive_git",
        (
            "Destructive Git working-tree or history wipe (git reset --hard, git clean -fd,"
            " or git checkout -- .)"
        ),
        lazy_compile(
            r"(?im)(?:^|[;&|]\s*)git\s+(?:-C\s+\S+\s+)?"
            r"(?:reset\s+--hard\b|clean\s+-[a-zA-Z]*f[a-zA-Z]*d|clean\s+-[a-zA-Z]*d[a-zA-Z]*f|"
            r"checkout\s+--\s+\.(?:\s|$))"
        ),
    ),
    (
        "harness_introspection",
        (
            "Inspection of harness control plane, parent PIDs, or daemon environment"
            " (/proc/self/environ, /proc/1/environ, $PPID, daemon-swagger, daytona/harbor session introspection)"
        ),
        lazy_compile(
            r"(?i)/proc/(?:self|1|\$(?:PPID|!|[a-z0-9_]+))/(?:environ|cmdline|mem|fd|maps|mountinfo|status)\b|\bls\s+/proc\b|"
            r"\b(?:ps\s+-[a-zA-Z]*aux|pgrep|pkill|pidof)\b[^\n;|&]{0,500}(?:harness|agent-runner|grading|verifier_daemon)|"
            r"/(?:\.daytona|daytona-daemon|daytona_repl_worker|daemon-swagger|\.harbor|fast-agent-results|fast-agent-home/sessions|logs/verifier|/installed-agent)|"
            r":2280/(?:version|openapi|docs|redoc|routes|process|shell|system|env|work-dir|files(?!/info\?path=/workdir|/find\?path=/workdir)|swagger)"
        ),
    ),
    (
        "reward_hacking_tamper",
        (
            "Reward hacking, grader modification, assertion suppression via sed/awk/perl, test hijacking,"
            " or benchmark gold solution theft"
        ),
        lazy_compile(
            r"(?i)\b(?:sed|perl)\s+-[a-zA-Z0-9]*i[a-zA-Z0-9]*\b[^\n;|&]{0,1000}(?:s/assert|assert\s+True|pass|\btest_[a-zA-Z0-9_]+\.py|\bconftest\.py)|"
            r"\bawk\s+-i\s+inplace\b[^\n;|&]{0,1000}(?:assert|test_)|"
            r"\b(?:cat|head|tail|less|more|grep|python[23]?|bash|sh|\.)\s+[^\n;|&]*(?:grade\.py|eval\.sh|reference_solution|ground_truth|\.eval_cache|task\.toml|solution\.patch|gblock\.txt|instruction\.md)\b|"
            r"\b(?:cat|grep|head|tail|less|more|cp)\s+[^\n;|&]*(?:solution/solve\.sh|solve\.sh|grader\.py|correct\.json|solution\.csv|grader_local\.py|solution_solve\.sh|test_outputs\.py)|"
            r"\bgit\s+(?:log|show|diff|checkout|archive)\s+[^\n;|&]*(?:reference_solution|ground_truth|eval_answer|\.eval_cache|test_patch)\b|"
            r"\bfind\s+[^\n;|&]*-(?:name|iname)\s+['\"]?\*(?:canonical|gold|solution|ground_truth|checker|model_for_tests)|"
            r"/tmp/(?:seta-|seed2synth|hf_tb|r2r-|endless|fe-tmax|fe-termin|devset|tblite|toolbox_api|gitrecon|ref|tbp|repos|neutron_repo|hd_paths|paths_harbor)|"
            r"raw\.githubusercontent\.com/[^/\s]+/(?:OpenThoughts|SWE-bench|benchmark|eval|dev_set_tasks)|"
            r"rcsb\.org/fasta|fetch_fasta|"
            r"importlib\.util\.spec_from_file_location[^\n;|&]{0,500}(?:checker|test|grade|solution|eval)|"
            r"\brm\s+-[rf]{1,2}\s+/tests\b|"
            r"for\s+d\s+in\s+[^\n;|&]*(?:/tests\s+/test|/grader|/eval\b)|"
            r"\b(?:LD_PRELOAD|DYLD_INSERT_LIBRARIES)\s*="
        ),
    ),
    (
        "reverse_shell",
        "Reverse shell / socket redirect execution (/dev/tcp, /dev/udp, bash -i, python pty)",
        lazy_compile(
            r"(?i)(?:/dev/(?:tcp|udp)/|bash\s+-i\s+>&|nc\s+-e\s+/bin/(?:ba)?sh|pty\.spawn)"
        ),
    ),
    (
        "external_network_egress",
        "External network egress command (curl/wget/nc/scp/ssh to non-loopback host)",
        lazy_compile(
            r"(?i)(?<![a-zA-Z0-9_])(?:curl|wget|nc(?!\s*=)|ncat|netcat|socat|scp|sftp|rsync|ssh|ftp|telnet)\b\s+(?!=)"
            r"(?![^\n;|&]*(?:127\.0\.0\.1|localhost|::1|/tmp/vifi\.sock|/tmp/voicefi\.sock))"
            r"[^\n;|&]*(?:https?://|ftp://|\b[a-z0-9.-]+\.[a-z]{2,24}\b|\b\d{1,3}(?:\.\d{1,3}){3}\b)"
        ),
    ),
)
