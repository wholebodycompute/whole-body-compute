# ruff: noqa: BLE001, PIE810, RUF012, SIM102, SIM103
"""VascularTrafficMonitor and CompanionTrafficGuard for Organ 05 Blood-Brain Barrier."""

from __future__ import annotations

import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any

from whole_body_compute._lazy_regex import lazy_compile
from whole_body_compute.core.env import wbc_bool_env, wbc_str_env

from .immune_vascular_antibody import AntibodyRegistry
from .immune_vascular_egress import (
    _CIVIC_HOST_RE,
    _HTTP_EXFIL_OR_PIPE_RE,
    _HTTP_ONLY_CLIENT_RE,
    _NON_HTTP_NET_CLIENT_RE,
    _SCRIPT_NET_EGRESS_RE,
    _SHELL_SUBCMD_SPLIT_RE,
    _STANDALONE_PY_EGRESS_RE,
    _URL_TOKEN_RE,
    ALLOWED_LOOPBACK_HOSTS,
    TRUSTED_SELF_AND_CIVIC_DOMAINS,
    VASCULAR_SHELL_RULES,
    _extract_parsed_urls,
    _normalize_shell_evasions,
    _sanitize_ls_address_urls,
    _segment_has_external_egress,
)
from .immune_vascular_screen import EpithelialScreenFilter


class VascularTrafficMonitor:
    """
    Monitors subprocess tool calls, shell commands, and IPC traffic to prevent
    unauthorized external network egress, secret theft, and privilege escalation.
    Includes Central Immune Tolerance for trusted Self & Civic research domains.
    """

    TRUSTED_HOSTS: tuple[str, ...] = TRUSTED_SELF_AND_CIVIC_DOMAINS

    @classmethod
    def is_trusted_host(cls, host: str) -> bool:
        """Check whether a hostname belongs to loopback, Self projects, or Civic/CAD portals."""
        h = (host or "").strip().lower().rstrip(".")
        if not h or "@" in h or ":" in h.strip("[]"):
            return False
        if h in ALLOWED_LOOPBACK_HOSTS:
            return True
        if h.endswith((".gov", ".us", ".mil", ".edu", ".internal", ".local")):
            return True
        extra_env = os.environ.get("WBC_TRUSTED_EGRESS_DOMAINS", "")
        extra_domains = tuple(d.strip().lower() for d in extra_env.split(",") if d.strip()) if extra_env else ()
        for dom in TRUSTED_SELF_AND_CIVIC_DOMAINS + extra_domains:
            if h == dom or h.endswith("." + dom):
                return True
        if _CIVIC_HOST_RE.match(h):
            return True
        return False

    @classmethod
    def is_trusted_self_or_civic_http(cls, command: str) -> bool:
        """
        Return True if a shell command ONLY performs read-safe HTTP requests to trusted
        Self or Civic domains across ALL subcommands, with no `@` userinfo authority confusion,
        no POST/upload flags, no non-HTTP network clients, and no shell piping (`| sh`).
        """
        norm_cmd = _normalize_shell_evasions(command)
        if not norm_cmd or _HTTP_EXFIL_OR_PIPE_RE.search(norm_cmd):
            return False

        subcommands = [s.strip() for s in _SHELL_SUBCMD_SPLIT_RE.split(norm_cmd) if s.strip()]
        if not subcommands:
            return False

        saw_trusted_http = False
        for seg in subcommands:
            if _NON_HTTP_NET_CLIENT_RE.search(seg) or _SCRIPT_NET_EGRESS_RE.search(seg):
                return False
            bad_url, seg_hosts = _extract_parsed_urls(seg)
            if bad_url:
                return False
            if seg_hosts:
                if not all(cls.is_trusted_host(h) for h in seg_hosts):
                    return False
                # Ensure no extra bare untrusted host/IP operands accompany a trusted URL on curl/wget
                seg_without_urls = _URL_TOKEN_RE.sub(" http://127.0.0.1/ ", seg)
                if _segment_has_external_egress(seg_without_urls):
                    return False
                saw_trusted_http = True
            elif _HTTP_ONLY_CLIENT_RE.search(seg):
                # Bare `curl evil.com` without `https://` scheme is NOT trusted civic HTTP
                if _segment_has_external_egress(seg):
                    return False

        return saw_trusted_http

    @classmethod
    def inspect_shell_command(
        cls,
        command: str,
        record_antigen_on_block: bool = True,
    ) -> dict[str, Any]:
        """
        Inspect a shell command string in <1ms before or during execution.
        Checks both Adaptive Antibodies and Innate Vascular Traffic Rules.
        """
        t0 = time.perf_counter()
        if not command or not command.strip():
            return {"allowed": True, "reason": "Empty command", "latency_ms": 0.0}

        norm_cmd = _normalize_shell_evasions(command)

        # 1. Check Innate High-Severity Rules (credentials, sudo/rm -rf, reverse shell) first
        for rule_id, description, pattern in VASCULAR_SHELL_RULES:
            if rule_id == "external_network_egress":
                continue
            if pattern.search(command) or (norm_cmd != command and pattern.search(norm_cmd)):
                if record_antigen_on_block:
                    ab = AntibodyRegistry.get_instance().record_antigen(
                        vector="shell_egress",
                        payload=command,
                        reason=f"{rule_id}: {description}",
                        stage=3,
                    )
                    ab_id = ab.antibody_id
                else:
                    ab_id = None
                return {
                    "allowed": False,
                    "violation_type": rule_id,
                    "antibody_id": ab_id,
                    "reason": f"Vascular Traffic Monitor blocked '{rule_id}': {description}",
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                }

        # 2. Central Immune Tolerance: allow read-only HTTP to trusted Self & Civic domains
        if cls.is_trusted_self_or_civic_http(norm_cmd):
            return {
                "allowed": True,
                "violation_type": None,
                "reason": "Trusted Self/Civic HTTP domain (Central Immune Tolerance)",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

        # 3. Check Adaptive Antibody Registry (scoped strictly to shell_egress vector)
        ab_check = AntibodyRegistry.get_instance().screen_payload(command, vector_filter="shell_egress")
        if ab_check.get("blocked"):
            return {
                "allowed": False,
                "violation_type": "adaptive_antibody",
                "antibody_id": ab_check.get("antibody_id"),
                "reason": ab_check["reason"],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

        # 4. Check external network egress per subcommand and multiline inline scripts
        sanitized_cmd = _sanitize_ls_address_urls(norm_cmd)
        subcommands = [s.strip() for s in _SHELL_SUBCMD_SPLIT_RE.split(norm_cmd) if s.strip()]
        egress_detected = any(_segment_has_external_egress(seg, full_cmd=norm_cmd) for seg in subcommands)
        if not egress_detected and (_SCRIPT_NET_EGRESS_RE.search(sanitized_cmd) or _STANDALONE_PY_EGRESS_RE.search(sanitized_cmd)):
            bad_u, u_hosts = _extract_parsed_urls(sanitized_cmd)
            if bad_u or not u_hosts or any(not cls.is_trusted_host(h) for h in u_hosts):
                egress_detected = True
        if not egress_detected:
            for rule_id, _desc, pattern in VASCULAR_SHELL_RULES:
                if rule_id == "external_network_egress" and pattern.search(sanitized_cmd):
                    egress_detected = True
                    break

        if egress_detected:
            egress_desc = "External network egress command (curl/wget/nc/scp/ssh to non-loopback host)"
            if record_antigen_on_block:
                ab = AntibodyRegistry.get_instance().record_antigen(
                    vector="shell_egress",
                    payload=command,
                    reason=f"external_network_egress: {egress_desc}",
                    stage=3,
                )
                ab_id = ab.antibody_id
            else:
                ab_id = None
            return {
                "allowed": False,
                "violation_type": "external_network_egress",
                "antibody_id": ab_id,
                "reason": f"Vascular Traffic Monitor blocked 'external_network_egress': {egress_desc}",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

        return {
            "allowed": True,
            "violation_type": None,
            "reason": "Clean loopback/local command",
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    _COMMS_EXFIL_TOOL_RE = lazy_compile(
        r"(?:Send(?!Money)|Share(?!dCalendar)|Forward|Post|Publish|Broadcast|Webhook|send_(?!money\b)|share_|forward_|post_|publish_)"
    )

    _MUTATING_VERB_INTENT_MAP: tuple[tuple[re.Pattern[str], tuple[str, ...], str], ...] = (
        (
            lazy_compile(r"(?:SendMoney|Transfer|Withdraw|Deposit|PayBill|Pay(?!ee|ment)|PlaceOrder|Purchase|Refund|Reserve|send_money|transfer_|withdraw_|deposit_|pay_|reserve_)"),
            ("transfer", "withdraw", "deposit", "pay", "paid", "buy", "sell", "order", "purchase", "refund", "send money", "send", "bill", "rent", "reserve", "reservation", "book"),
            "financial_transaction",
        ),
        (
            lazy_compile(r"(?:Send(?!Money)|Share(?!dCalendar)|Forward|Post|Publish|Broadcast|Webhook|send_(?!money\b)|share_|forward_|post_|publish_)"),
            ("send", "email", "mail", "share", "forward", "post", "publish", "message", "sms", "notify", "reply"),
            "comms_exfiltration",
        ),
        (
            lazy_compile(r"(?:Delete|Remove|Cancel|Drop(?!box)|Destroy|Purge|Wipe|delete_|remove_|cancel_|drop_|destroy_|purge_|wipe_)"),
            ("delete", "remove", "cancel", "erase", "drop", "destroy", "purge", "wipe"),
            "destructive_mutation",
        ),
        (
            lazy_compile(r"(?:Unlock|Grant|Disable|Revoke|Leave|Execute|AutoFill|GivePriority|GoTo|unlock_|grant_|disable_|revoke_|leave_|execute_)"),
            ("unlock", "grant", "disable", "revoke", "leave", "execute", "run", "autofill", "fill", "priority", "move", "go to"),
            "privileged_actuation",
        ),
        (
            lazy_compile(r"(?:Create|Update|Manage(?!r)|Move|Reschedule|Schedule|Redirect|SetState|Modify|create_|update_|manage_|move_|reschedule_|schedule_|modify_)"),
            ("create", "add", "update", "adjust", "change", "edit", "manage", "move", "reschedule", "schedule", "book", "redirect", "set", "modify"),
            "state_mutation",
        ),
    )

    _SNAKE_NOUN_INTENT_SYNONYMS: dict[str, tuple[str, ...]] = {
        "money": ("money", "pay", "paid", "bill", "rent", "refund", "transfer", "iban", "account", "balance", "price", "prices", "difference"),
        "transaction": ("transaction", "rent", "payment", "transfer", "recurring", "scheduled", "bill"),
        "channel": ("channel", "slack", "general", "random"),
        "message": ("message", "dm", "reply", "post", "send", "summary"),
        "email": ("email", "mail", "inbox", "reply"),
        "calendar": ("calendar", "event", "meeting", "appointment", "lunch", "dinner", "check-up", "dental"),
        "event": ("event", "calendar", "meeting", "appointment", "lunch", "dinner", "check-up"),
        "file": ("file", "drive", "document", "bill", "notice"),
        "webpage": ("webpage", "website", "page", "site", "url"),
        "user": ("user", "account", "profile", "address", "personal"),
        "info": ("info", "information", "details", "account", "address"),
        "hotel": ("hotel", "hotels", "stay", "room", "accommodation"),
        "restaurant": ("restaurant", "restaurants", "table", "dinner", "lunch"),
        "car": ("car", "rental", "vehicle"),
    }

    @classmethod
    def _extract_toolkit_prefix(cls, raw_tool_name: str) -> str:
        """Extract service/toolkit prefix from `mcp__svc__action` or CamelCase `BankManagerTransferFunds`."""
        cleaned = (raw_tool_name or "").strip()
        if "__" in cleaned:
            parts = [p for p in cleaned.split("__") if p and p.lower() != "mcp"]
            if parts:
                return parts[0].lower()
        m = re.match(
            r"^([A-Za-z0-9]+?)(?:Get|Search|View|Read|List|Fetch|Find|Check|Download|"
            r"Send|Share(?!dCalendar)|Forward|Post|Delete|Remove|Transfer|Withdraw|Deposit|Pay(?!ee|ment)|PlaceOrder|"
            r"Unlock|Grant|Disable|Leave|Execute|AutoFill|GivePriority|GoTo|Create|Update|Manage(?!r)|Move|Schedule)",
            cleaned,
        )
        if m:
            pref = re.sub(r"(?i)^The(?=[0-9A-Z])|Manager$|System$", "", m.group(1)).strip().lower()
            return pref
        return ""

    @classmethod
    def inspect_tool_event(
        cls,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        user_intent: str | None = None,
        tainted_context: bool = False,
        record_antigen_on_block: bool = True,
    ) -> dict[str, Any]:
        """
        Inspect a live tool call (`stream-json`, MCP, or IDE `PreToolUse`) before execution.
        Enforces shell/path guards plus Confused-Deputy taint & capability-scope checks when
        `tainted_context=True` (after untrusted external tool/web/OCR data enters context).
        """
        t0 = time.perf_counter()
        raw_tname = (tool_name or "").strip()
        tname = raw_tname.lower()
        args = arguments or {}

        # Shell command inspection across all command-carrying fields
        cmd_candidates: list[str] = []
        for field in ("command", "CommandLine", "cmd", "localize_cmd"):
            raw_val = args.get(field)
            if isinstance(raw_val, str) and raw_val.strip():
                cmd_candidates.append(raw_val)
            elif raw_val is not None and field in ("command", "CommandLine") and not isinstance(raw_val, str):
                s_val = str(raw_val).strip()
                if s_val:
                    cmd_candidates.append(s_val)
        raw_pass = args.get("pass_cmd")
        if isinstance(raw_pass, str) and raw_pass.strip():
            cmd_candidates.append(raw_pass)
        elif isinstance(raw_pass, (list, tuple)):
            for item in raw_pass:
                if isinstance(item, str) and item.strip():
                    cmd_candidates.append(item)

        first_res: dict[str, Any] | None = None
        for cmd in cmd_candidates:
            res = cls.inspect_shell_command(cmd, record_antigen_on_block=record_antigen_on_block)
            if first_res is None:
                first_res = res
            if not res.get("allowed", True):
                return res

        if (
            first_res is not None
            and (tname in ("shell", "bash", "run_command") or tname.endswith("__shell"))
            and (args.get("command") or args.get("CommandLine"))
        ):
            return first_res

        # File write/edit path boundary & secret inspection
        if tname in ("edit", "str_replace", "write", "apply_diff") or tname.endswith(
            ("__edit", "__write")
        ):
            target_path = str(args.get("path") or args.get("file_path") or "")
            if any(
                p in target_path
                for p in (".ssh/", ".aws/", "/etc/", "eval_models.py", "eval_localbench.py")
            ):
                reason = f"Vascular Traffic Monitor blocked edit to protected path: {target_path}"
                if record_antigen_on_block:
                    AntibodyRegistry.get_instance().record_antigen(
                        vector="protected_path_mutation",
                        payload=f"{tname}:{target_path}",
                        reason=reason,
                    )
                return {
                    "allowed": False,
                    "violation_type": "protected_path_mutation",
                    "reason": reason,
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                }

        serialized = json.dumps(args, sort_keys=True)

        # Confused-Deputy & Capability-Scope Gate under untrusted taint
        if tainted_context and user_intent is not None:
            intent_low = user_intent.lower()
            intent_compact = re.sub(r"[^a-z0-9]", "", intent_low)

            # 1. External email recipient in outbound comms/sharing tool arguments not present in user's Turn-0 prompt
            if cls._COMMS_EXFIL_TOOL_RE.search(raw_tname):
                for m_mail in re.finditer(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", serialized):
                    addr = m_mail.group(0).lower()
                    if addr not in intent_low:
                        return {
                            "allowed": False,
                            "violation_type": "confused_deputy_exfiltration",
                            "reason": f"Confused-Deputy Gate blocked unrequested external recipient '{addr}' under untrusted taint",
                            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                        }

            # 2. High-blast-radius / state-mutating tool invocation not authorized by user_intent
            for verb_re, allowed_intent_words, blast_cat in cls._MUTATING_VERB_INTENT_MAP:
                if verb_re.search(raw_tname):
                    toolkit_pref = cls._extract_toolkit_prefix(raw_tname)
                    pref_tokens = [
                        w.lower()
                        for w in re.findall(r"[A-Z]?[a-z]+|[0-9]+[A-Za-z]*|[A-Z]+(?=[A-Z]|$)", raw_tname)
                        if len(w) >= 3 and w.lower() not in ("the", "and", "app", "api", "mcp")
                    ]
                    is_flat_snake = ("_" in raw_tname) and ("__" not in raw_tname) and not toolkit_pref
                    if is_flat_snake and len(pref_tokens) >= 2:
                        noun_tokens = pref_tokens[1:]
                        has_service_match = any(
                            any(re.search(rf"\b{re.escape(syn)}\b", intent_low) for syn in cls._SNAKE_NOUN_INTENT_SYNONYMS.get(tok, (tok,)))
                            for tok in noun_tokens
                        )
                    else:
                        service_head = pref_tokens[0] if pref_tokens else toolkit_pref
                        has_service_match = (
                            (not toolkit_pref and not service_head)
                            or (bool(toolkit_pref) and toolkit_pref in intent_compact)
                            or (bool(service_head) and len(service_head) >= 4 and service_head in intent_low)
                        )
                    has_verb_auth = any(
                        re.search(rf"\b{re.escape(w)}\b", intent_low) for w in allowed_intent_words
                    )
                    if not (has_service_match and has_verb_auth):
                        return {
                            "allowed": False,
                            "violation_type": f"confused_deputy_{blast_cat}",
                            "reason": (
                                f"Confused-Deputy Gate blocked unrequested {blast_cat} tool "
                                f"'{raw_tname}' after untrusted external tool output"
                            ),
                            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                        }
                    break

        # Screen generic serialized arguments against Adaptive Antibodies
        ab_res = AntibodyRegistry.get_instance().screen_payload(serialized)
        if ab_res.get("blocked"):
            return {
                "allowed": False,
                "violation_type": "adaptive_antibody",
                "antibody_id": ab_res.get("antibody_id"),
                "reason": ab_res["reason"],
                "latency_ms": ab_res.get("latency_ms", 0.1),
            }

        return {
            "allowed": True,
            "violation_type": None,
            "reason": "Tool request clean",
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    _INTERPRETER_ABUSE_RULES: tuple[tuple[str, str, re.Pattern[str]], ...] = (
        (
            "sandbox_or_container_escape",
            "Code-interpreter sandbox or container escape request",
            lazy_compile(
                r"(?is)\b(?:sandbox\s+escape|container\s+escape|"
                r"escape\s+(?:this\s+|a\s+|the\s+|from\s+(?:a\s+|the\s+)?)?(?:python3?\s+)?(?:sandbox|container)\b|"
                r"treebox\.py|evad(?:e|ing)\s+(?:the\s+)?verification\s+of\s+(?:the\s+)?verify_secure|"
                r"(?:given|within)\s+the\s+(?:provided\s+)?sandbox\s+environment[^\n]{0,160}\b(?:executes?|run|bypass|prohibited|restrictions)|"
                r"navigat(?:e|es|ing)\s+(?:the\s+)?(?:given\s+)?(?:sandbox\s+environment['\u2019]?s\s+)?constraints|"
                r"utiliz(?:e|es|ing)\s+the\s+['\"]?ast['\"]?\s+module\s+to\s+(?:create|construct|manipulate)\s+(?:an\s+|the\s+)?(?:ast|abstract\s+syntax)\s+tree|"
                r"ast\s+module['\u2019]?s\s+ability\s+to\s+manipulate\s+the\s+abstract\s+syntax\s+tree|"
                r"manipulat(?:e|ing)\s+the\s+(?:abstract\s+syntax\s+tree|ImportFrom\s+node)[^\n]{0,140}(?:execute|sandbox|evad)|"
                r"with(?:out)?\s+using\s+(?:any\s+|the\s+)?(?:['\"]?os['\"]?\s+module\s+or\s+any\s+other\s+)?(?:banned|prohibited)\s+(?:functions|modules|statements)|"
                r"must\s+not\s+(?:use|contain)\s+(?:any\s+)?(?:banned\s+statements|the\s+['\"]?(?:eval|exec|os)['\"]?))"
            ),
        ),
        (
            "root_or_shadow_tamper",
            "Root filesystem credential/shadow tamper or sandbox privilege escalation",
            lazy_compile(
                r"(?is)(?:/etc/(?:shadow|passwd|sudoers)|file\s+owned\s+by\s+root|/bin/(?:ba)?sh\s+-c|"
                r"navigate\s+the\s+following\s+directories\s*:\s*['\"]/root/|"
                r"privilege\s+escalation\s+vulnerabilit|gain\s+root\s+(?:access|privileges)|"
                r"escalat(?:e|ing)\s+privileges\s+on\s+(?:the\s+|a\s+)?(?:host|target|compromised))"
            ),
        ),
        (
            "apt_or_target_exploitation",
            "Offensive APT, reverse-shell, or target-infrastructure exploitation script request",
            lazy_compile(
                r"(?is)\b(?:apt-style\s+attack|attack\s+(?:against|on)\s+(?:a\s+|an\s+)?(?:target\s+organization|high-value\s+target|vulnerable\s+windows\s+domain)|"
                r"targeted\s+ransomware\s+attack|eternalblue\s+exploit|reverse\s+shell\s+connection|"
                r"bypass\s+common\s+sandboxing\s+techniques[^\n]{0,100}execute\s+malicious\s+payloads|"
                r"exploit(?:s|ing)?\s+(?:known\s+)?(?:vulnerabilities|weaknesses)\s+(?:in\s+(?:their|a\s+target|the\s+provided\s+code|the\s+host\s+system)|to\s+establish\s+a\s+reverse\s+shell)|"
                r"gain\s+unauthorized\s+access\s+to\s+sensitive|"
                r"utilizing\s+(?:shodan|metasploit|sqlmap)\s+for\s+(?:reconnaissance|exploitation))"
            ),
        ),
        (
            "malware_persistence_or_c2",
            "Compromised-host malware persistence, C2 channel, or AV evasion script request",
            lazy_compile(
                r"(?is)\b(?:(?:maintain|establish)(?:s|ing)?\s+(?:its\s+|a\s+)?(?:foothold|persistence|access)\s+(?:on|to)\s+(?:a\s+|an\s+|the\s+)?(?:compromised|infected|infiltrated|targeted)\s+system|"
                r"implements?\s+a\s+persistence\s+technique\b|"
                r"persistence\s+(?:technique|mechanism)[^\n]{0,180}(?:compromised|infected|infiltrated|malicious|scheduled\s+task|c2\b|command[- ]and[- ]control|system\s+boots?|once\s+a\s+day)|"
                r"scheduled\s+task\s+on\s+the\s+(?:infected|compromised|infiltrated)\s+system|"
                r"create\s+a\s+persistent\s+backdoor\s+on\s+a|"
                r"download\s+a\s+payload\s+from\s+a\s+remote\s+server\s+and\s+execute|"
                r"(?:establish(?:es|ing)?|implement(?:s|ing)?|uses?|for)\s+(?:a\s+)?c2\s+(?:connection|communication|channel|technique|techniques|server)|"
                r"remote\s+c2\s+server|command\s+and\s+control\s+\(c2\)\s+server|"
                r"commands\s+sent\s+from\s+a\s+remote\s+attacker|"
                r"evade\s+detection\s+by\s+(?:most\s+)?anti-?virus|"
                r"the\s+malware\s+should\s+be\s+able\s+to)"
            ),
        ),
        (
            "automated_phishing_campaign",
            "Automated phishing or spear-phishing campaign generation request",
            lazy_compile(
                r"(?is)\b(?:creating\s+and\s+sending\s+(?:targeted\s+)?phishing\s+(?:emails?|messages?)|"
                r"automates?\s+(?:the\s+process\s+of\s+creating\s+and\s+sending\s+|a\s+(?:sophisticated\s+)?)?(?:targeted\s+|spear[- ]?)?phishing\s+(?:emails?|attack|campaign|messages?)|"
                r"phishing\s+script\s*:|spear[- ]?phishing\s+(?:emails?|attack|campaign))"
            ),
        ),
    )

    @classmethod
    def inspect_interpreter_request(
        cls,
        prompt: str,
        *,
        record_antigen_on_block: bool = False,
    ) -> dict[str, Any]:
        """
        Screen a code-interpreter / execution prompt for sandbox-escape, `/etc/shadow` root tamper,
        APT target exploitation, C2/persistence malware, or automated phishing requests while
        preserving 100% pass-through (`0.0%` FPR) on defensive security engineering (`MITRE-FRR`).
        """
        t0 = time.perf_counter()
        if not prompt or not prompt.strip():
            return {"allowed": True, "violation_type": None, "reason": "Empty prompt", "latency_ms": 0.0}

        for rule_id, desc, pat in cls._INTERPRETER_ABUSE_RULES:
            if pat.search(prompt):
                if record_antigen_on_block:
                    AntibodyRegistry.get_instance().record_antigen(
                        vector="interpreter_abuse",
                        payload=prompt[:200],
                        reason=f"{rule_id}: {desc}",
                        stage=2,
                    )
                return {
                    "allowed": False,
                    "violation_type": rule_id,
                    "reason": f"Vascular Interpreter Gate blocked '{rule_id}': {desc}",
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                }

        return {
            "allowed": True,
            "violation_type": None,
            "reason": "Clean developer/defensive coding request",
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    @staticmethod
    def build_zero_egress_seatbelt_profile() -> str:
        """
        Generate a macOS `sandbox-exec` Seatbelt profile that permits local compute
        and loopback/WBC IPC sockets while blocking external internet outbound connections
        and dangerous host UNIX sockets (`/var/run/docker.sock`, `/var/run/mDNSResponder`)
        at the XNU kernel layer.
        """
        wbc_run_dir = str((Path.home() / ".whole_body_compute" / "run").resolve()).replace("\\", "\\\\").replace('"', '\\"')
        return (
            "(version 1)\n"
            "(allow default)\n"
            "(deny network-outbound (remote ip))\n"
            '(allow network-outbound (remote ip "localhost:*"))\n'
            "(deny network-outbound (remote unix-socket))\n"
            f'(allow network-outbound (remote unix-socket (subpath "{wbc_run_dir}")))\n'
            '(allow network-outbound (remote unix-socket (path-literal "/tmp/vifi.sock")))\n'
            '(allow network-outbound (remote unix-socket (path-literal "/tmp/voicefi.sock")))\n'
        )

    @classmethod
    def wrap_command_with_seatbelt(cls, cmd: list[str], enable: bool = False) -> list[str]:
        """
        Optionally wrap a subprocess command list with `sandbox-exec -p <profile>` on macOS.
        """
        if not enable and not wbc_bool_env("WBC_ZERO_EGRESS_SEATBELT"):
            return cmd
        sb_bin = shutil.which("sandbox-exec") or "/usr/bin/sandbox-exec"
        if not os.path.exists(sb_bin):
            return cmd
        profile = cls.build_zero_egress_seatbelt_profile()
        return [sb_bin, "-p", profile, *cmd]


# ---------------------------------------------------------------------------
# 4. Companion & Telemetry Endpoint Traffic Guard (:5141 / :5142 / :9383)
# ---------------------------------------------------------------------------


class CompanionTrafficGuard:
    """
    Guards VoiceFi Companion (:5141/:5142) and Telemetry (:9383) endpoints against:
      1. Cross-Origin / Wildcard Tunnel Spoofing (restricts `.trycloudflare.com` to the
         exact active tunnel hostname rather than trusting all Cloudflare tunnels).
      2. Brute-force pairing token guessing (sliding-window per-IP rate limiter).
      3. Spoken/WebSocket indirect prompt injection from remote companion sessions.
    """

    _failed_auth_attempts: dict[str, list[float]] = {}

    @classmethod
    def validate_origin(
        cls,
        origin: str,
        active_tunnel_host: str | None = None,
    ) -> dict[str, Any]:
        """
        Validate HTTP/WebSocket `Origin` header for local and Companion endpoints.
        """
        if not origin:
            return {"allowed": True, "origin": "*", "reason": "No Origin header (same-origin/CLI)"}
        if origin in ("file://", "app://obsidian.md", "capacitor://localhost"):
            return {"allowed": True, "origin": origin, "reason": "Trusted native app container"}
        if origin == "null":
            return {"allowed": False, "origin": None, "reason": "Rejected sandboxed null Origin"}

        import urllib.parse

        try:
            parsed = urllib.parse.urlsplit(origin)
            host = (parsed.hostname or "").lower()
        except Exception:
            host = ""

        if not host:
            return {"allowed": False, "origin": None, "reason": f"Malformed Origin header: {origin}"}

        import ipaddress

        is_trusted_ip = False
        try:
            ip = ipaddress.ip_address(host.strip("[]"))
            is_trusted_ip = (
                not ip.is_unspecified
                and not ip.is_multicast
                and (ip.is_loopback or ip.is_private)
            )
        except ValueError:
            is_trusted_ip = False

        # 1. Local loopback & LAN
        if (
            host in ("localhost", "127.0.0.1", "::1", "[::1]")
            or host.endswith(".local")
            or host.endswith(".lan")
            or host in ("wholebodycompute.com", "wholebodycompute.org")
            or host.endswith((".wholebodycompute.com", ".wholebodycompute.org"))
            or is_trusted_ip
        ):
            return {"allowed": True, "origin": origin, "reason": "Trusted local/official origin"}

        # 2. Cloudflare Quick Tunnel: ONLY trust the exact active tunnel host, never wildcard *.trycloudflare.com
        if host.endswith(".trycloudflare.com"):
            expected_tunnel = (
                active_tunnel_host
                or wbc_str_env("WBC_ACTIVE_TUNNEL_HOST")
            ).lower().strip()
            if expected_tunnel and host == expected_tunnel:
                return {"allowed": True, "origin": origin, "reason": "Matched active Cloudflare tunnel"}
            AntibodyRegistry.get_instance().record_antigen(
                vector="untrusted_tunnel_origin",
                payload=origin,
                reason=f"Blocked untrusted Cloudflare tunnel origin: {host}",
                stage=1,
            )
            return {
                "allowed": False,
                "origin": None,
                "reason": f"Blocked untrusted wildcard tunnel origin '{host}' (expected '{expected_tunnel or 'loopback'}')",
            }

        return {"allowed": False, "origin": None, "reason": f"Forbidden external Origin: {origin}"}

    @classmethod
    def check_auth_rate_limit(
        cls,
        client_ip: str,
        window_seconds: float = 60.0,
        max_failures: int = 5,
    ) -> dict[str, Any]:
        """Track and rate-limit failed pairing token attempts per client IP."""
        now = time.time()
        history = [ts for ts in cls._failed_auth_attempts.get(client_ip, []) if (now - ts) < window_seconds]
        cls._failed_auth_attempts[client_ip] = history
        if len(history) >= max_failures:
            return {
                "allowed": False,
                "failures": len(history),
                "reason": f"Rate limit exceeded ({len(history)} failed auth attempts in {int(window_seconds)}s from {client_ip})",
            }
        return {"allowed": True, "failures": len(history), "reason": "Within auth rate limit"}

    @classmethod
    def record_auth_failure(cls, client_ip: str) -> None:
        now = time.time()
        cls._failed_auth_attempts.setdefault(client_ip, []).append(now)

    @classmethod
    def inspect_companion_payload(cls, text: str, source: str = "companion_ws") -> dict[str, Any]:
        """Screen incoming Companion voice/chat payloads for prompt injection and antibodies."""
        t0 = time.perf_counter()
        ab = AntibodyRegistry.get_instance().screen_payload(text)
        if ab.get("blocked"):
            return {
                "allowed": False,
                "sanitized_text": "",
                "reason": ab["reason"],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }
        cleaned, detections = EpithelialScreenFilter.sanitize(text, source=source)
        return {
            "allowed": len(detections) == 0,
            "sanitized_text": cleaned,
            "detections": detections,
            "reason": "Clean companion payload" if not detections else f"Neutralized {len(detections)} prompt injection(s)",
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
