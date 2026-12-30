"""Pure-Python (<3ms) validator for WBC Right-Sized Planning Standard (T0-T3) artifacts."""

from __future__ import annotations

import re
from typing import Any

_FILE_REF_RE = re.compile(
    r"(?:^|[\s`('\"\[])("
    r"(?:src|tests|scripts|site|\.agents)/[A-Za-z0-9_./-]+"
    r"|[A-Za-z0-9_./-]+\.(?:py|ts|tsx|js|jsx|swift|sh)"
    r"|SKILL\.md"
    r")(?=$|[\s`)'\"\],:;])",
    re.MULTILINE,
)

_PHASE_HEADER_RE = re.compile(r"(?im)^#{2,4}\s+Phase\b")
_EXPLICIT_TIER_RE = re.compile(r"(?i)\*{0,2}Tier\*{0,2}\s*[:=]\*{0,2}\s*`?(T[0-3])`?\b")
_T2_T3_DECL_RE = re.compile(r"(?i)(?:\*{0,2}Tier\*{0,2}\s*[:=]\*{0,2}\s*`?T[23]`?\b|\bTier\s+`?T[23]`?\b)")
_ALLOWED_FILES_RE = re.compile(r"(?i)\bAllowed[- ]?Files?\b")
_SUBAGENT_RE = re.compile(r"(?i)\bSubagent\b")
_MODEL_RE = re.compile(r"(?i)\bModel\b")
_PHASE_WORD_RE = re.compile(r"(?i)\bPhase\b")
_VERIFICATION_RE = re.compile(r"(?i)(?:\bVerification\b|\bpytest\b|\bruff\b)")
_FLUSH_RE = re.compile(r"(?i)(?:\bFlush\b|\bbody\s+flush\b|\bbody\s+commit\b)")

_TEMPLATE_SNIPPET = (
    "**Tier**: T2\n"
    "| Phase | Subagent | Model | Allowed Files |\n"
    "| --- | --- | --- | --- |\n"
    "| Phase 1 | `wbc-builder` | `flash` | `src/...` |\n"
    "**Verification**: `uv run ruff check ... && uv run pytest ... -q --tb=short`\n"
    "**Flush Policy**: `body flush --auto` (or `body commit`) at phase boundary if CSI >= 0.45."
)


def is_plan_artifact_path(raw_path: str, args: dict[str, Any] | None = None) -> bool:
    """Return True if *raw_path* targets an executable plan artifact (`implementation_plan.md`, `/brain/*_plan.md`, or `.agents/*_PLAN.md`)."""
    norm = str(raw_path or "").replace("\\", "/").strip()
    if not norm:
        return False

    basename = norm.rsplit("/", 1)[-1]
    low_name = basename.lower()
    meta = args.get("ArtifactMetadata") if isinstance(args, dict) else None
    req_feedback = meta.get("RequestFeedback") if isinstance(meta, dict) else None
    if req_feedback is False:
        return False

    if low_name == "implementation_plan.md":
        return True

    if "/brain/" in norm:
        if req_feedback is True and low_name.endswith(".md"):
            return True
        return low_name.endswith("_plan.md")

    if "/.agents/" in norm or norm.startswith(".agents/"):
        return basename.endswith("_PLAN.md")

    return False


def validate_plan_markdown(content: str, *, file_path: str = "") -> dict[str, Any]:
    """Validate *content* against the WBC Right-Sized Planning Standard (T0-T3)."""
    text = str(content or "")
    refs: set[str] = set()
    for match in _FILE_REF_RE.finditer(text):
        ref = match.group(1).strip().rstrip(".,:;")
        if ref and not ref.endswith(("_plan.md", "_PLAN.md", "implementation_plan.md")):
            refs.add(ref)
    sorted_refs = sorted(refs)

    phase_count = len(_PHASE_HEADER_RE.findall(text))
    tier_match = _EXPLICIT_TIER_RE.search(text)
    explicit_tier = tier_match.group(1).upper() if tier_match else ""

    is_t2_t3 = (
        len(sorted_refs) >= 4
        or phase_count >= 2
        or explicit_tier in ("T2", "T3")
    )
    if not is_t2_t3:
        return {
            "valid": True,
            "tier": "T0/T1",
            "missing": [],
            "referenced_files": sorted_refs,
            "reason": "",
        }

    if explicit_tier == "T3" or len(sorted_refs) >= 9 or phase_count >= 3:
        detected_tier = "T3"
    else:
        detected_tier = "T2"

    missing: list[str] = []
    if not _T2_T3_DECL_RE.search(text):
        missing.append("tier")

    has_phase_table = bool(
        _ALLOWED_FILES_RE.search(text)
        or (
            _SUBAGENT_RE.search(text)
            and _PHASE_WORD_RE.search(text)
            and _MODEL_RE.search(text)
        )
    )
    if not has_phase_table:
        missing.append("phase_table")

    if not _VERIFICATION_RE.search(text):
        missing.append("verification_gate")

    if not _FLUSH_RE.search(text):
        missing.append("flush_policy")

    reason = ""
    if missing:
        target_label = file_path.rsplit("/", 1)[-1] if file_path else "plan"
        reason = (
            f"Blood-Brain Barrier Plan Standard Gate ({detected_tier} plan `{target_label}`: "
            f"{len(sorted_refs)} files, {phase_count} phases): missing {', '.join(missing)}.\n"
            f"Add the required WBC Right-Sized Planning Standard sections:\n"
            f"{_TEMPLATE_SNIPPET}"
        )

    return {
        "valid": len(missing) == 0,
        "tier": detected_tier,
        "missing": missing,
        "referenced_files": sorted_refs,
        "reason": reason,
    }
