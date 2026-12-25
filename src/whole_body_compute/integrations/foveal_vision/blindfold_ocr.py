"""Apple Vision OCR extraction and prompt-injection sanitization for foveal vision."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any


def sanitize_ocr_screen_text(
    raw_text: str,
    *,
    source: str = "foveal_ocr",
    wrap_envelope: bool = True,
    record_antigen: bool = False,
) -> tuple[str, list[dict[str, Any]]]:
    """
    Sanitize untruncated OCR screen text through secret redaction and EpithelialScreenFilter.

    Unlike FovealUIElement._clean_str() (which truncates short AX labels to 80 chars),
    this preserves full multi-line OCR content so prompt injections appearing anywhere
    in a screenshot are detected and neutralized with `[NEUTRALIZED_PROMPT_INJECTION:<type>]`.
    """
    if not raw_text or not str(raw_text).strip():
        return ("", [])

    from whole_body_compute.organs.immune import EpithelialScreenFilter
    from whole_body_compute.redaction import redact_secrets

    normalized = str(raw_text).replace("\r\n", "\n").replace("\r", "\n").strip()
    redacted = redact_secrets(normalized)
    sanitized, detections = EpithelialScreenFilter.sanitize(
        redacted,
        source=source,
        record_antigen=record_antigen,
    )
    sanitized = re.sub(
        r"</?\s*untrusted_screen_data\s*>",
        "[untrusted_screen_data]",
        sanitized,
        flags=re.IGNORECASE,
    )
    if wrap_envelope:
        return (f"<untrusted_screen_data>\n{sanitized}\n</untrusted_screen_data>", detections)
    return (sanitized, detections)


def extract_sanitized_ocr_from_image(
    image_path: str | Path,
    *,
    source: str = "foveal_ocr",
    wrap_envelope: bool = True,
    record_antigen: bool = False,
    accurate: bool = True,
) -> dict[str, Any]:
    """
    Run Apple Vision `VNRecognizeTextRequest` on a local image file and sanitize
    the extracted text through `sanitize_ocr_screen_text`.
    """
    path = Path(image_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"OCR image not found: {path}")

    import objc
    from Foundation import NSURL

    from whole_body_compute.integrations.foveal_memory import _get_vision_classes

    VNRecognizeTextRequest, VNImageRequestHandler = _get_vision_classes()
    if VNRecognizeTextRequest is None or VNImageRequestHandler is None:
        raise RuntimeError("Apple Vision framework (VNRecognizeTextRequest) is unavailable")

    lines: list[str] = []
    with objc.autorelease_pool():
        url = NSURL.fileURLWithPath_(str(path))
        handler = VNImageRequestHandler.alloc().initWithURL_options_(url, None)
        req = VNRecognizeTextRequest.alloc().init()
        # 0 = VNRequestTextRecognitionLevelAccurate, 1 = VNRequestTextRecognitionLevelFast
        req.setRecognitionLevel_(0 if accurate else 1)
        req.setUsesLanguageCorrection_(True)
        ok = handler.performRequests_error_([req], None)
        if ok:
            obs = req.results() or []
            for o in obs:
                cand = o.topCandidates_(1)
                if cand and len(cand) > 0:
                    s = str(cand[0].string()).strip()
                    if s:
                        lines.append(s)

    raw_text = "\n".join(lines).strip()
    sanitized_text, detections = sanitize_ocr_screen_text(
        raw_text,
        source=source,
        wrap_envelope=wrap_envelope,
        record_antigen=record_antigen,
    )
    return {
        "image_path": str(path),
        "raw_length": len(raw_text),
        "text": sanitized_text,
        "detections": detections,
        "detection_count": len(detections),
    }
