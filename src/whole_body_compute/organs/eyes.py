"""
Organ 03 (The Eyes, Hands & Ears): The Eyes - Foveal Vision & Screen Accessibility.

Provides sub-15ms (<420 tokens) zero-screenshot inspection and driving for Electron,
Chromium, and native macOS applications (Claude, Muse, Grok, Arc, Chrome) with 0 MB local model weights.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from whole_body_compute.doctor import check_organ_the_eyes
from whole_body_compute.integrations.foveal_vision import (
    CONTAINER_AX_ROLES,
    INTERACTIVE_AX_ROLES,
    AXElementNode,
    FovealUIElement,
    FovealVisionEngine,
    FovealWindowSnapshot,
    SpatialMotorCache,
    build_foveal_screen_context,
    capture_foveal_snapshot,
    extract_sanitized_ocr_from_image,
    run_foveal_daemon,
    sanitize_ocr_screen_text,
    send_foveal_socket_request,
)
from whole_body_compute.organs.hud_overlay import highlight_elements

logger = logging.getLogger("whole_body_compute.organs.eyes")


class OrganEyes:
    """High-level interface to Organ 03 (The Eyes / Foveal Vision)."""

    @classmethod
    def inspect(
        cls,
        app: str | None = None,
        pid: int | None = None,
        title: str | None = None,
        max_elements: int | None = None,
        filter_query: str | None = None,
        include_floating: bool = False,
        include_status_bar: bool = False,
        read_last: bool = False,
    ) -> FovealWindowSnapshot:
        """Inspect active or background application/tab accessibility DOM in <15ms."""
        return FovealVisionEngine.capture_snapshot(
            pid=pid,
            app_name=app,
            window_title_query=title,
            max_elements=max_elements,
            filter_query=filter_query,
            include_floating=include_floating,
            include_status_bar=include_status_bar,
            read_last=read_last,
        )

    @classmethod
    def drive(
        cls,
        app: str | None = None,
        pid: int | None = None,
        title: str | None = None,
        click: str | None = None,
        click_label: str | None = None,
        role: str | None = None,
        click_xy: str | None = None,
        hover: str | None = None,
        right_click: str | None = None,
        double_click: str | None = None,
        attach: str | None = None,
        chain: str | list[str | dict[str, Any]] | None = None,
        type_text: str | None = None,
        type_into: tuple | None = None,
        paste_text: str | None = None,
        scroll: str | None = None,
        scroll_amount: int | None = None,
        scroll_target: str | None = None,
        hotkey: str | None = None,
        menu: str | None = None,
        submit: bool = False,
        wait_reply: float | None = None,
        read_last: bool = False,
        max_elements: int | None = None,
        filter_query: str | None = None,
        include_floating: bool = False,
        include_status_bar: bool = False,
        allow_focus_steal: bool = False,
        no_cursor: bool = False,
    ) -> FovealWindowSnapshot:
        """Inspect and execute tactile actuation on target application."""
        return FovealVisionEngine.capture_snapshot(
            pid=pid,
            app_name=app,
            window_title_query=title,
            max_elements=max_elements,
            filter_query=filter_query,
            include_floating=include_floating,
            include_status_bar=include_status_bar,
            click=click,
            click_label=click_label,
            role=role,
            click_xy=click_xy,
            hover=hover,
            right_click=right_click,
            double_click=double_click,
            attach=attach,
            chain=chain,
            type_text=type_text,
            type_into=type_into,
            paste_text=paste_text,
            scroll=scroll,
            scroll_amount=scroll_amount,
            scroll_target=scroll_target,
            hotkey=hotkey,
            menu=menu,
            submit=submit,
            wait_reply=wait_reply,
            read_last=read_last,
            allow_focus_steal=allow_focus_steal,
            no_cursor=no_cursor,
        )

    @classmethod
    def actuate(
        cls,
        click: str | None = None,
        click_label: str | None = None,
        role: str | None = None,
        click_xy: str | None = None,
        hover: str | None = None,
        right_click: str | None = None,
        double_click: str | None = None,
        attach: str | None = None,
        chain: str | list[str | dict[str, Any]] | None = None,
        type_text: str | None = None,
        type_into: tuple | None = None,
        paste_text: str | None = None,
        scroll: str | None = None,
        scroll_amount: int | None = None,
        scroll_target: str | None = None,
        hotkey: str | None = None,
        menu: str | None = None,
        submit: bool = False,
        snapshot: FovealWindowSnapshot | None = None,
        app_name: str | None = None,
        pid: int | None = None,
        window_title: str | None = None,
        allow_focus_steal: bool = False,
        no_cursor: bool = False,
    ) -> dict[str, Any]:
        """Perform direct tactile actuation without re-inspecting."""
        return FovealVisionEngine.actuate(
            click=click,
            click_label=click_label,
            role=role,
            click_xy=click_xy,
            hover=hover,
            right_click=right_click,
            double_click=double_click,
            attach=attach,
            chain=chain,
            type_text=type_text,
            type_into=type_into,
            paste_text=paste_text,
            scroll=scroll,
            scroll_amount=scroll_amount,
            scroll_target=scroll_target,
            hotkey=hotkey,
            menu=menu,
            submit=submit,
            snapshot=snapshot,
            app_name=app_name,
            pid=pid,
            window_title=window_title,
            allow_focus_steal=allow_focus_steal,
            no_cursor=no_cursor,
        )

    @classmethod
    def wait_for_reply(
        cls,
        app_name: str | None = None,
        pid: int | None = None,
        window_title: str | None = None,
        timeout_sec: float = 15.0,
        poll_interval_sec: float = 0.25,
        pre_snapshot: FovealWindowSnapshot | None = None,
    ) -> dict[str, Any]:
        """Wait for streaming reply in target app window to settle."""
        return FovealVisionEngine.wait_for_reply(
            app_name=app_name,
            pid=pid,
            window_title=window_title,
            timeout_sec=timeout_sec,
            poll_interval_sec=poll_interval_sec,
            pre_snapshot=pre_snapshot,
        )

    @classmethod
    def extract_text_blocks(cls, snapshot: FovealWindowSnapshot | None) -> list[str]:
        """Extract meaningful text blocks from target snapshot."""
        return FovealVisionEngine.extract_text_blocks(snapshot)

    @classmethod
    def status(cls) -> dict[str, Any]:
        """Check anatomical health status of the Eyes organ."""
        return check_organ_the_eyes()

    @classmethod
    def execute_recipe(
        cls,
        recipe_or_path: Any,
        raw_prompt: str = "",
        explicit_args: dict[str, Any] | None = None,
        require_signed: bool = True,
        trusted_keys: dict[str, str] | None = None,
    ) -> Any:
        """
        Verify SHA-256 + Ed25519 signature and Hoare contracts before executing a
        `PalWorkflow` recipe across `OrganEyes` and `Hands`.
        """
        from pathlib import Path

        import yaml

        from whole_body_compute.hub import verify_recipe_for_execution
        from whole_body_compute.integrations.pal_workflow import (
            PalWorkflowRecipe,
            PalWorkflowRunner,
        )

        if isinstance(recipe_or_path, (str, Path)):
            p = Path(recipe_or_path).expanduser()
            raw_data = yaml.safe_load(p.read_text(encoding="utf-8"))
            verify_recipe_for_execution(
                raw_data,
                require_signed=require_signed,
                trusted_keys=trusted_keys,
                check_compatibility=True,
            )
            recipe_obj = PalWorkflowRecipe.model_validate(raw_data)
        elif isinstance(recipe_or_path, dict):
            verify_recipe_for_execution(
                recipe_or_path,
                require_signed=require_signed,
                trusted_keys=trusted_keys,
                check_compatibility=True,
            )
            recipe_obj = PalWorkflowRecipe.model_validate(recipe_or_path)
        else:
            recipe_obj = recipe_or_path
            verify_recipe_for_execution(
                recipe_obj,
                require_signed=require_signed,
                trusted_keys=trusted_keys,
                check_compatibility=True,
            )

        return PalWorkflowRunner.execute_recipe(
            recipe_obj,
            raw_prompt=raw_prompt,
            explicit_args=explicit_args,
            require_signed=require_signed,
            trusted_keys=trusted_keys,
        )

    @classmethod
    def sanitize_ocr(
        cls,
        raw_text: str,
        *,
        source: str = "foveal_ocr",
        wrap_envelope: bool = True,
        record_antigen: bool = False,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Sanitize untruncated OCR screen text through redact_secrets and EpithelialScreenFilter."""
        return sanitize_ocr_screen_text(
            raw_text,
            source=source,
            wrap_envelope=wrap_envelope,
            record_antigen=record_antigen,
        )

    @classmethod
    def ocr_image(
        cls,
        image_path: str | Path,
        *,
        source: str = "foveal_ocr",
        wrap_envelope: bool = True,
        record_antigen: bool = False,
        accurate: bool = True,
    ) -> dict[str, Any]:
        """Extract and sanitize screen text from an image via Apple Vision VNRecognizeTextRequest."""
        return extract_sanitized_ocr_from_image(
            image_path,
            source=source,
            wrap_envelope=wrap_envelope,
            record_antigen=record_antigen,
            accurate=accurate,
        )


def inspect_app(
    app: str | None = None,
    pid: int | None = None,
    title: str | None = None,
    max_elements: int | None = None,
    filter_query: str | None = None,
    include_floating: bool = False,
    include_status_bar: bool = False,
    read_last: bool = False,
) -> FovealWindowSnapshot:
    """Functional convenience to inspect an application."""
    return OrganEyes.inspect(
        app=app,
        pid=pid,
        title=title,
        max_elements=max_elements,
        filter_query=filter_query,
        include_floating=include_floating,
        include_status_bar=include_status_bar,
        read_last=read_last,
    )


def drive_app(
    app: str | None = None,
    pid: int | None = None,
    title: str | None = None,
    click: str | None = None,
    click_xy: str | None = None,
    hover: str | None = None,
    right_click: str | None = None,
    attach: str | None = None,
    chain: str | list[str | dict[str, Any]] | None = None,
    type_text: str | None = None,
    paste_text: str | None = None,
    scroll: str | None = None,
    hotkey: str | None = None,
    menu: str | None = None,
    submit: bool = False,
    wait_reply: float | None = None,
    read_last: bool = False,
    max_elements: int | None = None,
    filter_query: str | None = None,
    include_floating: bool = False,
    include_status_bar: bool = False,
    allow_focus_steal: bool = False,
    no_cursor: bool = False,
) -> FovealWindowSnapshot:
    """Functional convenience to inspect and actuate an application."""
    return OrganEyes.drive(
        app=app,
        pid=pid,
        title=title,
        click=click,
        click_xy=click_xy,
        hover=hover,
        right_click=right_click,
        attach=attach,
        chain=chain,
        type_text=type_text,
        paste_text=paste_text,
        scroll=scroll,
        hotkey=hotkey,
        menu=menu,
        submit=submit,
        wait_reply=wait_reply,
        read_last=read_last,
        max_elements=max_elements,
        filter_query=filter_query,
        include_floating=include_floating,
        include_status_bar=include_status_bar,
        allow_focus_steal=allow_focus_steal,
        no_cursor=no_cursor,
    )


__all__ = [
    "CONTAINER_AX_ROLES",
    "INTERACTIVE_AX_ROLES",
    "AXElementNode",
    "FovealUIElement",
    "FovealVisionEngine",
    "FovealWindowSnapshot",
    "OrganEyes",
    "SpatialMotorCache",
    "build_foveal_screen_context",
    "capture_foveal_snapshot",
    "check_organ_the_eyes",
    "drive_app",
    "extract_sanitized_ocr_from_image",
    "highlight_elements",
    "inspect_app",
    "run_foveal_daemon",
    "sanitize_ocr_screen_text",
    "send_foveal_socket_request",
]
