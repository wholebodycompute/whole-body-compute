"""
Standalone Sovereign Training Session Controller (`whole_body_compute.integrations.pal_training_session`).

Orchestrates "Open Training" / `body train` completely standalone without requiring VoiceFi:
  1. Single-instance PID lock (`~/.whole_body_compute/training_ui.pid`) with `SIGUSR1` (bring to front),
     `SIGUSR2` / `SIGTERM` (stop & save), and `SIGINT` (cancel / clean exit) IPC.
  2. Idle "Ready to Train" Lobby (`PalTrainingPanel.show_lobby`) or immediate recording (`--start`).
  3. Live Apple Neural Engine (`LocalEarsEngine.start_ptt_mic_session(..., emit_rms=True, utterances=True)`)
     streaming ~12 Hz mic energy to the 5-bar waveform and attaching spoken explanations inline to steps.
  4. Spoken voice control phrases ("pause for authentication", "resume recording", "stop training",
     "save workflow", "cancel training") handled 100% locally on-device.
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
import signal
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from whole_body_compute.core.env import wbc_path_env
from whole_body_compute.integrations.pal_harness import PalCommandResult, PalHarness
from whole_body_compute.integrations.pal_trainer import (
    PalTeachRecorder,
    resolve_train_tap_binary,
)
from whole_body_compute.procedural_telemetry import get_wbc_data_dir
from whole_body_compute.stt.local_ears import LocalEarsEngine, PTTSession
from whole_body_compute.ui.training_panel import PalTrainingPanel, is_headless

logger = logging.getLogger("whole_body_compute.integrations.pal_training_session")

STOP_VOICE_RE = re.compile(
    r"^\s*(?:hey\s+pal[\s,]+)?(?:stop\s+training|finish\s+training|save\s+workflow)\s*[.!?]*$",
    re.IGNORECASE,
)
CANCEL_VOICE_RE = re.compile(
    r"^\s*(?:hey\s+pal[\s,]+)?cancel\s+training\s*[.!?]*$",
    re.IGNORECASE,
)


def get_training_pid_path(data_dir: Path | None = None) -> Path:
    """Return the canonical PID lock path (`~/.whole_body_compute/training_ui.pid`)."""
    base = Path(data_dir) if data_dir is not None else get_wbc_data_dir()
    return base / "training_ui.pid"


def get_ears_paused_path(data_dir: Path | None = None) -> Path:
    """Resolve the `ears.paused` hardware kill-switch marker path."""
    explicit = wbc_path_env("WBC_EARS_PAUSED_PATH")
    if explicit is not None:
        return explicit
    base = Path(data_dir) if data_dir is not None else get_wbc_data_dir()
    return base / "ears.paused"


def is_ears_paused(data_dir: Path | None = None) -> bool:
    """Return True when the user has paused Ears via the menu bar / kill switch."""
    return get_ears_paused_path(data_dir=data_dir).exists()


def read_running_training_pid(pid_path: Path | None = None) -> int | None:
    """Return the active standalone training UI PID if alive, removing stale PID files."""
    path = pid_path or get_training_pid_path()
    if not path.is_file():
        return None
    try:
        raw = path.read_text(encoding="utf-8").strip()
        if not raw:
            path.unlink(missing_ok=True)
            return None
        pid = int(raw.splitlines()[0].strip())
        if pid <= 0:
            path.unlink(missing_ok=True)
            return None
        os.kill(pid, 0)
        return pid
    except ProcessLookupError:
        with contextlib.suppress(OSError):
            path.unlink(missing_ok=True)
        return None
    except (PermissionError, ValueError, OSError):
        return None


def signal_standalone_training_process(
    action: str = "front",
    *,
    pid_path: Path | None = None,
    wait_timeout: float = 4.0,
) -> PalCommandResult | None:
    """
    Send a control signal to a running standalone training UI process if present:
      - `front`: `SIGUSR1` -> brings existing `PalTrainingPanel` to front
      - `stop`:  `SIGUSR2` -> flushes mic, saves workflow YAML, and exits cleanly
      - `cancel`: `SIGINT` -> cancels active recording without saving and exits
    """
    target_path = pid_path or get_training_pid_path()
    pid = read_running_training_pid(target_path)
    if pid is None or pid == os.getpid():
        return None

    act = (action or "front").strip().lower()
    sig_map = {
        "front": getattr(signal, "SIGUSR1", signal.SIGCONT),
        "stop": getattr(signal, "SIGUSR2", signal.SIGTERM),
        "cancel": signal.SIGINT,
    }
    sig = sig_map.get(act)
    if sig is None:
        return None

    try:
        os.kill(pid, sig)
    except OSError:
        return None

    if act == "front":
        return PalCommandResult(
            success=True,
            command="open training",
            action_type="training_focus",
            details=f"Focused active standalone training window (PID {pid})",
            spoken_summary="Training window is already open.",
        )

    deadline = time.monotonic() + max(0.2, wait_timeout)
    while time.monotonic() < deadline:
        if read_running_training_pid(target_path) is None:
            break
        time.sleep(0.08)

    if act == "stop":
        return PalCommandResult(
            success=True,
            command="stop training",
            action_type="training_stop",
            details="Stopped standalone training session and compiled workflow.",
            spoken_summary="Saved workflow from active training session.",
        )
    return PalCommandResult(
        success=True,
        command="cancel training",
        action_type="training_cancel",
        details="Cancelled standalone training session.",
        spoken_summary="Training cancelled.",
    )


def _dispatch_main(fn: Callable[[], None]) -> None:
    """Execute `fn` on the main AppKit thread when live, or synchronously in headless/main thread."""
    if is_headless() or threading.current_thread() is threading.main_thread():
        fn()
        return
    try:
        from PyObjCTools import AppHelper

        AppHelper.callAfter(fn)
    except (ImportError, RuntimeError, AttributeError):
        fn()


class PalStandaloneTrainingController:
    """
    Lifecycle orchestrator for standalone WBC Training Mode ("Open Training" / `body train`).
    """

    def __init__(
        self,
        *,
        ears_engine: LocalEarsEngine | None = None,
        panel: PalTrainingPanel | None = None,
        data_dir: Path | None = None,
        on_exit: Callable[[int], None] | None = None,
        train_tap_binary: Path | None = None,
    ):
        self.data_dir = Path(data_dir) if data_dir is not None else get_wbc_data_dir()
        self.pid_path = get_training_pid_path(self.data_dir)
        self.ears_engine = ears_engine
        self.panel = panel or PalTrainingPanel.get_instance()
        self.on_exit = on_exit
        self.train_tap_binary = train_tap_binary

        self._lock = threading.RLock()
        self._mic_session: PTTSession | None = None
        self._state: str = "idle"  # "idle" | "lobby" | "recording" | "stopping" | "closed"
        self._last_utterance_norm: str = ""
        self._last_result: PalCommandResult | None = None
        self._owns_pid_file: bool = False

    @property
    def state(self) -> str:
        return self._state

    @property
    def last_result(self) -> PalCommandResult | None:
        return self._last_result

    # ------------------------------------------------------------------
    # Single-Instance PID Lock
    # ------------------------------------------------------------------

    def acquire_single_instance_lock(self) -> int | None:
        """
        Acquire `training_ui.pid`. If another live process already holds it, sends `SIGUSR1`
        to bring its panel to the front and returns that existing PID. Returns `None` when
        this instance acquired the lock cleanly.
        """
        existing = read_running_training_pid(self.pid_path)
        if existing is not None and existing != os.getpid():
            signal_standalone_training_process("front", pid_path=self.pid_path)
            return existing

        try:
            self.pid_path.parent.mkdir(parents=True, exist_ok=True)
            self.pid_path.write_text(f"{os.getpid()}\n", encoding="utf-8")
            with contextlib.suppress(OSError):
                os.chmod(self.pid_path, 0o600)
            self._owns_pid_file = True
        except OSError as exc:
            logger.debug("Could not write training_ui.pid: %s", exc)
        return None

    def release_single_instance_lock(self) -> None:
        """Remove `training_ui.pid` if owned by this process."""
        if not self._owns_pid_file:
            return
        self._owns_pid_file = False
        with contextlib.suppress(OSError):
            if self.pid_path.is_file():
                txt = self.pid_path.read_text(encoding="utf-8").strip()
                if txt == str(os.getpid()):
                    self.pid_path.unlink(missing_ok=True)

    # ------------------------------------------------------------------
    # Lobby & Active Recording Lifecycle
    # ------------------------------------------------------------------

    def _bind_panel_completion_hooks(self) -> None:
        self.panel.on_save_complete = self._handle_panel_save_complete
        self.panel.on_cancel_complete = self._handle_panel_cancel_complete

    def _unbind_panel_completion_hooks(self) -> None:
        if getattr(self.panel, "on_save_complete", None) == self._handle_panel_save_complete:
            self.panel.on_save_complete = None
        if getattr(self.panel, "on_cancel_complete", None) == self._handle_panel_cancel_complete:
            self.panel.on_cancel_complete = None

    def open_lobby(self, default_name: str = "New Workflow") -> None:
        """Present the floating notepad card in its idle 'Ready' lobby state."""
        with self._lock:
            self._state = "lobby"
            self._bind_panel_completion_hooks()
            PalHarness._ACTIVE_STANDALONE_CONTROLLER = self

        self.panel.show_lobby(
            default_name=default_name or "New Workflow",
            on_start=self.start_recording,
            on_close=self.close_lobby,
        )

    def close_lobby(self) -> None:
        """Close the idle lobby without starting a recording."""
        with self._lock:
            if self._state == "closed":
                return
            self._state = "closed"
        self._shutdown_and_exit(exit_code=0, delay_sec=0.0)

    def bring_to_front(self) -> None:
        """Focus/raise the floating training card (triggered by `SIGUSR1`)."""
        _dispatch_main(self.panel.bring_to_front)

    def start_recording(self, workflow_name: str = "New Workflow") -> PalCommandResult:
        """Transition into live `● REC` mode: start Quartz AX recorder + ANE mic stream."""
        clean_name = (workflow_name or "New Workflow").strip() or "New Workflow"
        with self._lock:
            self._bind_panel_completion_hooks()
            PalHarness._ACTIVE_STANDALONE_CONTROLLER = self
            self._last_utterance_norm = ""

            tap_bin = (
                self.train_tap_binary
                if self.train_tap_binary is not None
                else resolve_train_tap_binary()
            )
            res = PalHarness.start_training(
                clean_name,
                _local_only=True,
                train_tap_binary=tap_bin,
            )
            if not res.success:
                self._last_result = res
                return res

            self._state = "recording"
            self._start_mic_stream_locked()
            self._last_result = res
            return res

    def _start_mic_stream_locked(self) -> None:
        """Launch continuous local ANE mic session unless `ears.paused` kill switch is active."""
        if is_ears_paused(self.data_dir):
            _dispatch_main(
                lambda: self._show_panel_status_note(
                    "Mic paused via kill switch - recording clicks & shortcuts only"
                )
            )
            return

        try:
            engine = self.ears_engine or LocalEarsEngine()
            self.ears_engine = engine
            session = engine.start_ptt_mic_session(
                max_sec=1800.0,
                emit_rms=True,
                utterances=True,
                on_rms=self.handle_rms,
                on_partial=self.handle_partial,
                on_utterance=self.handle_utterance,
            )
            if session is None:
                _dispatch_main(
                    lambda: self._show_panel_status_note(
                        "On-device mic unavailable - recording clicks & shortcuts only"
                    )
                )
                return
            self._mic_session = session
        except (OSError, RuntimeError, ValueError) as exc:
            logger.debug("Standalone training mic start skipped: %s", exc)
            _dispatch_main(
                lambda: self._show_panel_status_note(
                    "Mic unavailable - recording clicks & shortcuts only"
                )
            )

    def _show_panel_status_note(self, text: str) -> None:
        """Display a subtle non-destructive status line on the training panel subtitle."""
        with contextlib.suppress(AttributeError, RuntimeError):
            if self.panel._subtitle_lbl is not None and not is_headless():
                self.panel._subtitle_lbl.setStringValue_(text)

    # ------------------------------------------------------------------
    # Live Audio & Utterance Routing
    # ------------------------------------------------------------------

    def handle_rms(self, rms: float, is_speech: bool) -> None:
        """Route ~12 Hz ANE microphone RMS energy to the header's 5-bar waveform on main thread."""
        if self._state != "recording":
            return
        prob = 0.8 if is_speech else 0.1
        _dispatch_main(
            lambda: self.panel.update_audio_level(rms, prob=prob, is_speech=is_speech)
        )

    def handle_partial(self, text: str) -> None:
        """Optional live partial hook (kept lightweight so committed utterances stay clean)."""
        return

    @staticmethod
    def classify_voice_command(text: str) -> str | None:
        """
        Classify spoken control phrases before treating speech as a step annotation.
        Returns `"auth_pause"`, `"auth_resume"`, `"stop"`, `"cancel"`, or `None`.
        """
        clean = (text or "").strip()
        if not clean:
            return None
        for pat in PalTeachRecorder.AUTH_PAUSE_PATTERNS:
            if pat.search(clean):
                return "auth_pause"
        for pat in PalTeachRecorder.AUTH_RESUME_PATTERNS:
            if pat.search(clean):
                return "auth_resume"
        if STOP_VOICE_RE.match(clean):
            return "stop"
        if CANCEL_VOICE_RE.match(clean):
            return "cancel"
        return None

    def handle_utterance(self, raw_text: str, *, from_final_flush: bool = False) -> str | None:
        """
        Process a completed spoken utterance (either mid-session or trailing on stop).
        Applies AST vocab snapping when available, checks control commands, or attaches
        the explanation as a warm amber voice note on the active step.
        """
        clean = (raw_text or "").strip()
        if not clean:
            return None

        # Apply Stage-2 AST/phonetic normalization if engine is available
        snapped = clean
        if self.ears_engine is not None and self._mic_session is not None:
            try:
                snapped = self.ears_engine.apply_vocab_fusion(
                    clean,
                    bundle=self._mic_session.bundle,
                    backend="ane_sfspeech",
                ).text.strip() or clean
            except (RuntimeError, ValueError, AttributeError):
                snapped = clean

        cmd = self.classify_voice_command(clean) or self.classify_voice_command(snapped)
        if cmd == "auth_pause":
            def _do_pause():
                trainer = PalHarness.get_active_trainer()
                if trainer is not None and getattr(trainer, "recorder", None) is not None:
                    trainer.recorder.pause_auth("voice")
                self._show_panel_status_note(
                    "🔒 Auth paused - keystrokes hidden until you say 'resume recording'"
                )

            _dispatch_main(_do_pause)
            return "auth_pause"

        if cmd == "auth_resume":
            def _do_resume():
                trainer = PalHarness.get_active_trainer()
                if trainer is not None and getattr(trainer, "recorder", None) is not None:
                    trainer.recorder.resume_auth()
                self._show_panel_status_note(
                    "🔓 Recording resumed • Click, type, or narrate out loud"
                )

            _dispatch_main(_do_resume)
            return "auth_resume"

        if cmd == "stop":
            if not from_final_flush:
                _dispatch_main(lambda: self.stop_and_save())
            return "stop"

        if cmd == "cancel":
            if not from_final_flush:
                _dispatch_main(lambda: self.cancel())
            return "cancel"

        norm = re.sub(r"\s+", " ", snapped.lower()).strip()
        if from_final_flush and norm and norm == self._last_utterance_norm:
            return "duplicate_skipped"
        self._last_utterance_norm = norm

        _dispatch_main(lambda: PalHarness.record_voice_annotation(snapped))
        return "annotation"

    # ------------------------------------------------------------------
    # Stop / Save / Cancel Coordination
    # ------------------------------------------------------------------

    def detach_mic_before_stop(self, *, flush_trailing: bool = True) -> None:
        """
        Stop the active `PTTSession` cleanly (invoked either by `stop_and_save()`, `cancel()`,
        or `PalHarness.stop_training()` when the user clicks `✓ Save Workflow` in the UI).
        """
        with self._lock:
            session = self._mic_session
            self._mic_session = None

        if session is None:
            return

        try:
            trailing = session.finish(timeout=2.2)
            if flush_trailing and trailing and trailing.text and trailing.text.strip():
                self.handle_utterance(trailing.text.strip(), from_final_flush=True)
        except (OSError, RuntimeError, ValueError) as exc:
            logger.debug("PTTSession finish error: %s", exc)

    def _handle_panel_save_complete(self, result: Any) -> None:
        """Called after the user clicks `✓ Save Workflow` directly on `PalTrainingPanel`."""
        with self._lock:
            if isinstance(result, PalCommandResult):
                self._last_result = result
            if self._state in ("stopping", "closed"):
                return
            self._state = "closed"
        # Brief 0.9s beat when live so UnifiedDynamicIslandHUD / chime receipt finishes cleanly
        delay = 0.0 if is_headless() else 0.9
        self._shutdown_and_exit(exit_code=0, delay_sec=delay)

    def _handle_panel_cancel_complete(self) -> None:
        """Called after the user clicks `Cancel` directly on `PalTrainingPanel`."""
        with self._lock:
            if self._state in ("stopping", "closed"):
                return
            self._state = "closed"
        self._shutdown_and_exit(exit_code=0, delay_sec=0.0)

    def stop_and_save(self) -> PalCommandResult:
        """
        Stop mic session (flushing any trailing spoken explanation), compile & save the
        workflow YAML via `PalHarness.stop_training(_local_only=True)`, and exit cleanly.
        """
        with self._lock:
            if self._state in ("stopping", "closed"):
                return self._last_result or PalCommandResult(
                    success=False,
                    command="stop training",
                    action_type="training",
                    details="Training session already stopped",
                    spoken_summary="Training session already stopped",
                )
            was_lobby = self._state == "lobby"
            self._state = "stopping"

        if was_lobby:
            self.panel.hide()
            res = PalCommandResult(
                success=False,
                command="stop training",
                action_type="training",
                details="Closed idle training lobby (recording had not started)",
                spoken_summary="Closed training window.",
            )
            self._last_result = res
            self._state = "closed"
            self._shutdown_and_exit(exit_code=0, delay_sec=0.0)
            return res

        self.detach_mic_before_stop(flush_trailing=True)
        res = PalHarness.stop_training(_local_only=True)
        self._last_result = res
        self._state = "closed"
        delay = 0.0 if is_headless() else 0.9
        self._shutdown_and_exit(exit_code=0 if res.success else 1, delay_sec=delay)
        return res

    def cancel(self) -> PalCommandResult:
        """Abort recording without saving, discard mic buffer, and exit immediately."""
        with self._lock:
            if self._state in ("stopping", "closed"):
                return self._last_result or PalCommandResult(
                    success=False,
                    command="cancel training",
                    action_type="training",
                    details="Training session already closed",
                    spoken_summary="Training already closed",
                )
            was_lobby = self._state == "lobby"
            self._state = "stopping"

        self.detach_mic_before_stop(flush_trailing=False)
        if was_lobby:
            self.panel.hide()
            res = PalCommandResult(
                success=True,
                command="cancel training",
                action_type="training_cancel",
                details="Closed training lobby",
                spoken_summary="Closed training window.",
            )
        else:
            res = PalHarness.cancel_training(_local_only=True)

        self._last_result = res
        self._state = "closed"
        self._shutdown_and_exit(exit_code=0, delay_sec=0.0)
        return res

    def _shutdown_and_exit(self, *, exit_code: int = 0, delay_sec: float = 0.0) -> None:
        self._unbind_panel_completion_hooks()
        if PalHarness._ACTIVE_STANDALONE_CONTROLLER is self:
            PalHarness._ACTIVE_STANDALONE_CONTROLLER = None
        self.release_single_instance_lock()

        if self.on_exit is None:
            return

        cb = self.on_exit
        if delay_sec <= 0.0 or is_headless():
            cb(exit_code)
        else:
            t = threading.Timer(delay_sec, lambda: _dispatch_main(lambda: cb(exit_code)))
            t.daemon = True
            t.start()


def run_standalone_training_app(
    workflow_name: str | None = None,
    auto_start: bool = False,
) -> int:
    """
    Launch the standalone macOS accessory training app (`NSApplicationActivationPolicyAccessory`)
    so `PalTrainingPanel` and `PalHighlightOverlay` float cleanly across all spaces without
    cluttering the Dock.
    """
    exit_code_holder = [0]

    def _quit_loop(code: int) -> None:
        exit_code_holder[0] = int(code)
        if is_headless():
            return
        with contextlib.suppress(ImportError, RuntimeError, AttributeError):
            from PyObjCTools import AppHelper

            AppHelper.stopEventLoop()
        with contextlib.suppress(ImportError, RuntimeError, AttributeError):
            from AppKit import NSApplication

            NSApplication.sharedApplication().stop_(None)

    controller = PalStandaloneTrainingController(on_exit=_quit_loop)
    existing_pid = controller.acquire_single_instance_lock()
    if existing_pid is not None:
        return 0

    default_title = (workflow_name or "").strip() or "New Workflow"

    if is_headless():
        if auto_start:
            res = controller.start_recording(default_title)
            return 0 if res.success else 1
        controller.open_lobby(default_title)
        controller.release_single_instance_lock()
        return 0

    from AppKit import NSApplication, NSApplicationActivationPolicyAccessory
    from PyObjCTools import AppHelper

    app = NSApplication.sharedApplication()
    app.setActivationPolicy_(NSApplicationActivationPolicyAccessory)

    def _install_signals() -> None:
        def _on_usr1(_signum, _frame):
            controller.bring_to_front()

        def _on_stop_sig(_signum, _frame):
            _dispatch_main(lambda: controller.stop_and_save())

        def _on_cancel_sig(_signum, _frame):
            _dispatch_main(lambda: controller.cancel())

        if hasattr(signal, "SIGUSR1"):
            signal.signal(signal.SIGUSR1, _on_usr1)
        if hasattr(signal, "SIGUSR2"):
            signal.signal(signal.SIGUSR2, _on_stop_sig)
        signal.signal(signal.SIGTERM, _on_stop_sig)
        signal.signal(signal.SIGINT, _on_cancel_sig)

    _install_signals()

    def _boot():
        if auto_start:
            res = controller.start_recording(default_title)
            if not res.success:
                _quit_loop(1)
        else:
            controller.open_lobby(default_title)

    AppHelper.callAfter(_boot)
    try:
        AppHelper.runEventLoop()
    finally:
        controller.release_single_instance_lock()
    return exit_code_holder[0]
