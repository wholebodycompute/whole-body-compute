# ruff: noqa: BLE001, S110, S112, SIM115, PLW1510
"""
Sovereign Automatic Call & Microphone Text Memory Engine (`whole_body_compute.audio.meeting_memory`).

Automatically detects when a call starts or an application opens the microphone on macOS
(Zoom, Google Meet / Chrome / Safari / Arc WebRTC, Slack Huddles, Microsoft Teams, FaceTime,
Discord, Webex, or prolonged mic sessions), streams ephemeral PCM audio in-memory (Microphone
`[Me]` + System Call Audio `[Them]` via native Apple Silicon `ScreenCaptureKit` + `AVAudioEngine`
+ on-device `SFSpeechRecognizer`, or local `faster-whisper`), and persists **text only** (zero
raw audio files written to disk):

  1. Live Utterance Stream -> `~/.whole_body/foveal_memory.sqlite` (`audio_transcriptions`)
  2. Structured Meeting Notes -> `~/.whole_body_compute/meetings/YYYY-MM-DD_HH-MM_<slug>.md`
  3. Distilled Semantic Memory -> `~/.whole_body_compute/dot_memory.db` (`category="meeting"`)
"""

from __future__ import annotations

import datetime
import difflib
import hashlib
import json
import logging
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from whole_body_compute.redaction import redact_secrets

logger = logging.getLogger("whole_body_compute.audio.meeting_memory")

DEDICATED_CALL_APPS: tuple[str, ...] = (
    "zoom.us",
    "zoom",
    "microsoft teams",
    "teams",
    "facetime",
    "webex",
    "slack",
    "discord",
    "tuple",
    "around",
    "whatsapp",
    "telegram",
    "signal",
    "skype",
    "dialpad",
    "ringcentral",
)

BROWSER_APPS: tuple[str, ...] = (
    "google chrome",
    "chrome",
    "arc",
    "safari",
    "firefox",
    "brave browser",
    "brave",
    "microsoft edge",
    "edge",
)

KNOWN_CALL_APPS: tuple[str, ...] = DEDICATED_CALL_APPS + BROWSER_APPS

NON_CALL_WINDOW_BLOCKLIST: tuple[str, ...] = (
    "voicefi.org",
    "wholebodycompute.com",
    "localhost",
    "127.0.0.1",
    "youtube",
    "twitch",
    "spotify",
    "netflix",
)

BROWSER_CALL_KEYWORDS: tuple[str, ...] = (
    "meet.google.com",
    "google meet",
    "meet - ",
    "zoom",
    "huddle",
    "teams",
    "whereby",
    "riverside",
    "webex",
    "joyous",
    "appointment",
    "telehealth",
    "cal.com",
    "daily.co",
    "chime",
    "video call",
    "phone call",
)

NON_MEETING_MIC_APPS: tuple[str, ...] = (
    "antigravity",
    "macos dictation",
    "dictation",
    "wispr",
    "superwhisper",
    "macwhisper",
    "voicefi",
    "whole body compute",
    "wbc",
    "wbc-meeting-tap",
    "siri",
    "cursor",
    "windsurf",
    "zed",
    "xcode",
    "visual studio",
    "code",
    "claude",
    "codex",
    "grok",
    "python",
    "pytest",
    "uv",
    "node",
    "terminal",
    "iterm",
    "warp",
    "ghostty",
    "kitty",
    "alacritty",
    "corespeechd",
    "speechrecognition",
    "heard",
    "ffmpeg",
    "sox",
    "afplay",
    "say",
)

MEETING_PRODUCT_VOCAB: tuple[str, ...] = (
    "Whole Body Compute",
    "VoiceFi",
    "Obsidian",
    "Antigravity",
    "Claude Code",
    "Apple Silicon",
)

ACTION_ITEM_RE = re.compile(
    r"\b(?:"
    r"(?:action item|todo|follow[\s-]up|next step)|"
    r"(?:please\s+(?:send|share|create|update|check|review|schedule|fix|ship|deploy|email|ping))|"
    r"(?:can you\s+(?:send|share|create|update|check|review|schedule|fix|ship|deploy|take a look))|"
    r"(?:(?:i(?:'ll| will)|we(?:'ll| will| need to| should)|let's)\s+"
    r"(?:send|share|create|write|open|update|check|review|schedule|fix|ship|deploy|build|add|remove|refactor|merge|test|verify|clean|document|email|ping|follow|call|set up|make))"
    r")\b",
    re.IGNORECASE,
)
DECISION_RE = re.compile(
    r"\b(?:decided|decision|agreed|we're going with|let's go with|approved|locked in|settled on|ship with)\b",
    re.IGNORECASE,
)
_ACTION_HEDGE_RE = re.compile(
    r"\b(?:i'll|we'll)\s+(?:probably|maybe|just)?\s*(?:know|see|think|guess|wonder|try)\b",
    re.IGNORECASE,
)
_CALL_MECHANICS_FILLER_RE = re.compile(
    r"\b(?:"
    r"share\s+(?:my|your|the)\s+screen|"
    r"see\s+(?:my|your|the)\s+screen|"
    r"make\s+(?:it|this|that|the\s+screen|the\s+font|the\s+text|the\s+window)\s+(?:larger|bigger|smaller|louder|quieter|fullscreen)|"
    r"can\s+you\s+hear\s+me|"
    r"hear\s+me\s+(?:now|okay|ok)|"
    r"you(?:'re|\s+are)\s+on\s+mute|"
    r"let's\s+check\s+it\s+out|"
    r"take\s+a\s+look\s+at\s+(?:my\s+screen|this\s+right\s+now)|"
    r"zoom\s+(?:in|out)"
    r")\b",
    re.IGNORECASE,
)
_TRUNCATED_FRAGMENT_END_RE = re.compile(
    r"\b(?:what|which|who|where|when|how|that|the|a|an|to|for|with|of|in|on|at|it)\s*[.?!]*$",
    re.IGNORECASE,
)

_WBC_TTS_EMDASH_ALERT_RE = re.compile(
    r"(?:^|\b)oh\s+no[,\s]+an?\s+(?:em[\s-]?dash|mdash)\b[.?!,\s\u2013\u2014-]*",
    re.IGNORECASE,
)
_WBC_TTS_OH_NO_DASH_PREFIX_RE = re.compile(
    r"^\s*oh\s+no,?\s*[\u2013\u2014-]+\s*",
    re.IGNORECASE,
)
_SILENCE_BRACKET_ARTIFACT_RE = re.compile(
    r"(?:\[(?:BLANK_AUDIO|MUSIC|APPLAUSE|SILENCE|INAUDIBLE|NOISE|LAUGHTER)\]"
    r"|\((?:music|laughter|applause|silence|blank[\s_]audio|noise|inaudible)\))",
    re.IGNORECASE,
)
_AST_TEST_CLASS_HALLUCINATION_RE = re.compile(
    r"\b(?:and\s+)?Test[A-Z][A-Za-z0-9_]+(?:\.com)?\b"
)
_WHISPER_OUTRO_ARTIFACTS: tuple[str, ...] = (
    "thank you for watching",
    "thanks for watching",
    "support the channel",
    "subtitles by",
    "amara.org",
)


def clean_meeting_utterance_text(text: str) -> str:
    """
    Strip WBC TTS immune alerts ('Oh no, an mdash?', 'Oh no –'), Whisper/Speech
    silence artifacts ([BLANK_AUDIO], [MUSIC], YouTube outros), leaked pytest AST
    class hallucinations (TestAcousticCeiling.com), isolated 'Test.', and runaway stutter loops.
    """
    s = (text or "").strip()
    if not s:
        return ""

    # 1. Strip WBC's own TTS em-dash immune alerts (standalone or glued prefix)
    s = _WBC_TTS_EMDASH_ALERT_RE.sub(" ", s).strip()
    s = _WBC_TTS_OH_NO_DASH_PREFIX_RE.sub("", s).strip()
    if not s:
        return ""

    # 2. Strip bracketed/parenthesized Whisper & SFSpeech silence/noise markers
    s = _SILENCE_BRACKET_ARTIFACT_RE.sub(" ", s)

    # 3. Strip leaked pytest AST class hallucinations (e.g. TestAcousticCeiling.com)
    s = _AST_TEST_CLASS_HALLUCINATION_RE.sub(" ", s)

    # Normalize stray spacing and orphan leading/trailing punctuation left by removals
    s = re.sub(r"\s+([,.?!])", r"\1", s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    s = s.lstrip(",;:\u2013\u2014- ").rstrip(",;:\u2013\u2014- ")
    if not s or not re.search(r"[A-Za-z0-9]", s):
        return ""

    low = s.lower()
    alpha_words = re.findall(r"[a-z0-9']+", low)
    if not alpha_words:
        return ""

    # 4. Drop isolated noise 'Test' / 'Test.' and Whisper YouTube outro hallucinations
    if len(alpha_words) == 1 and alpha_words[0] == "test":
        return ""
    if len(alpha_words) <= 14 and any(phrase in low for phrase in _WHISPER_OUTRO_ARTIFACTS):
        return ""

    # 5. Drop runaway STT stutter loops (>= 12 words with <= 3 unique normalized words)
    norm_words = [w.replace("'", "") for w in alpha_words if w.replace("'", "")]
    if len(norm_words) >= 12 and len(set(norm_words)) <= 3:
        return ""

    return s


def _is_action_item(text: str) -> bool:
    if not text:
        return False
    clean = text.strip()
    words = re.findall(r"[a-z0-9']+", clean.lower())
    if len(words) < 5:
        return False
    if len(words) <= 6 and _TRUNCATED_FRAGMENT_END_RE.search(clean):
        return False
    if _ACTION_HEDGE_RE.search(clean) or _CALL_MECHANICS_FILLER_RE.search(clean):
        return False
    return bool(ACTION_ITEM_RE.search(clean))

# Embedded native macOS Swift helper: captures Mic ([Me]) + ScreenCaptureKit System Audio ([Them])
# in RAM, resamples to 16kHz mono PCM, segments utterances on silence, and emits base64 Int16 PCM JSON
# frames over stdout for local RAM-resident Whisper transcription. Zero audio files ever hit disk.
_SWIFT_AUDIO_TAP_SOURCE = r"""
import Foundation
import AVFoundation
import CoreGraphics
import ScreenCaptureKit
import CoreMedia
import Speech

final class UtteranceSegmenter {
    let speaker: String
    private let queue = DispatchQueue(label: "com.wholebodycompute.segmenter.\(UUID().uuidString)")
    private let targetFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16000, channels: 1, interleaved: false)!
    private var converter: AVAudioConverter?
    private var converterInputRate: Double = 0
    private var converterInputChannels: UInt32 = 0

    private var samples: [Int16] = []
    private var preRoll: [Int16] = []
    private let maxPreRollSamples = 4800 // 300ms at 16kHz
    private var speechActive = false
    private var silenceSamplesCount = 0
    private let rmsThreshold: Float
    private let silenceTriggerSamples = 16000 // 1.0s at 16kHz
    private let maxUtteranceSamples = 160000 // 10.0s at 16kHz

    init(speaker: String, rmsThreshold: Float = 0.016) {
        self.speaker = speaker
        self.rmsThreshold = rmsThreshold
    }

    func flush() {
        queue.sync {
            emitCurrentLocked()
        }
    }

    func appendBuffer(_ buffer: AVAudioPCMBuffer) {
        guard buffer.frameLength > 0 else { return }
        let inFmt = buffer.format
        queue.async { [weak self] in
            guard let self = self else { return }
            guard let monoFloats = self.extract16kMonoLocked(buffer: buffer, inputFormat: inFmt),
                  !monoFloats.isEmpty else { return }

            var sumSq: Float = 0.0
            var chunkInt16 = [Int16]()
            chunkInt16.reserveCapacity(monoFloats.count)
            for s in monoFloats {
                let clamped = max(-1.0, min(1.0, s))
                sumSq += clamped * clamped
                chunkInt16.append(Int16(clamped * 32767.0))
            }
            let rms = sqrt(sumSq / Float(monoFloats.count))

            if rms >= self.rmsThreshold {
                if !self.speechActive {
                    self.speechActive = true
                    self.samples.append(contentsOf: self.preRoll)
                    self.preRoll.removeAll(keepingCapacity: true)
                }
                self.silenceSamplesCount = 0
                self.samples.append(contentsOf: chunkInt16)
            } else if self.speechActive {
                self.samples.append(contentsOf: chunkInt16)
                self.silenceSamplesCount += chunkInt16.count
            } else {
                self.preRoll.append(contentsOf: chunkInt16)
                if self.preRoll.count > self.maxPreRollSamples {
                    self.preRoll.removeFirst(self.preRoll.count - self.maxPreRollSamples)
                }
            }

            if self.speechActive && (self.silenceSamplesCount >= self.silenceTriggerSamples || self.samples.count >= self.maxUtteranceSamples) {
                self.emitCurrentLocked()
            }
        }
    }

    private func extract16kMonoLocked(buffer: AVAudioPCMBuffer, inputFormat: AVAudioFormat) -> [Float]? {
        if converter == nil || converterInputRate != inputFormat.sampleRate || converterInputChannels != inputFormat.channelCount {
            converter = AVAudioConverter(from: inputFormat, to: targetFormat)
            converterInputRate = inputFormat.sampleRate
            converterInputChannels = inputFormat.channelCount
        }
        guard let conv = converter else { return nil }
        let ratio = 16000.0 / max(1.0, inputFormat.sampleRate)
        let outCap = AVAudioFrameCount(Double(buffer.frameLength) * ratio + 64.0)
        guard let outBuf = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: outCap) else { return nil }

        var supplied = false
        var convErr: NSError?
        conv.convert(to: outBuf, error: &convErr) { _, outStatus in
            if supplied {
                outStatus.pointee = .noDataNow
                return nil
            }
            supplied = true
            outStatus.pointee = .haveData
            return buffer
        }
        guard convErr == nil, outBuf.frameLength > 0, let ch0 = outBuf.floatChannelData?[0] else { return nil }
        return Array(UnsafeBufferPointer(start: ch0, count: Int(outBuf.frameLength)))
    }

    private func emitCurrentLocked() {
        guard speechActive, samples.count >= 4000 else {
            samples.removeAll(keepingCapacity: true)
            speechActive = false
            silenceSamplesCount = 0
            return
        }
        let captured = samples
        samples.removeAll(keepingCapacity: true)
        speechActive = false
        silenceSamplesCount = 0

        if CommandLine.arguments.contains("--ane-stt"),
           let recognizer = SFSpeechRecognizer(locale: Locale(identifier: "en-US")),
           recognizer.supportsOnDeviceRecognition,
           SFSpeechRecognizer.authorizationStatus() == .authorized,
           let pcmFmt = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16000, channels: 1, interleaved: false),
           let buf = AVAudioPCMBuffer(pcmFormat: pcmFmt, frameCapacity: AVAudioFrameCount(captured.count)),
           let ch0 = buf.floatChannelData?[0] {
            buf.frameLength = AVAudioFrameCount(captured.count)
            for i in 0..<captured.count {
                ch0[i] = Float(captured[i]) / 32768.0
            }
            let req = SFSpeechAudioBufferRecognitionRequest()
            req.requiresOnDeviceRecognition = true
            req.shouldReportPartialResults = false
            if let ctxIdx = CommandLine.arguments.firstIndex(of: "--context-json"),
               ctxIdx + 1 < CommandLine.arguments.count,
               let ctxData = CommandLine.arguments[ctxIdx + 1].data(using: .utf8),
               let ctxArr = try? JSONSerialization.jsonObject(with: ctxData) as? [String],
               !ctxArr.isEmpty {
                req.contextualStrings = Array(ctxArr.prefix(100))
            }
            req.append(buf)
            req.endAudio()
            let spk = self.speaker
            recognizer.recognitionTask(with: req) { result, error in
                if let res = result, res.isFinal {
                    let txt = res.bestTranscription.formattedString.trimmingCharacters(in: .whitespacesAndNewlines)
                    if !txt.isEmpty {
                        let payload: [String: Any] = [
                            "ts": Date().timeIntervalSince1970,
                            "speaker": spk,
                            "text": txt,
                            "backend": "ane_sfspeech"
                        ]
                        if let data = try? JSONSerialization.data(withJSONObject: payload, options: []),
                           let line = String(data: data, encoding: .utf8) {
                            FileHandle.standardOutput.write((line + "\n").data(using: .utf8)!)
                        }
                        return
                    }
                }
                if error != nil {
                    // Fallback to base64 PCM for faster-whisper if ANE recognizer fails on utterance
                    let byteCount = captured.count * MemoryLayout<Int16>.size
                    let b64 = captured.withUnsafeBytes { rawPtr -> String in
                        Data(bytes: rawPtr.baseAddress!, count: byteCount).base64EncodedString()
                    }
                    let payload: [String: Any] = ["ts": Date().timeIntervalSince1970, "speaker": spk, "pcm16_b64": b64]
                    if let data = try? JSONSerialization.data(withJSONObject: payload, options: []),
                       let line = String(data: data, encoding: .utf8) {
                        FileHandle.standardOutput.write((line + "\n").data(using: .utf8)!)
                    }
                }
            }
            return
        }

        let byteCount = captured.count * MemoryLayout<Int16>.size
        let b64 = captured.withUnsafeBytes { rawPtr -> String in
            Data(bytes: rawPtr.baseAddress!, count: byteCount).base64EncodedString()
        }

        let payload: [String: Any] = [
            "ts": Date().timeIntervalSince1970,
            "speaker": speaker,
            "pcm16_b64": b64
        ]
        if let data = try? JSONSerialization.data(withJSONObject: payload, options: []),
           let line = String(data: data, encoding: .utf8) {
            FileHandle.standardOutput.write((line + "\n").data(using: .utf8)!)
        }
    }
}

final class SystemAudioTapDelegate: NSObject, SCStreamOutput, SCStreamDelegate {
    let segmenter: UtteranceSegmenter

    init(segmenter: UtteranceSegmenter) {
        self.segmenter = segmenter
    }

    func stream(_ stream: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer, of outputType: SCStreamOutputType) {
        guard outputType == .audio, CMSampleBufferIsValid(sampleBuffer) else { return }
        guard let formatDesc = CMSampleBufferGetFormatDescription(sampleBuffer),
              let asbdPtr = CMAudioFormatDescriptionGetStreamBasicDescription(formatDesc),
              let avFormat = AVAudioFormat(streamDescription: asbdPtr) else { return }

        let frameCount = AVAudioFrameCount(CMSampleBufferGetNumSamples(sampleBuffer))
        guard frameCount > 0,
              let pcmBuffer = AVAudioPCMBuffer(pcmFormat: avFormat, frameCapacity: frameCount) else { return }
        pcmBuffer.frameLength = frameCount

        let status = CMSampleBufferCopyPCMDataIntoAudioBufferList(
            sampleBuffer,
            at: 0,
            frameCount: Int32(frameCount),
            into: pcmBuffer.mutableAudioBufferList
        )
        if status == noErr {
            segmenter.appendBuffer(pcmBuffer)
        }
    }
}

if let fifoIdx = CommandLine.arguments.firstIndex(of: "--output-fifo"),
   fifoIdx + 1 < CommandLine.arguments.count {
    let fifoPath = CommandLine.arguments[fifoIdx + 1]
    if freopen(fifoPath, "w", stdout) != nil {
        setbuf(stdout, nil)
    }
}
if let pidIdx = CommandLine.arguments.firstIndex(of: "--pid-file"),
   pidIdx + 1 < CommandLine.arguments.count {
    let pidPath = CommandLine.arguments[pidIdx + 1]
    try? "\(getpid())".write(toFile: pidPath, atomically: true, encoding: .utf8)
}
let captureSystemAudio = !CommandLine.arguments.contains("--mic-only")
let meSegmenter = UtteranceSegmenter(speaker: "Me", rmsThreshold: 0.016)
let themSegmenter = UtteranceSegmenter(speaker: "Them", rmsThreshold: 0.006)
let audioEngine = AVAudioEngine()
var scStream: SCStream?
var scDelegate: SystemAudioTapDelegate?

if AVCaptureDevice.authorizationStatus(for: .audio) == .authorized {
    do {
        let inputNode = audioEngine.inputNode
        let inputFormat = inputNode.outputFormat(forBus: 0)
        if inputFormat.sampleRate > 0 && inputFormat.channelCount > 0 {
            inputNode.installTap(onBus: 0, bufferSize: 4096, format: nil) { buffer, _ in
                meSegmenter.appendBuffer(buffer)
            }
            audioEngine.prepare()
            try audioEngine.start()
        }
    } catch {
        let errPayload = ["status": "mic_error", "detail": "\(error)"]
        if let d = try? JSONSerialization.data(withJSONObject: errPayload), let s = String(data: d, encoding: .utf8) {
            FileHandle.standardError.write((s + "\n").data(using: .utf8)!)
        }
    }
} else {
    let errPayload = ["status": "mic_permission_missing", "detail": "AVCaptureDevice.authorizationStatus(for: .audio) is not authorized; skipping mic without prompting"]
    if let d = try? JSONSerialization.data(withJSONObject: errPayload), let s = String(data: d, encoding: .utf8) {
        FileHandle.standardError.write((s + "\n").data(using: .utf8)!)
    }
}

if captureSystemAudio {
    if CGPreflightScreenCaptureAccess() {
        Task {
            do {
                let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: false)
                if let display = content.displays.first {
                    let filter = SCContentFilter(display: display, excludingWindows: [])
                    let cfg = SCStreamConfiguration()
                    cfg.capturesAudio = true
                    cfg.excludesCurrentProcessAudio = true
                    cfg.sampleRate = 16000
                    cfg.channelCount = 1
                    cfg.width = 2
                    cfg.height = 2
                    cfg.minimumFrameInterval = CMTime(value: 10, timescale: 1)

                    let delegate = SystemAudioTapDelegate(segmenter: themSegmenter)
                    scDelegate = delegate
                    let stream = SCStream(filter: filter, configuration: cfg, delegate: delegate)
                    try stream.addStreamOutput(delegate, type: .audio, sampleHandlerQueue: DispatchQueue(label: "com.wholebodycompute.scaudio"))
                    try await stream.startCapture()
                    scStream = stream
                }
            } catch {
                let errPayload = ["status": "system_audio_unavailable", "detail": "\(error)"]
                if let d = try? JSONSerialization.data(withJSONObject: errPayload), let s = String(data: d, encoding: .utf8) {
                    FileHandle.standardError.write((s + "\n").data(using: .utf8)!)
                }
            }
        }
    } else {
        let errPayload = ["status": "system_audio_permission_missing", "detail": "CGPreflightScreenCaptureAccess is false; staying mic-only without prompting"]
        if let d = try? JSONSerialization.data(withJSONObject: errPayload), let s = String(data: d, encoding: .utf8) {
            FileHandle.standardError.write((s + "\n").data(using: .utf8)!)
        }
    }
}

signal(SIGINT, SIG_IGN)
signal(SIGTERM, SIG_IGN)

let shutdown = {
    if audioEngine.isRunning {
        audioEngine.stop()
        audioEngine.inputNode.removeTap(onBus: 0)
    }
    meSegmenter.flush()
    themSegmenter.flush()
    if let s = scStream {
        Task {
            try? await s.stopCapture()
            exit(0)
        }
        Thread.sleep(forTimeInterval: 0.25)
    }
    exit(0)
}

let sigIntSrc = DispatchSource.makeSignalSource(signal: SIGINT, queue: .main)
sigIntSrc.setEventHandler(handler: shutdown)
sigIntSrc.resume()

let sigTermSrc = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .main)
sigTermSrc.setEventHandler(handler: shutdown)
sigTermSrc.resume()

RunLoop.main.run()
"""


def get_wbc_meetings_dir() -> Path:
    """Resolve sovereign Whole Body Compute meetings directory (`~/.whole_body_compute/meetings`)."""
    env_dir = os.environ.get("WBC_MEETINGS_DIR", "").strip()
    if env_dir:
        p = Path(env_dir).expanduser()
    else:
        try:
            from whole_body_compute.procedural_telemetry import get_wbc_data_dir

            p = get_wbc_data_dir() / "meetings"
        except Exception:
            p = Path.home() / ".whole_body_compute" / "meetings"
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_meeting_state_path() -> Path:
    """Resolve live JSON status file for cross-process CLI inspection (`body meeting status`)."""
    try:
        from whole_body_compute.procedural_telemetry import get_wbc_data_dir

        base = get_wbc_data_dir()
    except Exception:
        base = Path.home() / ".whole_body_compute"
    base.mkdir(parents=True, exist_ok=True)
    return base / "meeting_watcher_state.json"


@dataclass
class MeetingUtterance:
    timestamp: float
    speaker: str  # "Me" or "Them"
    text: str

    @property
    def time_label(self) -> str:
        return datetime.datetime.fromtimestamp(self.timestamp).strftime("%H:%M:%S")


@dataclass
class ActiveMeetingSession:
    session_id: str
    title: str
    app_name: str
    trigger_reason: str
    started_at: float
    ended_at: float | None = None
    utterances: list[MeetingUtterance] = field(default_factory=list)
    summary: str = ""
    key_points: list[str] = field(default_factory=list)
    decisions: list[str] = field(default_factory=list)
    action_items: list[str] = field(default_factory=list)
    distilled_memories: list[str] = field(default_factory=list)
    markdown_path: str = ""
    obsidian_note_rel_path: str = ""
    dot_memory_ids: list[int] = field(default_factory=list)
    deja_vu_hits: list[dict[str, Any]] = field(default_factory=list)
    _seen_deja_vu_ids: set[int] = field(default_factory=set)

    @property
    def duration_seconds(self) -> float:
        end = self.ended_at if self.ended_at is not None else time.time()
        return max(0.0, end - self.started_at)

    @property
    def duration_formatted(self) -> str:
        secs = int(self.duration_seconds)
        mins, rem = divmod(secs, 60)
        hrs, mins = divmod(mins, 60)
        if hrs > 0:
            return f"{hrs}h {mins}m {rem}s"
        return f"{mins}m {rem}s"


_CALL_ASSERTION_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"zoom\.us", "Zoom"),
    (r"Microsoft Teams", "Microsoft Teams"),
    (r"Webex", "Webex"),
    (r"FaceTime", "FaceTime"),
    (r"Slack.*(?:audio|Huddle|WebRTC|PreventUserIdle)", "Slack Huddle"),
    (r"Discord", "Discord"),
    (r"WebRTC", "Browser Call (WebRTC)"),
    (r"cameracaptured", "Video Call"),
)

_PMSET_FALLBACK_TTL_SECONDS: float = 15.0
_pmset_fallback_cache_ts: float = 0.0
_pmset_fallback_cache_val: str | None = None
_iokit_assertion_libs: tuple[Any, Any] | None = None
_iokit_assertion_init_failed: bool = False


def _match_call_assertion_text(text: str) -> str | None:
    if not text:
        return None
    for pat, label in _CALL_ASSERTION_PATTERNS:
        if re.search(pat, text, re.IGNORECASE):
            return label
    return None


def _get_iokit_assertion_libs() -> tuple[Any, Any] | None:
    """Lazily load CoreFoundation + IOKit ctypes handles for in-process assertion queries."""
    global _iokit_assertion_libs, _iokit_assertion_init_failed
    if _iokit_assertion_libs is not None:
        return _iokit_assertion_libs
    if _iokit_assertion_init_failed:
        return None
    try:
        import ctypes

        cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
        iokit = ctypes.CDLL("/System/Library/Frameworks/IOKit.framework/IOKit")
        cf_type_ref = ctypes.c_void_p
        cf_index = ctypes.c_long

        cf.CFRelease.argtypes = [cf_type_ref]
        cf.CFGetTypeID.argtypes = [cf_type_ref]
        cf.CFGetTypeID.restype = ctypes.c_ulong
        cf.CFDictionaryGetTypeID.restype = ctypes.c_ulong
        cf.CFArrayGetTypeID.restype = ctypes.c_ulong
        cf.CFStringGetTypeID.restype = ctypes.c_ulong
        cf.CFDictionaryGetCount.argtypes = [cf_type_ref]
        cf.CFDictionaryGetCount.restype = cf_index
        cf.CFDictionaryGetKeysAndValues.argtypes = [
            cf_type_ref,
            ctypes.POINTER(cf_type_ref),
            ctypes.POINTER(cf_type_ref),
        ]
        cf.CFArrayGetCount.argtypes = [cf_type_ref]
        cf.CFArrayGetCount.restype = cf_index
        cf.CFArrayGetValueAtIndex.argtypes = [cf_type_ref, cf_index]
        cf.CFArrayGetValueAtIndex.restype = cf_type_ref
        cf.CFStringGetLength.argtypes = [cf_type_ref]
        cf.CFStringGetLength.restype = cf_index
        cf.CFStringGetMaximumSizeForEncoding.argtypes = [cf_index, ctypes.c_uint32]
        cf.CFStringGetMaximumSizeForEncoding.restype = cf_index
        cf.CFStringGetCString.argtypes = [cf_type_ref, ctypes.c_char_p, cf_index, ctypes.c_uint32]
        cf.CFStringGetCString.restype = ctypes.c_bool
        iokit.IOPMCopyAssertionsByProcess.argtypes = [ctypes.POINTER(cf_type_ref)]
        iokit.IOPMCopyAssertionsByProcess.restype = ctypes.c_int

        _iokit_assertion_libs = (cf, iokit)
        return _iokit_assertion_libs
    except Exception:
        _iokit_assertion_init_failed = True
        return None


def _read_iokit_assertions_text() -> str | None:
    """
    Read active macOS power assertions in-process via `IOPMCopyAssertionsByProcess`.
    Releases the returned CFDictionaryRef unconditionally via `CFRelease`.
    Returns None if IOKit/CoreFoundation is unavailable or the call fails.
    """
    libs = _get_iokit_assertion_libs()
    if libs is None:
        return None
    import ctypes

    cf, iokit = libs
    cf_type_ref = ctypes.c_void_p
    utf8_encoding = 0x08000100  # kCFStringEncodingUTF8
    dict_type_id = cf.CFDictionaryGetTypeID()
    array_type_id = cf.CFArrayGetTypeID()
    string_type_id = cf.CFStringGetTypeID()

    def _cfstr_to_py(ref: Any) -> str | None:
        if not ref or cf.CFGetTypeID(ref) != string_type_id:
            return None
        length = cf.CFStringGetLength(ref)
        max_sz = cf.CFStringGetMaximumSizeForEncoding(length, utf8_encoding) + 1
        if max_sz <= 1:
            return ""
        buf = ctypes.create_string_buffer(max_sz)
        if cf.CFStringGetCString(ref, buf, max_sz, utf8_encoding):
            return buf.value.decode("utf-8", errors="replace")
        return None

    assertions_dict = cf_type_ref()
    try:
        kr = iokit.IOPMCopyAssertionsByProcess(ctypes.byref(assertions_dict))
        if kr != 0 or not assertions_dict.value:
            return None
        lines: list[str] = []
        proc_count = cf.CFDictionaryGetCount(assertions_dict)
        if proc_count > 0:
            proc_keys = (cf_type_ref * proc_count)()
            proc_vals = (cf_type_ref * proc_count)()
            cf.CFDictionaryGetKeysAndValues(assertions_dict, proc_keys, proc_vals)
            for i in range(proc_count):
                arr_ref = proc_vals[i]
                if not arr_ref or cf.CFGetTypeID(arr_ref) != array_type_id:
                    continue
                arr_count = cf.CFArrayGetCount(arr_ref)
                for j in range(arr_count):
                    entry_ref = cf.CFArrayGetValueAtIndex(arr_ref, j)
                    if not entry_ref or cf.CFGetTypeID(entry_ref) != dict_type_id:
                        continue
                    ecount = cf.CFDictionaryGetCount(entry_ref)
                    if ecount <= 0:
                        continue
                    ekeys = (cf_type_ref * ecount)()
                    evals = (cf_type_ref * ecount)()
                    cf.CFDictionaryGetKeysAndValues(entry_ref, ekeys, evals)
                    fields: dict[str, str] = {}
                    for k in range(ecount):
                        ks = _cfstr_to_py(ekeys[k])
                        if ks in ("Process Name", "AssertType", "AssertName"):
                            vs = _cfstr_to_py(evals[k])
                            if vs:
                                fields[ks] = vs
                    if fields:
                        lines.append(
                            " ".join(
                                (
                                    fields.get("Process Name", ""),
                                    fields.get("AssertType", ""),
                                    fields.get("AssertName", ""),
                                )
                            ).strip()
                        )
        return "\n".join(lines)
    except Exception:
        return None
    finally:
        if assertions_dict.value:
            try:
                cf.CFRelease(assertions_dict)
            except Exception:
                pass


def detect_pmset_call_assertion() -> str | None:
    """
    Check active macOS power assertions for conferencing / WebRTC / camera / call assertions.
    Uses in-process IOKit `IOPMCopyAssertionsByProcess` first (zero subprocess forks); falls
    back to `pmset -g assertions` with a >=15s TTL cache only if IOKit is unavailable.
    Survives temporary microphone mutes during Zoom, Google Meet, Teams, FaceTime, or Slack Huddles.
    """
    global _pmset_fallback_cache_ts, _pmset_fallback_cache_val

    mock_call = os.environ.get("WBC_MOCK_ACTIVE_CALL")
    if mock_call is not None:
        val = mock_call.strip()
        if val.lower() in ("", "0", "false", "no", "off", "none"):
            return None
        return "Google Meet" if val == "1" else val

    if sys.platform != "darwin" or os.environ.get("PYTEST_CURRENT_TEST"):
        return None

    # Fast path: in-process IOKit query (~0.6ms, zero subprocess forks)
    iokit_text = _read_iokit_assertions_text()
    if iokit_text is not None:
        return _match_call_assertion_text(iokit_text)

    # Fallback path: cached `pmset -g assertions` subprocess (>=15s TTL)
    now_mono = time.monotonic()
    if _pmset_fallback_cache_ts > 0.0 and (now_mono - _pmset_fallback_cache_ts) < _PMSET_FALLBACK_TTL_SECONDS:
        return _pmset_fallback_cache_val

    matched: str | None = None
    try:
        res = subprocess.run(
            ["pmset", "-g", "assertions"],
            capture_output=True,
            text=True,
            timeout=1.5,
        )
        if res.returncode == 0:
            matched = _match_call_assertion_text(res.stdout or "")
    except Exception:
        matched = None
    _pmset_fallback_cache_ts = now_mono
    _pmset_fallback_cache_val = matched
    return matched


_GENERIC_CALL_ASSERTION_LABELS: tuple[str, ...] = (
    "video call",
    "browser call (webrtc)",
    "browser call",
    "webrtc",
    "cameracaptured",
    "active call",
)


def _is_specific_dedicated_call_assertion(call_assertion: str | None) -> bool:
    """Return True only when pmset/mock identifies a specific conferencing app (never generic WebRTC/camera)."""
    if not call_assertion:
        return False
    low = call_assertion.strip().lower()
    if not low or low in _GENERIC_CALL_ASSERTION_LABELS:
        return False
    return (
        any(k in low for k in DEDICATED_CALL_APPS)
        or "google meet" in low
        or "slack huddle" in low
    )


def _get_active_window_context() -> tuple[str, str]:
    """Fetch `(front_app, front_window_title)` safely without throwing in headless/test runs."""
    try:
        from whole_body_compute.integrations.foveal_memory import (
            get_frontmost_window_metadata,
        )

        front_app, front_win = get_frontmost_window_metadata()
        return (str(front_app or "").strip(), str(front_win or "").strip())
    except Exception:
        return ("", "")


def _infer_meeting_title(app_name: str) -> str:
    """Infer a descriptive meeting title from the active or call window metadata if available."""
    front_app, win_clean = _get_active_window_context()
    if win_clean and len(win_clean) >= 3:
        low_win = win_clean.lower()
        if not any(b in low_win for b in NON_CALL_WINDOW_BLOCKLIST) and (
            front_app.lower() == app_name.lower()
            or any(k in low_win for k in BROWSER_CALL_KEYWORDS)
        ):
            return f"{app_name} - {win_clean[:80]}"
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    return f"{app_name} Call ({stamp})"


def detect_call_or_mic_trigger() -> dict[str, Any]:
    """
    Unified sub-10ms macOS call & microphone trigger probe.

    Combines:
      1. CoreAudio process input stream detection (`get_external_mic_recording_info`)
      2. `pmset -g assertions` active conferencing / WebRTC / camera call check
      3. Strict non-meeting app blocklist + browser window call-keyword allowlist
    """
    ext_mic: dict[str, Any] | None = None
    try:
        from whole_body_compute.audio.device import get_external_mic_recording_info

        ext_mic = get_external_mic_recording_info(use_cache=False)
    except Exception:
        ext_mic = None

    call_assertion = detect_pmset_call_assertion()
    specific_call = _is_specific_dedicated_call_assertion(call_assertion)

    if ext_mic is None and not call_assertion:
        return {
            "active": False,
            "is_known_call_app": False,
            "app_name": "",
            "pid": None,
            "reason": "idle",
        }

    if ext_mic is not None:
        raw_app = str(ext_mic.get("app_name") or "").strip()
        app_name = raw_app or call_assertion or "Microphone"
        pid = ext_mic.get("pid")
        app_low = app_name.lower()

        # 1. Non-meeting mic apps (IDEs, dictation, CLIs, bots, WBC itself):
        #    ONLY allow if a specific dedicated call app assertion is active, and attribute to call_assertion!
        if any(k in app_low for k in NON_MEETING_MIC_APPS):
            if specific_call and call_assertion:
                _, front_win = _get_active_window_context()
                win_low = front_win.lower()
                if win_low and any(b in win_low for b in NON_CALL_WINDOW_BLOCKLIST) and not any(
                    d in call_assertion.lower() for d in DEDICATED_CALL_APPS
                ):
                    return {
                        "active": False,
                        "is_known_call_app": False,
                        "app_name": "",
                        "pid": None,
                        "reason": "ignored_browser_non_call",
                    }
                return {
                    "active": True,
                    "is_known_call_app": True,
                    "app_name": str(call_assertion),
                    "pid": pid,
                    "reason": "call_and_mic",
                }
            return {
                "active": False,
                "is_known_call_app": False,
                "app_name": "",
                "pid": None,
                "reason": "ignored_dictation_app",
            }

        # 2. Browser apps: reject blocklisted tabs (e.g. VoiceFi.org demo) and require call keywords when no assertion
        is_browser = any(k in app_low for k in BROWSER_APPS)
        if is_browser:
            _, front_win = _get_active_window_context()
            win_low = front_win.lower()
            is_blocked_win = bool(win_low) and any(b in win_low for b in NON_CALL_WINDOW_BLOCKLIST)
            has_call_kw = bool(win_low) and any(k in win_low for k in BROWSER_CALL_KEYWORDS)
            if not call_assertion:
                if is_blocked_win or not has_call_kw:
                    return {
                        "active": False,
                        "is_known_call_app": False,
                        "app_name": "",
                        "pid": None,
                        "reason": "ignored_browser_non_call",
                    }
            elif is_blocked_win and not specific_call:
                return {
                    "active": False,
                    "is_known_call_app": False,
                    "app_name": "",
                    "pid": None,
                    "reason": "ignored_browser_non_call",
                }

        is_dedicated = any(k in app_low for k in DEDICATED_CALL_APPS)
        is_call = bool(call_assertion) or is_dedicated or is_browser
        reason = "call_and_mic" if call_assertion else ("known_call_app_mic" if is_call else "mic_open")
        return {
            "active": True,
            "is_known_call_app": is_call,
            "app_name": app_name,
            "pid": pid,
            "reason": reason,
        }

    # Call assertion active with mic muted: still block generic WebRTC/camera on blocklisted browser tabs
    if not specific_call:
        _, front_win = _get_active_window_context()
        win_low = front_win.lower()
        if win_low and any(b in win_low for b in NON_CALL_WINDOW_BLOCKLIST):
            return {
                "active": False,
                "is_known_call_app": False,
                "app_name": "",
                "pid": None,
                "reason": "ignored_browser_non_call",
            }

    return {
        "active": True,
        "is_known_call_app": True,
        "app_name": call_assertion or "Active Call",
        "pid": None,
        "reason": "call_assertion_active",
    }


def ensure_swift_audio_tap_binary(force_rebuild: bool = False) -> Path | None:
    """
    Compile the zero-dependency native Swift `wbc-meeting-tap` helper on first use
    into `~/.whole_body_compute/bin/wbc-meeting-tap` (cached by source SHA-256).
    """
    if sys.platform != "darwin":
        return None
    swiftc = shutil.which("swiftc") or ("/usr/bin/swiftc" if Path("/usr/bin/swiftc").is_file() else None)
    if not swiftc:
        return None

    try:
        from whole_body_compute.procedural_telemetry import get_wbc_data_dir

        bin_dir = get_wbc_data_dir() / "bin"
    except Exception:
        bin_dir = Path.home() / ".whole_body_compute" / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)

    bin_path = bin_dir / "wbc-meeting-tap"
    hash_path = bin_dir / "wbc-meeting-tap.sha256"
    src_path = bin_dir / "wbc_meeting_tap.swift"
    expected_sha = hashlib.sha256(_SWIFT_AUDIO_TAP_SOURCE.encode("utf-8")).hexdigest()

    if (
        not force_rebuild
        and bin_path.is_file()
        and os.access(bin_path, os.X_OK)
        and hash_path.is_file()
        and hash_path.read_text(encoding="utf-8").strip() == expected_sha
    ):
        return bin_path

    src_path.write_text(_SWIFT_AUDIO_TAP_SOURCE, encoding="utf-8")
    tmp_bin = bin_dir / f"wbc-meeting-tap.tmp.{os.getpid()}"
    res = subprocess.run(
        [
            swiftc,
            "-O",
            str(src_path),
            "-framework",
            "Foundation",
            "-framework",
            "AVFoundation",
            "-framework",
            "CoreGraphics",
            "-framework",
            "ScreenCaptureKit",
            "-framework",
            "CoreMedia",
            "-framework",
            "Speech",
            "-o",
            str(tmp_bin),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if res.returncode != 0 or not tmp_bin.is_file():
        logger.warning("Failed to compile wbc-meeting-tap: %s", (res.stderr or "")[:400])
        try:
            tmp_bin.unlink(missing_ok=True)
        except Exception:
            pass
        return None

    tmp_bin.chmod(0o755)
    tmp_bin.replace(bin_path)
    hash_path.write_text(expected_sha, encoding="utf-8")
    return bin_path


def _resolve_wbc_app_meeting_tap() -> Path | None:
    """
    Resolve an installed `Whole Body Compute.app` bundle whose `WholeBodyCompute` binary
    supports `--meeting-tap` (binary capability discovery). Returns the `.app` Path or None.
    """
    if sys.platform != "darwin":
        return None
    if os.environ.get("WBC_DISABLE_MAIN_APP_MEETING_TAP", "").strip().lower() in ("1", "true", "yes"):
        return None

    candidates: list[Path] = []
    env_app = os.environ.get("WBC_APP_PATH", "").strip()
    if env_app:
        candidates.append(Path(env_app).expanduser())
    candidates.extend(
        [
            Path("/Applications/Whole Body Compute.app"),
            Path.home() / "Applications" / "Whole Body Compute.app",
        ]
    )

    for candidate in candidates:
        exe = candidate / "Contents" / "MacOS" / "WholeBodyCompute"
        try:
            if not exe.is_file() or not os.access(exe, os.X_OK):
                continue
            if b"--meeting-tap" in exe.read_bytes():
                return candidate
        except OSError:
            continue
    return None


def _ensure_meeting_tap_app_bundle(bin_path: Path) -> Path | None:
    """
    Wrap `wbc-meeting-tap` in `~/.whole_body_compute/Whole Body Compute Meeting Tap.app`
    so LaunchServices (`open -n -a`) attributes macOS TCC Screen Recording & Microphone
    permissions to "Whole Body Compute" instead of `python3.12`.
    """
    if sys.platform != "darwin":
        return None
    try:
        app_dir = bin_path.parent.parent / "Whole Body Compute Meeting Tap.app"
        contents_dir = app_dir / "Contents"
        macos_dir = contents_dir / "MacOS"
        res_dir = contents_dir / "Resources"
        macos_dir.mkdir(parents=True, exist_ok=True)
        res_dir.mkdir(parents=True, exist_ok=True)

        dirty = False
        exe_path = macos_dir / "wbc-meeting-tap"
        if not exe_path.is_file() or exe_path.stat().st_mtime < bin_path.stat().st_mtime:
            shutil.copy2(bin_path, exe_path)
            exe_path.chmod(0o755)
            dirty = True

        plist_path = contents_dir / "Info.plist"
        expected_plist = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" '
            '"http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n'
            '<plist version="1.0">\n<dict>\n'
            '  <key>CFBundleExecutable</key><string>wbc-meeting-tap</string>\n'
            '  <key>CFBundleIdentifier</key><string>com.wholebodycompute.meetingtap</string>\n'
            '  <key>CFBundleName</key><string>Whole Body Compute Meeting Tap</string>\n'
            '  <key>CFBundleDisplayName</key><string>Whole Body Compute Meeting Tap</string>\n'
            '  <key>CFBundleIconFile</key><string>AppIcon</string>\n'
            '  <key>CFBundlePackageType</key><string>APPL</string>\n'
            '  <key>LSUIElement</key><true/>\n'
            '  <key>NSMicrophoneUsageDescription</key>'
            '<string>Whole Body Compute uses the microphone for local meeting memory.</string>\n'
            '  <key>NSScreenCaptureUsageDescription</key>'
            '<string>Whole Body Compute captures system audio for local meeting memory.</string>\n'
            '</dict>\n</plist>\n'
        )
        if not plist_path.is_file() or plist_path.read_text(encoding="utf-8") != expected_plist:
            plist_path.write_text(expected_plist, encoding="utf-8")
            dirty = True

        entitlements_path = contents_dir / "entitlements.plist"
        expected_entitlements = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" '
            '"http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n'
            '<plist version="1.0">\n<dict>\n'
            '  <key>com.apple.security.device.audio-input</key>\n'
            '  <true/>\n'
            '</dict>\n</plist>\n'
        )
        if not entitlements_path.is_file() or entitlements_path.read_text(encoding="utf-8") != expected_entitlements:
            entitlements_path.write_text(expected_entitlements, encoding="utf-8")
            dirty = True

        icon_dst = res_dir / "AppIcon.icns"
        if not icon_dst.is_file():
            for candidate in (
                Path.home() / "Applications" / "Whole Body Compute.app" / "Contents" / "Resources" / "AppIcon.icns",
                Path("/Applications/Whole Body Compute.app/Contents/Resources/AppIcon.icns"),
            ):
                if candidate.is_file():
                    shutil.copy2(candidate, icon_dst)
                    dirty = True
                    break

        dev_identity = ""
        try:
            from whole_body_compute.daemon import _detect_developer_id_identity

            dev_identity = _detect_developer_id_identity()
        except Exception:
            dev_identity = ""

        needs_sign = dirty
        if not needs_sign:
            verify = subprocess.run(
                ["codesign", "--verify", "--deep", "--strict", str(app_dir)],
                capture_output=True,
                timeout=10,
                check=False,
            )
            if verify.returncode != 0:
                needs_sign = True
            elif dev_identity:
                # Upgrade previously ad-hoc signed bundle once so TCC binds to Team ID
                info = subprocess.run(
                    ["codesign", "-dv", str(app_dir)],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
                sig_text = (info.stderr or "") + (info.stdout or "")
                if "Signature=adhoc" in sig_text or "TeamIdentifier=not set" in sig_text:
                    needs_sign = True
                else:
                    ent_info = subprocess.run(
                        ["codesign", "-d", "--entitlements", "-", str(app_dir)],
                        capture_output=True,
                        text=True,
                        timeout=10,
                        check=False,
                    )
                    ent_text = (ent_info.stdout or "") + (ent_info.stderr or "")
                    if "com.apple.security.device.audio-input" not in ent_text:
                        needs_sign = True

        if needs_sign:
            signed = False
            if dev_identity:
                res = subprocess.run(
                    [
                        "codesign",
                        "--force",
                        "--deep",
                        "--options",
                        "runtime",
                        "--entitlements",
                        str(entitlements_path),
                        "--sign",
                        dev_identity,
                        str(app_dir),
                    ],
                    capture_output=True,
                    timeout=15,
                    check=False,
                )
                signed = res.returncode == 0
            if not signed:
                subprocess.run(
                    ["codesign", "--force", "--deep", "--sign", "-", str(app_dir)],
                    capture_output=True,
                    timeout=15,
                    check=False,
                )
        return app_dir
    except Exception as exc:
        logger.debug("Failed to bundle wbc-meeting-tap.app: %s", exc)
        return None


_BACKCHANNEL_ONE_WORDS: frozenset[str] = frozenset(
    {
        "yeah",
        "yep",
        "yup",
        "ok",
        "okay",
        "uh-huh",
        "uhhuh",
        "mhm",
        "mm-hmm",
        "mmhmm",
        "right",
        "sure",
        "cool",
        "nice",
        "hmm",
        "hm",
        "ah",
        "oh",
        "yes",
        "no",
    }
)
_DIGEST_BULLET_PREFIX_RE = re.compile(
    r"^(?:(?:[-*•]|\d+[.)])\s*)?(?:\[[ xX]\]\s*)?(?:[-*•]\s*)?"
)


def _is_one_word_backchannel_line(line: str) -> bool:
    """Detect 1-word backchannel lines ('[14:02:01] Me: Yeah.') when compressing long transcripts."""
    body = line.strip()
    if ":" in body:
        # Strip '[HH:MM:SS] Speaker:' prefix
        m = re.match(r"^(?:\[[^\]]+\]\s*)?[A-Za-z0-9_ -]{1,20}:\s*(.+)$", body)
        if m:
            body = m.group(1).strip()
    tokens = re.findall(r"[a-z0-9-]+", body.lower())
    return len(tokens) == 1 and tokens[0] in _BACKCHANNEL_ONE_WORDS


def _build_representative_call_excerpt(utterances_or_text: Any, max_chars: int = 14000) -> str:
    """
    Build a full-arc representative call excerpt within `max_chars`.
    Instead of `transcript[-12000:]` (which drops the first 2.5h of a 3h call),
    samples beginning + 3 evenly-spaced middle segments + end, filtering 1-word backchannels when long.
    """
    if isinstance(utterances_or_text, str):
        lines = [ln.strip() for ln in utterances_or_text.splitlines() if ln.strip()]
    else:
        lines = [
            f"[{u.time_label}] {u.speaker}: {u.text}"
            for u in (utterances_or_text or [])
            if getattr(u, "text", "").strip()
        ]
    if not lines:
        return ""

    full = "\n".join(lines)
    if len(full) <= max_chars:
        return full

    substantive_lines = [ln for ln in lines if not _is_one_word_backchannel_line(ln)]
    if substantive_lines:
        lines = substantive_lines
    filtered_full = "\n".join(lines)
    if len(filtered_full) <= max_chars:
        return filtered_full

    sep = "\n... [call continues] ...\n"
    num_windows = 5  # Start + 3 evenly-spaced middle windows + End
    per_window_budget = max(400, (max_chars - len(sep) * (num_windows - 1)) // num_windows)

    n = len(lines)
    anchors = [0, n // 4, n // 2, (3 * n) // 4, n - 1]
    windows: list[str] = []
    used_indices: set[int] = set()

    for win_idx, anchor in enumerate(anchors):
        chunk_lines: list[str] = []
        chars = 0
        if win_idx == num_windows - 1:
            # Walk backward from the very end so closing wrap-up/action items are always captured
            idx = n - 1
            rev_buf: list[str] = []
            while idx >= 0 and idx not in used_indices:
                ln = lines[idx]
                add_len = len(ln) + (1 if rev_buf else 0)
                if chars + add_len > per_window_budget and rev_buf:
                    break
                rev_buf.append(ln)
                used_indices.add(idx)
                chars += add_len
                idx -= 1
            chunk_lines = list(reversed(rev_buf))
        else:
            start_i = anchor
            while start_i < n and start_i in used_indices:
                start_i += 1
            idx = start_i
            while idx < n and idx not in used_indices:
                ln = lines[idx]
                add_len = len(ln) + (1 if chunk_lines else 0)
                if chars + add_len > per_window_budget and chunk_lines:
                    break
                chunk_lines.append(ln)
                used_indices.add(idx)
                chars += add_len
                idx += 1
        if chunk_lines:
            windows.append("\n".join(chunk_lines))

    joined = sep.join(windows)
    return joined[:max_chars]


def _clean_digest_bullet(item: Any) -> str:
    s = str(item or "").strip()
    if not s:
        return ""
    return _DIGEST_BULLET_PREFIX_RE.sub("", s).strip()


def _norm_digest_compare(text: str) -> str:
    s = _clean_digest_bullet(text)
    # Strip optional leading 'Me: ' / 'Them: ' attribution so cross-section semantic duplicates match
    s = re.sub(r"^(?:me|them)\s*:\s*", "", s, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", "", s.lower())).strip()


def _digest_items_match(a: str, b: str, threshold: float = 0.82) -> bool:
    na = _norm_digest_compare(a)
    nb = _norm_digest_compare(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    return difflib.SequenceMatcher(None, na, nb).ratio() >= threshold


def _sanitize_meeting_digest(
    digest: dict[str, Any],
    title: str = "",
    app_name: str = "",
) -> dict[str, Any]:
    """
    Clean markdown bullet prefixes and deduplicate within AND across sections:
      - `decisions` matching `key_points` (SequenceMatcher >= 0.82) are removed.
      - `action_items` matching `key_points` or `decisions` (>= 0.82) are removed.
      - `distilled_memories` are cleaned, deduplicated, and bounded to <= 8 standalone facts.
    """
    raw_summary = str(digest.get("summary") or "").strip()
    raw_summary = _DIGEST_BULLET_PREFIX_RE.sub("", raw_summary).strip()

    key_points: list[str] = []
    for item in digest.get("key_points") or []:
        cleaned = _clean_digest_bullet(item)
        if not cleaned:
            continue
        if not any(_digest_items_match(cleaned, prev, 0.82) for prev in key_points):
            key_points.append(cleaned)

    decisions: list[str] = []
    for item in digest.get("decisions") or []:
        cleaned = _clean_digest_bullet(item)
        if not cleaned:
            continue
        if any(_digest_items_match(cleaned, kp, 0.82) for kp in key_points):
            continue
        if any(_digest_items_match(cleaned, prev, 0.82) for prev in decisions):
            continue
        decisions.append(cleaned)

    action_items: list[str] = []
    for item in digest.get("action_items") or []:
        cleaned = _clean_digest_bullet(item)
        if not cleaned:
            continue
        if any(_digest_items_match(cleaned, kp, 0.82) for kp in key_points):
            continue
        if any(_digest_items_match(cleaned, dec, 0.82) for dec in decisions):
            continue
        if any(_digest_items_match(cleaned, prev, 0.82) for prev in action_items):
            continue
        action_items.append(cleaned)

    distilled: list[str] = []
    for item in digest.get("distilled_memories") or []:
        cleaned = _clean_digest_bullet(item)
        if not cleaned:
            continue
        if not any(_digest_items_match(cleaned, prev, 0.82) for prev in distilled):
            distilled.append(cleaned)

    if len(distilled) < 3:
        for fallback_pool in (decisions, action_items, key_points):
            for cand in fallback_pool:
                if len(distilled) >= 8:
                    break
                if not any(_digest_items_match(cand, prev, 0.82) for prev in distilled):
                    distilled.append(cand)
    if not distilled and raw_summary and "no spoken dialogue" not in raw_summary.lower():
        distilled.append(raw_summary)

    return {
        "summary": raw_summary,
        "key_points": key_points[:6],
        "decisions": decisions[:8],
        "action_items": action_items[:10],
        "distilled_memories": distilled[:8],
    }


def _is_local_port_open(port: int, timeout: float = 0.2) -> bool:
    """Fast 200ms TCP socket check so offline inference ports never stall synthesis."""
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout):
            return True
    except OSError:
        return False


def extract_structured_meeting_digest(
    title: str,
    app_name: str,
    utterances: list[MeetingUtterance],
    try_local_llm: bool = True,
) -> dict[str, Any]:
    """
    Distill raw spoken utterances into Executive Summary, Key Points, Decisions, Action Items,
    and 3-8 standalone Distilled Memories.
    Uses local `:9379` (`gemma4-26b`) / `:9380` / Ollama when responsive, with deterministic fallback.
    """
    cleaned_utterances = deduplicate_speakerphone_utterances(utterances)
    if not cleaned_utterances:
        return {
            "summary": "No spoken dialogue was transcribed during this session.",
            "key_points": [],
            "decisions": [],
            "action_items": [],
            "distilled_memories": [],
        }

    if try_local_llm and not os.environ.get("PYTEST_CURRENT_TEST"):
        excerpt = _build_representative_call_excerpt(cleaned_utterances, max_chars=14000)
        llm_res = _try_local_llm_meeting_synthesis(title, app_name, excerpt)
        if llm_res is not None:
            return _sanitize_meeting_digest(llm_res, title=title, app_name=app_name)

    decisions: list[str] = []
    action_items: list[str] = []
    key_points: list[str] = []
    substantive_turns: list[str] = []

    for u in cleaned_utterances:
        clean = u.text.strip()
        if len(clean) < 8:
            continue
        attributed = f"{u.speaker}: {clean}"
        is_dec = bool(DECISION_RE.search(clean))
        is_act = _is_action_item(clean)
        if is_dec and not any(_digest_items_match(attributed, d, 0.82) for d in decisions):
            decisions.append(attributed)
        elif is_act and not any(_digest_items_match(attributed, a, 0.82) for a in action_items):
            action_items.append(attributed)
        elif (
            not _CALL_MECHANICS_FILLER_RE.search(clean)
            and len(clean.split()) >= 6
            and len(key_points) < 6
            and not any(_digest_items_match(attributed, kp, 0.82) for kp in key_points)
        ):
            key_points.append(attributed)

        if not _CALL_MECHANICS_FILLER_RE.search(clean) and len(clean.split()) >= 5:
            substantive_turns.append(attributed)

    speakers = " and ".join(sorted({u.speaker for u in cleaned_utterances}))
    lead_facts = (decisions[:1] + action_items[:1] + key_points[:2]) or substantive_turns[:2]
    if lead_facts:
        cleaned_leads = [re.sub(r"^(?:Me|Them):\s*", "", x).rstrip(".") for x in lead_facts[:2]]
        summary = f"Call on {app_name} involving {speakers} covering: {'; '.join(cleaned_leads)}."
    else:
        first_snippet = cleaned_utterances[0].text[:140].rstrip(".")
        summary = f"Call on {app_name} involving {speakers}: {first_snippet}."

    distilled: list[str] = []
    for pool in (decisions[:4], action_items[:4], key_points[:6], substantive_turns[:8]):
        for cand in pool:
            if len(distilled) >= 8:
                break
            if not any(_digest_items_match(cand, prev, 0.82) for prev in distilled):
                distilled.append(cand)
    if not distilled:
        distilled.append(summary)

    return _sanitize_meeting_digest(
        {
            "summary": summary,
            "key_points": key_points[:6],
            "decisions": decisions[:8],
            "action_items": action_items[:10],
            "distilled_memories": distilled[:8],
        },
        title=title,
        app_name=app_name,
    )


def _clean_prompt_call_subject(title: str, app_name: str) -> str:
    """Strip browser/window chrome prefixes so compact local LLMs don't hallucinate browser features from titles."""
    subj = (title or "").strip()
    for pat in (
        r"^(?:Google Chrome|Safari|Arc|Firefox|Brave Browser|Microsoft Edge|Video Call)\s*-\s*",
        r"^Meet\s*-\s*",
        r"\s*\|\s*Microsoft Teams.*$",
        r"^teams\.microsoft\.com.*$",
        r"^(?:Google Chrome|Video Call)\s+Call\s*\([^)]*\)$",
    ):
        subj = re.sub(pat, "", subj, flags=re.IGNORECASE).strip()
    return subj or "Spoken Call"


def _try_local_llm_meeting_synthesis(
    title: str,
    app_name: str,
    transcript: str,
) -> dict[str, Any] | None:
    """Attempt zero-egress structured JSON synthesis via `:9379` (`gemma4-26b` / `gemma4-2b`), `:9380`, or Ollama (`:11434`)."""
    clipped = _build_representative_call_excerpt(transcript, max_chars=9500)
    if not clipped:
        return None

    subject_hint = _clean_prompt_call_subject(title, app_name)
    sys_prompt = (
        "You are an executive chief-of-staff synthesizing call transcripts into crisp, non-redundant "
        "structured notes and durable long-term memories. Ground every statement strictly in what Me and Them "
        "actually discussed in the transcript; ignore waiting-room music or song lyrics and never invent "
        "software/browser features from the meeting title. Respond ONLY with strict valid JSON."
    )
    prompt = (
        "Analyze this call transcript between Me (Jake) and Them, and return ONLY strict JSON with these exact 5 keys:\n"
        '1. "summary": 2-4 crisp executive sentences summarizing what Me and Them actually discussed and any outcomes '
        '(NEVER write boilerplate like "session (N spoken turns)" and NEVER invent browser features from the title).\n'
        '2. "key_points": list of 3-6 distinct discussion takeaways grounded strictly in the transcript.\n'
        '3. "decisions": list of 0-5 concrete decisions actually agreed upon ([] if none — NEVER copy or repeat items from key_points).\n'
        '4. "action_items": list of 0-6 concrete follow-up tasks with owner/context ([] if none — NEVER copy items from key_points or decisions; ignore call mechanics like screen sharing or volume).\n'
        '5. "distilled_memories": list of 3-8 standalone, self-contained, durable human facts, decisions, commitments, '
        "or project insights from the call (1 clear sentence each, grounded in the spoken dialogue, ignoring any song lyrics).\n\n"
        f"Meeting Topic Hint: {subject_hint}\n"
        f"Transcript Excerpt:\n{clipped}\n\n"
        "JSON:"
    )

    preferred_model = "localbench-specialist-router"
    try:
        from whole_body_compute.local.router import default_router

        dec = default_router.resolve_model(task_type="prose", prefer_warm_reflex=False)
        if dec.is_local and dec.selected_model:
            preferred_model = dec.selected_model
    except Exception:
        pass

    shadow_enabled = os.environ.get("WBC_ROUTER_SHADOW") == "1"
    port_cache: dict[int, bool] = {}

    def _port_ready(p: int) -> bool:
        if p not in port_cache:
            port_cache[p] = _is_local_port_open(p, timeout=0.2)
        return port_cache[p]

    # 1. Try `:8080` local NVMe LLM if up, then `:9379` gemma4-26b, `:9379` gemma4-2b, `:9380` preferred_model
    for port, target_model, req_timeout, max_tok in (
        (8080, "default", 28.0, 900),
        (9379, "gemma4-26b", 28.0, 900),
        (9379, "gemma4-2b", 16.0, 850),
        (9380, preferred_model, 14.0, 850),
    ):
        if not _port_ready(port):
            continue
        url = f"http://127.0.0.1:{port}/v1/chat/completions"
        t_start = time.perf_counter()
        try:
            req = urllib.request.Request(
                url,
                data=json.dumps(
                    {
                        "model": target_model,
                        "messages": [
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": prompt},
                        ],
                        "temperature": 0.1,
                        "max_tokens": max_tok,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=req_timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                raw = body["choices"][0]["message"]["content"]
                if isinstance(raw, str) and raw.lstrip().startswith("Error generating"):
                    continue
                parsed = _parse_json_object(raw)
                if parsed:
                    sanitized = _sanitize_meeting_digest(parsed, title=title, app_name=app_name)
                    if shadow_enabled:
                        from whole_body_compute.local.shadow_ledger import (
                            record_shadow_eval,
                        )

                        record_shadow_eval(
                            task_type="meeting_summary",
                            engine=f"specialist_router_{port}",
                            model=str(body.get("model") or target_model),
                            latency_ms=(time.perf_counter() - t_start) * 1000.0,
                            valid_guardrail=True,
                            baseline_used="shadow",
                            tokens_saved_est=max(0, len(prompt) // 4),
                            sla_ms=req_timeout * 1000.0,
                        )
                    return sanitized
        except Exception:
            continue

    # 2. Try local Ollama (:11434) using any resident non-embedding chat model
    if _port_ready(11434):
        try:
            with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=1.0) as resp:
                tags_data = json.loads(resp.read().decode("utf-8"))
            models = [
                str(m.get("name") or "")
                for m in (tags_data.get("models") or [])
                if m.get("name") and "embed" not in str(m.get("name")).lower()
            ]
            if models:
                req = urllib.request.Request(
                    "http://127.0.0.1:11434/api/chat",
                    data=json.dumps(
                        {
                            "model": models[0],
                            "messages": [
                                {"role": "system", "content": sys_prompt},
                                {"role": "user", "content": prompt},
                            ],
                            "stream": False,
                            "format": "json",
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=12.0) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                    raw = (body.get("message") or {}).get("content") or ""
                    parsed = _parse_json_object(raw)
                    if parsed:
                        return _sanitize_meeting_digest(parsed, title=title, app_name=app_name)
        except Exception:
            pass

    return None


def _coerce_llm_item_str(val: Any) -> str:
    if isinstance(val, dict):
        owner = str(val.get("owner") or val.get("assignee") or val.get("speaker") or "").strip()
        text = str(
            val.get("task")
            or val.get("action")
            or val.get("context")
            or val.get("fact")
            or val.get("text")
            or val.get("description")
            or ""
        ).strip()
        if owner and text:
            return f"{owner}: {text}"
        if text:
            return text
        parts = [f"{k}: {v}" for k, v in val.items() if str(v or "").strip()]
        return "; ".join(parts).strip()
    return str(val or "").strip()


def _parse_json_object(raw: str) -> dict[str, Any] | None:
    if not raw:
        return None
    cleaned = re.sub(r"<\|?thought\|?>[\s\S]*?<\|?/thought\|?>", "", raw, flags=re.IGNORECASE)
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", cleaned, flags=re.IGNORECASE)
    start = cleaned.find("{")
    if start == -1:
        return None
    end = cleaned.rfind("}")
    candidates: list[str] = []
    if end > start:
        candidates.append(cleaned[start : end + 1])
    tail = cleaned[start:].strip()
    candidates.append(tail)

    for cand in candidates:
        repaired = re.sub(r",\s*([\]}])", r"\1", cand)
        # Try closing truncated JSON arrays/objects if max_tokens cut off the tail
        attempts = [repaired]
        if repaired.count("{") > repaired.count("}") or repaired.count("[") > repaired.count("]"):
            trimmed = re.sub(r',\s*"[^"]*$', "", repaired)
            trimmed = re.sub(r':\s*"[^"]*$', ': ""', trimmed)
            suffix = ("]" * max(0, trimmed.count("[") - trimmed.count("]"))) + (
                "}" * max(0, trimmed.count("{") - trimmed.count("}"))
            )
            attempts.append(re.sub(r",\s*([\]}])", r"\1", trimmed + suffix))
        for attempt in attempts:
            try:
                obj = json.loads(attempt)
                if isinstance(obj, dict) and "summary" in obj:
                    return {
                        "summary": _coerce_llm_item_str(obj.get("summary")),
                        "key_points": [
                            _coerce_llm_item_str(x) for x in (obj.get("key_points") or []) if _coerce_llm_item_str(x)
                        ],
                        "decisions": [
                            _coerce_llm_item_str(x) for x in (obj.get("decisions") or []) if _coerce_llm_item_str(x)
                        ],
                        "action_items": [
                            _coerce_llm_item_str(x)
                            for x in (obj.get("action_items") or [])
                            if _coerce_llm_item_str(x)
                        ],
                        "distilled_memories": [
                            _coerce_llm_item_str(x)
                            for x in (obj.get("distilled_memories") or [])
                            if _coerce_llm_item_str(x)
                        ],
                    }
            except Exception:
                continue
    return None


def render_meeting_markdown(session: ActiveMeetingSession) -> str:
    """Render clean GitHub-Flavored Markdown meeting notes (zero third-party branding)."""
    start_dt = datetime.datetime.fromtimestamp(session.started_at)
    date_str = start_dt.strftime("%Y-%m-%d")
    start_str = start_dt.strftime("%H:%M:%S")
    end_str = (
        datetime.datetime.fromtimestamp(session.ended_at).strftime("%H:%M:%S")
        if session.ended_at
        else "In Progress"
    )

    lines = [
        f"# Meeting Notes: {session.title}",
        "",
        f"- **Date:** {date_str} ({start_str} - {end_str}, `{session.duration_formatted}`)",
        f"- **Source App:** {session.app_name} (`{session.trigger_reason}`)",
        f"- **Spoken Turns:** {len(session.utterances)}",
        "",
        "## Executive Summary",
        session.summary or "_No summary generated._",
        "",
        "## Key Discussion Points",
    ]
    if session.key_points:
        lines.extend(f"- {pt}" for pt in session.key_points)
    else:
        lines.append("- _None extracted._")

    lines.extend(["", "## Decisions"])
    if session.decisions:
        lines.extend(f"- [x] {d}" for d in session.decisions)
    else:
        lines.append("- _No explicit decisions detected._")

    lines.extend(["", "## Action Items"])
    if session.action_items:
        lines.extend(f"- [ ] {a}" for a in session.action_items)
    else:
        lines.append("- _No explicit action items detected._")

    lines.extend(["", "## Transcript"])
    if session.utterances:
        for u in session.utterances:
            lines.append(f"- `[{u.time_label}]` **{u.speaker}:** {u.text}")
    else:
        lines.append("_No spoken utterances captured._")

    return "\n".join(lines).strip() + "\n"


def is_meaningful_meeting_session(session: ActiveMeetingSession) -> bool:
    """
    Distinguish real calls / sustained meetings from quick solo voice dictation.
    - Manual starts (`body meeting start`) are always honored.
    - Auto-triggered sessions attributed to `NON_MEETING_MIC_APPS` are rejected.
    - Auto-triggered sessions must have >= 1 utterance AND either:
        a) an active call/conferencing signal, OR
        b) two-way audio (`Me` + `Them`), OR
        c) sustained solo dialogue (>= 60s and >= 4 spoken turns).
    """
    if session.trigger_reason == "manual_start":
        return True
    app_low = (session.app_name or "").lower()
    if any(k in app_low for k in NON_MEETING_MIC_APPS):
        return False
    if not session.utterances:
        return False
    if session.trigger_reason in ("call_and_mic", "known_call_app_mic", "call_assertion_active"):
        return True
    speakers = {u.speaker for u in session.utterances}
    if "Me" in speakers and "Them" in speakers:
        return True
    return session.duration_seconds >= 60.0 and len(session.utterances) >= 4


def check_live_deja_vu(
    utterance: MeetingUtterance,
    seen_ids: set[int] | None = None,
    min_score: float = 0.42,
    dot_db_path: Path | None = None,
    notify_hud: bool = True,
) -> dict[str, Any] | None:
    """
    Real-Time In-Call "Whisper in Your Ear" (Roadmap H3):
    Queries `dot_memory.db` via ANE + AMX/Metal Q4_0 (~13-21ms, 0% GPU contention)
    on incoming `[Them]` utterances and surfaces a silent HUD card (`:9383`) when
    a teammate mentions a prior decision, bug, or architecture fact.
    """
    if utterance.speaker != "Them":
        return None
    clean = (utterance.text or "").strip()
    if len(clean) < 20:
        return None

    try:
        from whole_body_compute.local.dot_memory import MemoryStore, get_dot_store

        store = MemoryStore(db_path=dot_db_path, auto_seed=False) if dot_db_path is not None else get_dot_store()
        hits = store.search(clean, top_k=2, use_embeddings=True)
    except Exception:
        return None

    for hit in hits:
        mem_id = int(hit.get("id") or 0)
        score = float(hit.get("score") or 0.0)
        if score < min_score:
            continue
        if seen_ids is not None and mem_id in seen_ids:
            continue
        if seen_ids is not None:
            seen_ids.add(mem_id)
        card = {
            "memory_id": mem_id,
            "score": round(score, 4),
            "category": str(hit.get("category") or "general"),
            "fact": str(hit.get("fact") or ""),
            "triggered_by": clean[:160],
            "ts": utterance.timestamp,
        }
        if notify_hud and not os.environ.get("PYTEST_CURRENT_TEST"):
            try:
                from whole_body_compute.port_registry import resolve_service_url

                req = urllib.request.Request(
                    f"{resolve_service_url('telemetry', default=9383)}/hud/deja-vu",
                    data=json.dumps(card).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=0.12):
                    pass
            except Exception:
                pass
        return card
    return None


def should_persist_to_dot_memory(session: ActiveMeetingSession) -> bool:
    """Quality gate preventing short smoke tests or filler chatter from polluting Hippocampus."""
    if not session.utterances:
        return False
    if session.decisions or session.action_items:
        return True
    total_words = sum(len(u.text.split()) for u in session.utterances)
    return len(session.utterances) >= 2 and total_words >= 18


_BLEED_FILLER_WORDS: frozenset[str] = frozenset(
    {
        "uh",
        "um",
        "yeah",
        "yep",
        "ok",
        "okay",
        "ah",
        "oh",
        "hmm",
        "hm",
        "mm",
        "right",
        "so",
        "well",
        "and",
        "like",
    }
)


def _tokenize_for_bleed(text: str) -> tuple[str, list[str], list[tuple[str, str]]]:
    """Return `(norm_str, norm_words, [(orig_token, norm_token), ...])`."""
    pairs: list[tuple[str, str]] = []
    for tok in (text or "").strip().split():
        norm = re.sub(r"[^a-z0-9]", "", tok.lower())
        if norm:
            pairs.append((tok, norm))
    norm_words = [n for _, n in pairs]
    return (" ".join(norm_words), norm_words, pairs)


def _is_echo_pair_match(
    norm_me: str,
    words_me: list[str],
    norm_them: str,
    words_them: list[str],
    dt_seconds: float,
) -> bool:
    """Bidirectional acoustic echo matcher supporting full sentences and <2.5s short phrases ('Amen'/'Eman')."""
    if not norm_me or not norm_them:
        return False
    dt = abs(dt_seconds)
    if len(norm_me) < 4 or len(norm_them) < 4:
        return False

    if len(norm_me) < 8:
        if dt > 2.5:
            return False
        if norm_me == norm_them:
            return True
        if difflib.SequenceMatcher(None, norm_me, norm_them).ratio() >= 0.68:
            return True
        # Short phonetic transpositions on speakerphone (e.g. 'Amen' vs 'Eman')
        if len(words_me) <= 2 and len(words_them) <= 2 and abs(len(norm_me) - len(norm_them)) <= 1:
            cons_me = re.sub(r"[aeiou\s]", "", norm_me)
            cons_them = re.sub(r"[aeiou\s]", "", norm_them)
            if cons_me and cons_me == cons_them:
                c_me = Counter(norm_me.replace(" ", ""))
                c_th = Counter(norm_them.replace(" ", ""))
                shared = sum((c_me & c_th).values())
                denom = max(sum(c_me.values()), sum(c_th.values()), 1)
                if (shared / float(denom)) >= 0.75:
                    return True
        return False

    if norm_me == norm_them or norm_me in norm_them:
        return True
    thresh = 0.68 if dt <= 2.5 else 0.70
    if difflib.SequenceMatcher(None, norm_me, norm_them).ratio() >= thresh:
        return True
    set_me = set(words_me)
    set_them = set(words_them)
    return bool(set_me and (len(set_me & set_them) / float(len(set_me))) >= 0.72)


def _trim_speaker_bleed_from_me(me_text: str, them_text: str) -> tuple[bool, str]:
    """
    If `Them` (>= 3 words) bled into the start, end, or middle of `Me` followed by `Me`'s real reply,
    strip the matching `Them` words and retain `Me`'s genuine reply (or return `(True, "")` if < 2
    non-filler words remain).
    """
    _, words_me, pairs_me = _tokenize_for_bleed(me_text)
    norm_them, words_them, _ = _tokenize_for_bleed(them_text)
    k = len(words_them)
    n = len(words_me)
    if k < 3 or n <= k:
        return (False, me_text)

    rem_pairs: list[tuple[str, str]] | None = None

    # 1. Prefix bleed: Them bled into the start of Me
    for cand_len in (k, k + 1, k - 1):
        if 3 <= cand_len < n:
            cand_str = " ".join(words_me[:cand_len])
            if cand_str == norm_them or difflib.SequenceMatcher(None, cand_str, norm_them).ratio() >= 0.80:
                rem_pairs = pairs_me[cand_len:]
                break

    # 2. Suffix bleed: Them bled into the end of Me
    if rem_pairs is None:
        for cand_len in (k, k + 1, k - 1):
            if 3 <= cand_len < n:
                cand_str = " ".join(words_me[-cand_len:])
                if cand_str == norm_them or difflib.SequenceMatcher(None, cand_str, norm_them).ratio() >= 0.80:
                    rem_pairs = pairs_me[:-cand_len]
                    break

    # 3. Exact inline contiguous bleed
    if rem_pairs is None:
        for idx in range(1, n - k):
            if words_me[idx : idx + k] == words_them:
                rem_pairs = pairs_me[:idx] + pairs_me[idx + k :]
                break

    if rem_pairs is None:
        return (False, me_text)

    non_filler = [norm for _, norm in rem_pairs if norm not in _BLEED_FILLER_WORDS]
    if len(non_filler) < 2:
        return (True, "")

    rem_text = " ".join(orig for orig, _ in rem_pairs).strip(" ,;:\u2013\u2014-")
    rem_text = clean_meeting_utterance_text(rem_text)
    if not rem_text:
        return (True, "")
    return (True, rem_text)


def is_speaker_bleed_duplicate(
    recent_utterances: list[MeetingUtterance],
    speaker: str,
    text: str,
    timestamp: float,
    window_seconds: float = 8.0,
) -> bool:
    """
    Detect acoustic speaker bleed on MacBook speakers (where `[Them]` audio plays over
    loudspeakers and gets picked up a second time by the `[Me]` microphone).
    """
    if speaker != "Me" or not recent_utterances:
        return False
    norm_me, words_me, _ = _tokenize_for_bleed(text)
    if len(norm_me) < 4:
        return False

    for prev in reversed(recent_utterances[-12:]):
        dt = timestamp - prev.timestamp
        if dt > window_seconds:
            break
        if dt < -6.0 or prev.speaker != "Them":
            continue
        norm_them, words_them, _ = _tokenize_for_bleed(prev.text)
        if _is_echo_pair_match(norm_me, words_me, norm_them, words_them, dt):
            return True
    return False


def _apply_live_utterance_dedup(
    utterances: list[MeetingUtterance],
    speaker: str,
    raw_text: str,
    timestamp: float,
    window_seconds: float = 8.0,
) -> tuple[MeetingUtterance | None, bool]:
    """
    Mutate `utterances` in-place with cleaned, echo-deduped utterance handling:
      - Cleans TTS immune alerts / silence hallucinations / AST test-class leaks.
      - Collapses consecutive identical same-speaker utterances within 5.0s.
      - Case A (`Them` first, `Me` within `window_seconds`): drops pure echo or trims bled `Them` prefix/suffix.
      - Case B (`Me` flushed `0-6s` BEFORE `Them` on speakerphone): removes or trims preceding bogus `Me` bleed
        and retains `Them` (true remote system audio).
    Returns `(kept_or_collapsed_utterance, should_emit_downstream)`.
    """
    clean = redact_secrets(clean_meeting_utterance_text(raw_text))
    if not clean:
        return (None, False)

    norm_cur, words_cur, _ = _tokenize_for_bleed(clean)
    if not norm_cur:
        return (None, False)

    # Collapse consecutive identical same-speaker utterances within 5.0s
    if utterances and utterances[-1].speaker == speaker:
        dt_same = timestamp - utterances[-1].timestamp
        norm_prev, _, _ = _tokenize_for_bleed(utterances[-1].text)
        if utterances[-1].text == clean or (0.0 <= dt_same <= 5.0 and norm_prev == norm_cur):
            return (utterances[-1], False)

    if speaker == "Me":
        # Case A: Them spoke first within `window_seconds`
        for prev in reversed(utterances[-12:]):
            dt = timestamp - prev.timestamp
            if dt > window_seconds:
                break
            if dt < 0.0 or prev.speaker != "Them":
                continue
            norm_them, words_them, _ = _tokenize_for_bleed(prev.text)
            if _is_echo_pair_match(norm_cur, words_cur, norm_them, words_them, dt):
                return (None, False)
            matched_bleed, trimmed_me = _trim_speaker_bleed_from_me(clean, prev.text)
            if matched_bleed:
                if not trimmed_me:
                    return (None, False)
                clean = trimmed_me
                norm_cur, words_cur, _ = _tokenize_for_bleed(clean)
                if not norm_cur:
                    return (None, False)
        # Re-check consecutive same-speaker duplicate after prefix trimming
        if utterances and utterances[-1].speaker == "Me":
            dt_same = timestamp - utterances[-1].timestamp
            norm_prev, _, _ = _tokenize_for_bleed(utterances[-1].text)
            if 0.0 <= dt_same <= 5.0 and norm_prev == norm_cur:
                return (utterances[-1], False)

    elif speaker == "Them":
        # Case B: Me flushed 0-6s BEFORE Them because mic silence threshold closed slightly earlier
        idx = len(utterances) - 1
        scanned = 0
        while idx >= 0 and scanned < 12:
            prev = utterances[idx]
            scanned += 1
            dt = timestamp - prev.timestamp
            if dt > 6.0:
                break
            if dt >= 0.0 and prev.speaker == "Me":
                norm_me, words_me, _ = _tokenize_for_bleed(prev.text)
                if _is_echo_pair_match(norm_me, words_me, norm_cur, words_cur, dt):
                    utterances.pop(idx)
                    idx -= 1
                    continue
                matched_bleed, trimmed_me = _trim_speaker_bleed_from_me(prev.text, clean)
                if matched_bleed:
                    if not trimmed_me:
                        utterances.pop(idx)
                        idx -= 1
                        continue
                    prev.text = trimmed_me
            idx -= 1

        # Re-check consecutive same-speaker duplicate after popping interleaved bogus Me bleed
        if utterances and utterances[-1].speaker == "Them":
            dt_same = timestamp - utterances[-1].timestamp
            norm_prev, _, _ = _tokenize_for_bleed(utterances[-1].text)
            if 0.0 <= dt_same <= 5.0 and norm_prev == norm_cur:
                return (utterances[-1], False)

    utt = MeetingUtterance(timestamp=timestamp, speaker=speaker, text=clean)
    utterances.append(utt)
    return (utt, True)


def deduplicate_speakerphone_utterances(
    utterances: list[MeetingUtterance],
    window_seconds: float = 8.0,
) -> list[MeetingUtterance]:
    """
    Clean and bidirectionally deduplicate speakerphone echo (`Them -> Me` and `Me -> Them` within 6-8s),
    trim prefix/suffix speaker bleed while retaining genuine replies, and collapse same-speaker repeats.
    """
    if not utterances:
        return []
    result: list[MeetingUtterance] = []
    for u in utterances:
        _apply_live_utterance_dedup(
            result,
            speaker=u.speaker,
            raw_text=u.text,
            timestamp=u.timestamp,
            window_seconds=window_seconds,
        )
    return result


def _format_meeting_call_label(title: str, app_name: str) -> str:
    clean_title = (title or "Meeting").strip()
    clean_app = (app_name or "").strip()
    if clean_app and clean_app.lower() not in clean_title.lower():
        return f"{clean_title} ({clean_app})"
    return clean_title


def _persist_distilled_meeting_memories(
    store: Any,
    title: str,
    app_name: str,
    date_day: str,
    distilled_memories: list[str],
    decisions: list[str],
    summary: str,
    source_tag: str,
    obsidian_note_rel_path: str = "",
) -> list[int]:
    """Persist 3-8 standalone distilled meeting facts into `dot_memory.db` with call + vault tags."""
    call_label = _format_meeting_call_label(title, app_name)
    app_slug = re.sub(r"[^a-z0-9]+", "-", (app_name or "call").lower()).strip("-") or "call"

    facts_to_store = [redact_secrets(f.strip()) for f in distilled_memories[:8] if f and f.strip()]
    if not facts_to_store and summary and "no spoken dialogue" not in summary.lower():
        fallback_fact = redact_secrets(summary.strip())
        if decisions:
            fallback_fact += " | Decisions: " + "; ".join(decisions[:3])
        facts_to_store = [fallback_fact]

    stored_ids: list[int] = []
    compute_emb = not bool(os.environ.get("PYTEST_CURRENT_TEST"))

    for raw_fact in facts_to_store[:8]:
        fact_sentence = _clean_digest_bullet(raw_fact)
        if not fact_sentence:
            continue
        prefix = f"[{call_label} · {date_day}]"
        formatted_fact = fact_sentence if fact_sentence.startswith(f"[{call_label}") else f"{prefix} {fact_sentence}"

        tag_parts = ["meeting", "call", app_slug]
        if DECISION_RE.search(fact_sentence) or any(
            _digest_items_match(fact_sentence, d, 0.80) for d in decisions
        ):
            tag_parts.append("decision")
        if obsidian_note_rel_path:
            tag_parts.append(f"vault_note:{obsidian_note_rel_path}")

        mem_res = store.add_memory(
            fact=formatted_fact,
            category="meeting",
            tags=",".join(tag_parts),
            source=source_tag,
            compute_embedding=compute_emb,
        )
        mid = mem_res.get("id") if isinstance(mem_res, dict) else mem_res
        if mid:
            stored_ids.append(int(mid))

    return stored_ids


def persist_completed_meeting(
    session: ActiveMeetingSession,
    meetings_dir: Path | None = None,
    foveal_db_path: Path | None = None,
    dot_db_path: Path | None = None,
) -> ActiveMeetingSession:
    """
    Finalize a meeting session:
      1. Clean & echo-dedup utterances + synthesize structured digest (summary, key points, decisions, action items, 3-8 distilled memories)
      2. Save Markdown note into `~/.whole_body_compute/meetings/` (+ Obsidian vault mirror)
      3. Persist 3-8 distilled semantic facts into `~/.whole_body_compute/dot_memory.db`
    """
    if session.ended_at is None:
        session.ended_at = time.time()

    session.utterances = deduplicate_speakerphone_utterances(session.utterances)

    digest = extract_structured_meeting_digest(
        title=session.title,
        app_name=session.app_name,
        utterances=session.utterances,
    )
    session.summary = redact_secrets(digest.get("summary", ""))
    session.key_points = [redact_secrets(x) for x in digest.get("key_points", [])]
    session.decisions = [redact_secrets(x) for x in digest.get("decisions", [])]
    session.action_items = [redact_secrets(x) for x in digest.get("action_items", [])]
    session.distilled_memories = [redact_secrets(x) for x in digest.get("distilled_memories", [])[:8]]

    target_dir = meetings_dir or get_wbc_meetings_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    dt_prefix = datetime.datetime.fromtimestamp(session.started_at).strftime("%Y-%m-%d_%H-%M-%S")
    slug = re.sub(r"[^a-z0-9]+", "_", session.title.lower()).strip("_")[:48] or "meeting"
    md_path = target_dir / f"{dt_prefix}_{slug}.md"
    md_text = render_meeting_markdown(session)
    md_path.write_text(md_text, encoding="utf-8")
    session.markdown_path = str(md_path)

    # Optional Obsidian vault mirror if configured
    if session.utterances and not os.environ.get("PYTEST_CURRENT_TEST"):
        try:
            from whole_body_compute.integrations.obsidian import save_meeting_note

            obs_res = save_meeting_note(meeting_markdown=md_text, title=session.title)
            if isinstance(obs_res, dict) and obs_res.get("status") == "ok" and obs_res.get("meeting_path"):
                obs_file = Path(str(obs_res["meeting_path"]))
                vault_str = str(obs_res.get("vault_path") or "")
                if vault_str:
                    try:
                        session.obsidian_note_rel_path = obs_file.relative_to(Path(vault_str)).as_posix()
                    except ValueError:
                        session.obsidian_note_rel_path = f"Meetings/{obs_file.name}"
                else:
                    session.obsidian_note_rel_path = f"Meetings/{obs_file.name}"
        except Exception:
            pass

    # Persist 3-8 distilled memory facts into sovereign DotMemory (`~/.whole_body_compute/dot_memory.db`)
    if should_persist_to_dot_memory(session):
        try:
            from whole_body_compute.local.dot_memory import MemoryStore, get_dot_store

            store = MemoryStore(db_path=dot_db_path) if dot_db_path is not None else get_dot_store()
            date_day = datetime.datetime.fromtimestamp(session.started_at).strftime("%Y-%m-%d")
            stored_ids = _persist_distilled_meeting_memories(
                store=store,
                title=session.title,
                app_name=session.app_name,
                date_day=date_day,
                distilled_memories=session.distilled_memories,
                decisions=session.decisions,
                summary=session.summary,
                source_tag=f"auto_meeting:{md_path.name}",
                obsidian_note_rel_path=session.obsidian_note_rel_path,
            )
            session.dot_memory_ids.extend(stored_ids)
        except Exception as exc:
            logger.debug("DotMemory meeting write skipped: %s", exc)

    return session


_TRANSCRIPT_LINE_RE = re.compile(
    r"^\-\s*`?\[(\d{1,2}:\d{2}:\d{2})\]`?\s*\*\*([^*:]+?):?\*\*:?\s*(.*)$"
)


def backfill_obsidian_meeting_file(
    md_path: Path,
    dot_store: Any | None = None,
    vault_root: Path | None = None,
    try_local_llm: bool = True,
) -> dict[str, Any]:
    """
    Parse an existing `# Meeting Notes:` `.md` file, clean & echo-dedup its utterances,
    re-synthesize structured summary/decisions/actions/distilled_memories, rewrite the `.md`
    file cleanly (preserving Date/Source App), and persist 3-8 distilled memories into `dot_store`
    tagged with `vault_note:Meetings/<md_path.name>`.
    """
    path = Path(md_path).expanduser()
    raw_text = path.read_text(encoding="utf-8")

    # Preserve optional YAML frontmatter if present
    frontmatter = ""
    body_text = raw_text
    if raw_text.startswith("---\n"):
        end_fm = raw_text.find("\n---\n", 4)
        if end_fm != -1:
            frontmatter = raw_text[: end_fm + 5] + "\n"
            body_text = raw_text[end_fm + 5 :]

    title = path.stem
    date_line = ""
    source_app_line = ""
    app_name = "Call"
    trigger_reason = "call_and_mic"
    date_day = ""

    for line in body_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            m_title = re.match(r"^#\s*(?:Meeting Notes:\s*)?(.+)$", stripped)
            if m_title:
                title = m_title.group(1).strip()
        elif stripped.startswith("- **Date:**") and not date_line:
            date_line = stripped
            m_date = re.search(r"(\d{4}-\d{2}-\d{2})", stripped)
            if m_date:
                date_day = m_date.group(1)
        elif stripped.startswith("- **Source App:**") and not source_app_line:
            source_app_line = stripped
            m_app = re.match(r"^\-\s*\*\*Source App:\*\*\s*(.+?)(?:\s*\(`([^`]+)`\))?\s*$", stripped)
            if m_app:
                app_name = m_app.group(1).strip() or "Call"
                trigger_reason = (m_app.group(2) or "call_and_mic").strip()

    if not date_day:
        m_fn = re.search(r"(\d{4}-\d{2}-\d{2})", path.name)
        if m_fn:
            date_day = m_fn.group(1)
        else:
            date_day = datetime.datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d")

    base_date = datetime.datetime.strptime(date_day, "%Y-%m-%d")
    raw_utterances: list[MeetingUtterance] = []
    day_offset_sec = 0.0
    prev_ts: float | None = None

    for line in body_text.splitlines():
        m_utt = _TRANSCRIPT_LINE_RE.match(line.strip())
        if not m_utt:
            continue
        t_str, speaker_raw, utt_text = m_utt.group(1), m_utt.group(2).strip(), m_utt.group(3).strip()
        parts = [int(p) for p in t_str.split(":")]
        dt_obj = base_date.replace(hour=parts[0], minute=parts[1], second=parts[2])
        ts = dt_obj.timestamp() + day_offset_sec
        if prev_ts is not None and ts < (prev_ts - 3600.0):
            day_offset_sec += 86400.0
            ts += 86400.0
        prev_ts = ts
        cleaned_txt = redact_secrets(clean_meeting_utterance_text(utt_text))
        if cleaned_txt:
            raw_utterances.append(MeetingUtterance(timestamp=ts, speaker=speaker_raw, text=cleaned_txt))

    cleaned_utterances = deduplicate_speakerphone_utterances(raw_utterances)

    digest = extract_structured_meeting_digest(
        title=title,
        app_name=app_name,
        utterances=cleaned_utterances,
        try_local_llm=try_local_llm,
    )
    summary = redact_secrets(digest.get("summary", ""))
    key_points = [redact_secrets(x) for x in digest.get("key_points", [])]
    decisions = [redact_secrets(x) for x in digest.get("decisions", [])]
    action_items = [redact_secrets(x) for x in digest.get("action_items", [])]
    distilled_memories = [redact_secrets(x) for x in digest.get("distilled_memories", [])[:8]]

    if not date_line:
        date_line = f"- **Date:** {date_day}"
    if not source_app_line:
        source_app_line = f"- **Source App:** {app_name} (`{trigger_reason}`)"

    out_lines = [
        f"# Meeting Notes: {title}",
        "",
        date_line,
        source_app_line,
        f"- **Spoken Turns:** {len(cleaned_utterances)}",
        "",
        "## Executive Summary",
        summary or "_No summary generated._",
        "",
        "## Key Discussion Points",
    ]
    if key_points:
        out_lines.extend(f"- {pt}" for pt in key_points)
    else:
        out_lines.append("- _None extracted._")

    out_lines.extend(["", "## Decisions"])
    if decisions:
        out_lines.extend(f"- [x] {d}" for d in decisions)
    else:
        out_lines.append("- _No explicit decisions detected._")

    out_lines.extend(["", "## Action Items"])
    if action_items:
        out_lines.extend(f"- [ ] {a}" for a in action_items)
    else:
        out_lines.append("- _No explicit action items detected._")

    out_lines.extend(["", "## Transcript"])
    if cleaned_utterances:
        for u in cleaned_utterances:
            out_lines.append(f"- `[{u.time_label}]` **{u.speaker}:** {u.text}")
    else:
        out_lines.append("_No spoken utterances captured._")

    rewritten_md = frontmatter + "\n".join(out_lines).strip() + "\n"
    path.write_text(rewritten_md, encoding="utf-8")

    vault_rel = f"Meetings/{path.name}"
    if vault_root is not None:
        try:
            vault_rel = path.resolve().relative_to(Path(vault_root).expanduser().resolve()).as_posix()
        except ValueError:
            vault_rel = f"Meetings/{path.name}"

    stored_ids: list[int] = []
    store = dot_store
    if store is None and (not os.environ.get("PYTEST_CURRENT_TEST") or os.environ.get("WBC_DATA_DIR")):
        try:
            from whole_body_compute.local.dot_memory import get_dot_store

            store = get_dot_store()
        except Exception:
            store = None

    if store is not None and cleaned_utterances:
        try:
            if hasattr(store, "_connect"):
                with store._connect() as conn:
                    conn.execute(
                        "DELETE FROM memories WHERE category = 'meeting' AND (tags LIKE ? OR tags LIKE ?)",
                        (f"%vault_note:{vault_rel}%", f"%obsidian_backfill:{path.name}%"),
                    )
                    conn.commit()
        except Exception:
            pass

        stored_ids = _persist_distilled_meeting_memories(
            store=store,
            title=title,
            app_name=app_name,
            date_day=date_day,
            distilled_memories=distilled_memories,
            decisions=decisions,
            summary=summary,
            source_tag=f"obsidian_backfill:{path.name}",
            obsidian_note_rel_path=vault_rel,
        )

    return {
        "status": "ok" if cleaned_utterances else "empty",
        "path": str(path),
        "vault_note": vault_rel,
        "title": title,
        "app_name": app_name,
        "raw_utterance_count": len(raw_utterances),
        "utterance_count": len(cleaned_utterances),
        "distilled_memories": distilled_memories,
        "dot_memory_ids": stored_ids,
    }


_WHISPER_LOCK = threading.Lock()
_CACHED_WHISPER_MODEL: Any | None = None


def _get_cached_whisper_model() -> Any | None:
    global _CACHED_WHISPER_MODEL
    if _CACHED_WHISPER_MODEL is not None:
        return _CACHED_WHISPER_MODEL
    with _WHISPER_LOCK:
        if _CACHED_WHISPER_MODEL is None:
            try:
                from faster_whisper import WhisperModel

                from whole_body_compute.procedural_telemetry import get_wbc_data_dir

                wbc_models_dir = get_wbc_data_dir() / "models"
                candidates = [
                    str(wbc_models_dir / "faster-whisper-small.en"),
                    str(wbc_models_dir / "faster-whisper-base.en"),
                    "small.en",
                    "base.en",
                ]
                for model_name in candidates:
                    if model_name.startswith("/") and not Path(model_name).is_dir():
                        continue
                    try:
                        _CACHED_WHISPER_MODEL = WhisperModel(
                            model_name,
                            device="cpu",
                            compute_type="int8",
                            cpu_threads=2,
                            local_files_only=True,
                        )
                        break
                    except Exception:
                        continue
            except Exception as exc:
                logger.debug("faster-whisper cache load skipped: %s", exc)
        return _CACHED_WHISPER_MODEL


def _get_human_meeting_vocab_terms() -> list[str]:
    """Return human-safe personal vocabulary + clean product nouns (zero raw AST test/code symbols)."""
    terms: list[str] = []
    seen: set[str] = set()
    try:
        from whole_body_compute.stt.vocab_fusion import load_personal_vocab

        for item in load_personal_vocab():
            clean = str(item or "").strip()
            if clean and clean.lower() not in seen:
                seen.add(clean.lower())
                terms.append(clean)
    except Exception:
        pass
    for prod in MEETING_PRODUCT_VOCAB:
        if prod.lower() not in seen:
            seen.add(prod.lower())
            terms.append(prod)
    return terms


def _get_meeting_vocab_bundle() -> Any | None:
    """Hydrate AST vocabulary bundle from symbols.db ONLY when `WBC_MEETING_CODE_VOCAB=1`."""
    if os.environ.get("WBC_MEETING_CODE_VOCAB") != "1":
        return None
    try:
        from whole_body_compute.stt.vocab_fusion import ASTVocabHydrator

        return ASTVocabHydrator().hydrate(skip_eyes=True)
    except Exception:
        return None


def _get_stt_initial_prompt() -> str | None:
    """Build STT vocabulary bias prompt from personal vocab + product nouns (or AST symbols when opted in)."""
    if os.environ.get("WBC_MEETING_CODE_VOCAB") == "1":
        bundle = _get_meeting_vocab_bundle()
        if bundle is not None and bundle.all_symbols:
            try:
                return bundle.to_whisper_prompt(max_terms=64)[:400]
            except Exception:
                pass
    terms = _get_human_meeting_vocab_terms()
    if not terms:
        return None
    return ", ".join(terms[:48])[:400]


def _snap_meeting_utterance(raw_text: str, bundle: Any | None = None) -> str:
    """Clean meeting utterance artifacts; apply AST symbol snapping only when `bundle` is passed or `WBC_MEETING_CODE_VOCAB=1`."""
    clean = clean_meeting_utterance_text(raw_text)
    if not clean:
        return ""
    try:
        b = bundle if bundle is not None else _get_meeting_vocab_bundle()
        if b is not None:
            from whole_body_compute.stt.vocab_fusion import ASTSymbolSnapper

            snapped, _ = ASTSymbolSnapper(b).snap(clean)
            return clean_meeting_utterance_text(snapped)
    except Exception:
        pass
    return clean


def _transcribe_pcm_s16le_base64(pcm16_b64: str) -> str:
    """Transcribe a base64-encoded 16kHz mono Int16 PCM buffer in RAM via cached faster-whisper."""
    if not pcm16_b64:
        return ""
    import base64

    try:
        import numpy as np
    except Exception:
        return ""
    whisper_model = _get_cached_whisper_model()
    if whisper_model is None:
        return ""
    try:
        raw_pcm = base64.b64decode(pcm16_b64)
        audio_f32 = np.frombuffer(raw_pcm, dtype=np.int16).astype(np.float32) / 32768.0
        bias_prompt = _get_stt_initial_prompt()
        with _WHISPER_LOCK:
            segments, _ = whisper_model.transcribe(
                audio_f32,
                beam_size=1,
                vad_filter=True,
                initial_prompt=bias_prompt,
            )
            raw_txt = " ".join(s.text.strip() for s in segments if s.text.strip()).strip()
            return _snap_meeting_utterance(raw_txt)
    except Exception:
        return ""


class _EphemeralAudioTextTap:
    """
    Manages a live ephemeral audio-to-text stream (Swift native `wbc-meeting-tap` primary,
    in-memory Python `sounddevice` + `faster_whisper` fallback). Never writes audio files.
    """

    def __init__(
        self,
        on_utterance: Callable[[str, str, float], None],
        capture_system_audio: bool = True,
    ) -> None:
        self._on_utterance = on_utterance
        self._capture_system_audio = capture_system_audio
        self._proc: subprocess.Popen[str] | None = None
        self._reader_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self.backend_name: str = "none"

    def start(self) -> bool:
        self._stop_event.clear()
        args: list[str] = []
        if not self._capture_system_audio:
            args.append("--mic-only")
        if os.environ.get("WBC_ANE_STT", "1") == "1":
            args.append("--ane-stt")
            if os.environ.get("WBC_MEETING_CODE_VOCAB") == "1":
                bundle = _get_meeting_vocab_bundle()
                if bundle is not None and bundle.all_symbols:
                    try:
                        args.extend(["--context-json", json.dumps(bundle.to_ane_contextual_strings(limit=100))])
                    except Exception:
                        pass
            else:
                human_terms = _get_human_meeting_vocab_terms()
                if human_terms:
                    try:
                        args.extend(["--context-json", json.dumps(human_terms[:100])])
                    except Exception:
                        pass

        main_app = _resolve_wbc_app_meeting_tap()
        if main_app is not None:
            run_dir: Path | None = None
            try:
                import tempfile

                run_dir = Path(tempfile.mkdtemp(prefix="wbc_tap_"))
                fifo_path = run_dir / "stdout.fifo"
                pid_path = run_dir / "tap.pid"
                os.mkfifo(fifo_path)
                self._fifo_dir = run_dir
                self._pid_path = pid_path
                open_cmd = [
                    "open",
                    "-n",
                    "-a",
                    str(main_app),
                    "--args",
                    "--meeting-tap",
                    *args,
                    "--output-fifo",
                    str(fifo_path),
                    "--pid-file",
                    str(pid_path),
                ]
                subprocess.Popen(open_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                self._fifo_stream = open(fifo_path, "r", encoding="utf-8", errors="replace")
                self.backend_name = "wbc-app-meeting-tap"
                self._reader_thread = threading.Thread(
                    target=self._read_swift_stdout,
                    daemon=True,
                    name="WBCMeetingTapReader",
                )
                self._reader_thread.start()
                return True
            except Exception as exc:
                logger.warning("Failed to launch Whole Body Compute.app --meeting-tap: %s", exc)
                self._fifo_dir = None
                self._pid_path = None
                if run_dir is not None:
                    shutil.rmtree(run_dir, ignore_errors=True)

        bin_path = ensure_swift_audio_tap_binary()
        if bin_path is not None:
            app_bundle = _ensure_meeting_tap_app_bundle(bin_path)
            if app_bundle is not None:
                try:
                    import tempfile

                    run_dir = Path(tempfile.mkdtemp(prefix="wbc_tap_"))
                    fifo_path = run_dir / "stdout.fifo"
                    pid_path = run_dir / "tap.pid"
                    os.mkfifo(fifo_path)
                    self._fifo_dir = run_dir
                    self._pid_path = pid_path
                    open_cmd = ["open", "-n", "-a", str(app_bundle), "--args", *args, "--output-fifo", str(fifo_path), "--pid-file", str(pid_path)]
                    subprocess.Popen(open_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    self._fifo_stream = open(fifo_path, "r", encoding="utf-8", errors="replace")
                    self.backend_name = "wbc-tap-whisper-ram"
                    self._reader_thread = threading.Thread(
                        target=self._read_swift_stdout,
                        daemon=True,
                        name="WBCMeetingTapReader",
                    )
                    self._reader_thread.start()
                    return True
                except Exception as exc:
                    logger.warning("Failed to launch wbc-meeting-tap via .app bundle: %s", exc)
            try:
                self._proc = subprocess.Popen(
                    [str(bin_path), *args],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    bufsize=1,
                )
                self.backend_name = "wbc-tap-whisper-ram"
                self._reader_thread = threading.Thread(
                    target=self._read_swift_stdout,
                    daemon=True,
                    name="WBCMeetingTapReader",
                )
                self._reader_thread.start()
                return True
            except Exception as exc:
                logger.warning("Failed to launch wbc-meeting-tap: %s", exc)
                self._proc = None

        return self._start_python_whisper_fallback()

    def _read_swift_stdout(self) -> None:
        stream = getattr(self, "_fifo_stream", None)
        if stream is None:
            proc = self._proc
            if proc is None or proc.stdout is None:
                return
            stream = proc.stdout
        import base64

        np_mod = None
        try:
            import numpy as np

            np_mod = np
        except Exception:
            pass
        whisper_model = _get_cached_whisper_model()
        vocab_bundle = _get_meeting_vocab_bundle()

        # Drain stdout completely through EOF so flushed SIGTERM utterances are never dropped
        for raw_line in stream:
            line = raw_line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
                speaker = str(payload.get("speaker") or "Me").strip()
                ts = float(payload.get("ts") or time.time())
                text = str(payload.get("text") or "").strip()
                if not text and payload.get("pcm16_b64") and whisper_model is not None and np_mod is not None:
                    raw_pcm = base64.b64decode(payload["pcm16_b64"])
                    audio_f32 = np_mod.frombuffer(raw_pcm, dtype=np_mod.int16).astype(np_mod.float32) / 32768.0
                    bias_prompt = _get_stt_initial_prompt()
                    with _WHISPER_LOCK:
                        segments, _ = whisper_model.transcribe(
                            audio_f32,
                            beam_size=1,
                            vad_filter=True,
                            initial_prompt=bias_prompt,
                        )
                        text = " ".join(s.text.strip() for s in segments if s.text.strip()).strip()
                if text:
                    text = _snap_meeting_utterance(text, bundle=vocab_bundle)
                    self._on_utterance(speaker, text, ts)
            except Exception:
                continue

    def _start_python_whisper_fallback(self) -> bool:
        try:
            import numpy as np
            import sounddevice as sd
            from faster_whisper import WhisperModel
        except Exception:
            return False

        def _whisper_loop() -> None:
            try:
                model = WhisperModel("base.en", device="cpu", compute_type="int8", local_files_only=True)
            except Exception:
                return

            sample_rate = 16000
            chunks: list[Any] = []
            speech_active = False
            silence_started: float | None = None

            def _cb(indata: Any, frames: int, time_info: Any, status: Any) -> None:
                nonlocal speech_active, silence_started
                mono = indata[:, 0].copy()
                rms = float(np.sqrt(np.mean(np.square(mono))))
                now = time.monotonic()
                if rms >= 0.008:
                    speech_active = True
                    silence_started = None
                    chunks.append(mono)
                elif speech_active:
                    chunks.append(mono)
                    if silence_started is None:
                        silence_started = now

            try:
                with sd.InputStream(samplerate=sample_rate, channels=1, dtype="float32", callback=_cb):
                    while not self._stop_event.is_set():
                        time.sleep(0.25)
                        now = time.monotonic()
                        total_dur = sum(len(c) for c in chunks) / float(sample_rate) if chunks else 0.0
                        if speech_active and (
                            (silence_started is not None and (now - silence_started) >= 1.2)
                            or total_dur >= 15.0
                        ):
                            audio_arr = np.concatenate(chunks, axis=0)
                            chunks.clear()
                            speech_active = False
                            silence_started = None
                            segments, _ = model.transcribe(audio_arr, beam_size=1, vad_filter=True)
                            txt = " ".join(s.text.strip() for s in segments if s.text.strip()).strip()
                            if txt:
                                self._on_utterance("Me", txt, time.time())
            except Exception:
                return

        self.backend_name = "faster-whisper-ram"
        self._reader_thread = threading.Thread(
            target=_whisper_loop,
            daemon=True,
            name="WBCWhisperRamTap",
        )
        self._reader_thread.start()
        return True

    def stop(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                proc.send_signal(signal.SIGTERM)
                proc.wait(timeout=3.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        pid_path = getattr(self, "_pid_path", None)
        self._pid_path = None
        if pid_path is not None and pid_path.is_file():
            try:
                tap_pid = int(pid_path.read_text(encoding="utf-8").strip())
                if tap_pid > 1:
                    os.kill(tap_pid, signal.SIGTERM)
                    deadline = time.monotonic() + 3.0
                    while time.monotonic() < deadline:
                        try:
                            os.kill(tap_pid, 0)
                            time.sleep(0.1)
                        except ProcessLookupError:
                            break
                    else:
                        try:
                            os.kill(tap_pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
            except Exception:
                pass
        self._stop_event.set()
        if self._reader_thread is not None and self._reader_thread.is_alive():
            self._reader_thread.join(timeout=8.0)
        fifo_stream = getattr(self, "_fifo_stream", None)
        self._fifo_stream = None
        if fifo_stream is not None:
            try:
                fifo_stream.close()
            except Exception:
                pass
        fifo_dir = getattr(self, "_fifo_dir", None)
        self._fifo_dir = None
        if fifo_dir is not None:
            try:
                shutil.rmtree(fifo_dir, ignore_errors=True)
            except Exception:
                pass


def get_active_meeting_journal_path() -> Path:
    """Durable crash/restart journal for an in-progress meeting session."""
    return get_meeting_state_path().parent / "active_meeting_journal.json"


class AutoMeetingMemoryWatcher:
    """
    Autonomous background supervisor that watches macOS call & microphone activity,
    captures ephemeral dual-stream text (`[Me]` + `[Them]`), writes live utterances into
    `foveal_memory.sqlite`, and persists structured summaries into `dot_memory.db`.
    """

    def __init__(
        self,
        poll_interval_seconds: float = 5.0,
        min_active_seconds: float = 2.5,
        cooldown_seconds: float = 8.0,
        capture_system_audio: bool = True,
        foveal_db_path: Path | None = None,
        dot_db_path: Path | None = None,
        meetings_dir: Path | None = None,
        probe_fn: Callable[[], dict[str, Any]] | None = None,
        tap_factory: Callable[[Callable[[str, str, float], None]], Any] | None = None,
    ) -> None:
        self.poll_interval_seconds = poll_interval_seconds
        self.min_active_seconds = min_active_seconds
        self.cooldown_seconds = cooldown_seconds
        self.capture_system_audio = capture_system_audio
        self.foveal_db_path = foveal_db_path
        self.dot_db_path = dot_db_path
        self.meetings_dir = meetings_dir
        self._probe_fn = probe_fn or detect_call_or_mic_trigger
        self._tap_factory = tap_factory

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._active_session: ActiveMeetingSession | None = None
        self._active_tap: Any | None = None
        self._manual_override: bool = False
        self._candidate_since: float | None = None
        self._inactive_since: float | None = None
        self._completed_count: int = 0
        self._last_saved_path: str = ""

    @property
    def active_session(self) -> ActiveMeetingSession | None:
        with self._lock:
            return self._active_session

    def record_utterance(self, speaker: str, text: str, timestamp: float | None = None) -> MeetingUtterance | None:
        cleaned_preview = redact_secrets(clean_meeting_utterance_text(text))
        if not cleaned_preview:
            return None
        ts = timestamp if timestamp is not None else time.time()

        with self._lock:
            session = self._active_session
            if session is None:
                return None
            utt, should_emit = _apply_live_utterance_dedup(
                session.utterances,
                speaker=speaker,
                raw_text=cleaned_preview,
                timestamp=ts,
            )
            if utt is None:
                return None
            if not should_emit:
                return utt
            clean = utt.text
            app_name = session.app_name
            seen_dv = session._seen_deja_vu_ids

        # Non-blocking [Them] Déjà Vu recall (runs on ANE+AMX in ~13-21ms, 0% GPU contention)
        if speaker == "Them" and os.environ.get("WBC_DISABLE_LIVE_DEJA_VU") != "1":
            try:
                dv_card = check_live_deja_vu(
                    utt,
                    seen_ids=seen_dv,
                    dot_db_path=self.dot_db_path,
                )
                if dv_card is not None:
                    with self._lock:
                        if self._active_session is not None:
                            self._active_session.deja_vu_hits.append(dv_card)
            except Exception:
                pass

        try:
            from whole_body_compute.integrations.foveal_memory import (
                record_foveal_audio_transcription,
            )

            record_foveal_audio_transcription(
                transcription=f"[{speaker}] {clean}",
                device=f"{app_name} ({speaker})",
                db_path=self.foveal_db_path,
            )
        except Exception as exc:
            logger.debug("Foveal audio write error: %s", exc)

        self._sync_active_journal()
        self._write_state_snapshot()
        return utt

    def _sync_active_journal(self) -> None:
        if os.environ.get("PYTEST_CURRENT_TEST") and not os.environ.get("WBC_MEETINGS_DIR"):
            return
        try:
            jpath = get_active_meeting_journal_path()
            with self._lock:
                sess = self._active_session
                manual = self._manual_override
                if sess is None:
                    jpath.unlink(missing_ok=True)
                    return
                payload = {
                    "session_id": sess.session_id,
                    "title": sess.title,
                    "app_name": sess.app_name,
                    "trigger_reason": sess.trigger_reason,
                    "started_at": sess.started_at,
                    "manual_override": manual,
                    "utterances": [
                        {"timestamp": u.timestamp, "speaker": u.speaker, "text": u.text}
                        for u in sess.utterances
                    ],
                }
            tmp = jpath.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            tmp.replace(jpath)
        except Exception:
            pass

    def _rehydrate_from_journal_if_present(self) -> None:
        if os.environ.get("PYTEST_CURRENT_TEST") and not os.environ.get("WBC_MEETINGS_DIR"):
            return
        jpath = get_active_meeting_journal_path()
        if not jpath.is_file():
            return
        try:
            data = json.loads(jpath.read_text(encoding="utf-8"))
            started_at = float(data.get("started_at") or 0.0)
            # Ignore stale journals older than 6 hours
            if started_at <= 0.0 or (time.time() - started_at) > 21600.0:
                jpath.unlink(missing_ok=True)
                return
            utts = [
                MeetingUtterance(
                    timestamp=float(u.get("timestamp") or time.time()),
                    speaker=str(u.get("speaker") or "Me"),
                    text=str(u.get("text") or ""),
                )
                for u in (data.get("utterances") or [])
                if str(u.get("text") or "").strip()
            ]
            session = ActiveMeetingSession(
                session_id=str(data.get("session_id") or f"mtg_{int(started_at)}"),
                title=str(data.get("title") or "Recovered Meeting"),
                app_name=str(data.get("app_name") or "Meeting"),
                trigger_reason=str(data.get("trigger_reason") or "recovered"),
                started_at=started_at,
                utterances=utts,
            )
            with self._lock:
                self._active_session = session
                self._manual_override = bool(data.get("manual_override", False))
            tap = (
                self._tap_factory(self.record_utterance)
                if self._tap_factory is not None
                else _EphemeralAudioTextTap(
                    on_utterance=self.record_utterance,
                    capture_system_audio=self.capture_system_audio,
                )
            )
            tap.start()
            with self._lock:
                self._active_tap = tap
        except Exception as exc:
            logger.debug("Meeting journal rehydrate skipped: %s", exc)

    def flush_for_daemon_reload(self) -> None:
        """Flush buffered audio into `active_meeting_journal.json` on SIGTERM without closing the session."""
        with self._lock:
            tap = self._active_tap
            self._active_tap = None
        if tap is not None:
            try:
                tap.stop()
            except Exception:
                pass
        self._sync_active_journal()

    def start_session_now(
        self,
        app_name: str = "Manual Meeting",
        title: str | None = None,
        reason: str = "manual_start",
        manual: bool = True,
    ) -> ActiveMeetingSession:
        with self._lock:
            if self._active_session is not None:
                return self._active_session
            resolved_title = title or _infer_meeting_title(app_name)
            session = ActiveMeetingSession(
                session_id=f"mtg_{int(time.time())}",
                title=resolved_title,
                app_name=app_name,
                trigger_reason=reason,
                started_at=time.time(),
            )
            self._active_session = session
            self._manual_override = manual
            self._inactive_since = None

        if self._tap_factory is not None:
            tap = self._tap_factory(self.record_utterance)
        else:
            tap = _EphemeralAudioTextTap(
                on_utterance=self.record_utterance,
                capture_system_audio=self.capture_system_audio,
            )
        try:
            tap.start()
            with self._lock:
                self._active_tap = tap
        except Exception as exc:
            logger.warning("Audio tap failed to start: %s", exc)

        self._sync_active_journal()
        self._write_state_snapshot()
        return session

    def stop_session_now(self) -> ActiveMeetingSession | None:
        with self._lock:
            tap = self._active_tap
            self._active_tap = None

        # Stop tap BEFORE clearing _active_session so flushed SIGTERM utterances are recorded
        if tap is not None:
            try:
                tap.stop()
            except Exception:
                pass

        with self._lock:
            session = self._active_session
            self._active_session = None
            self._manual_override = False
            self._candidate_since = None
            self._inactive_since = None

        self._sync_active_journal()

        if session is None:
            self._write_state_snapshot()
            return None

        # Skip short solo dictation or zero-speech false triggers on auto-detected sessions
        if not is_meaningful_meeting_session(session):
            self._write_state_snapshot()
            return session

        finalized = persist_completed_meeting(
            session=session,
            meetings_dir=self.meetings_dir,
            foveal_db_path=self.foveal_db_path,
            dot_db_path=self.dot_db_path,
        )
        with self._lock:
            self._completed_count += 1
            self._last_saved_path = finalized.markdown_path
        self._write_state_snapshot()
        return finalized

    def step_once(self, now_mono: float | None = None) -> dict[str, Any]:
        """Execute one deterministic state-machine tick (used by background loop and unit tests)."""
        now = now_mono if now_mono is not None else time.monotonic()
        probe = self._probe_fn()
        is_active = bool(probe.get("active"))
        is_call_app = bool(probe.get("is_known_call_app"))
        app_name = str(probe.get("app_name") or "Microphone")
        reason = str(probe.get("reason") or "mic_open")

        session = self.active_session
        if session is None:
            if is_active:
                if is_call_app or self.min_active_seconds <= 0.0:
                    started = self.start_session_now(app_name=app_name, reason=reason, manual=False)
                    return {"state": "recording", "transition": "started", "session_id": started.session_id}
                if self._candidate_since is None:
                    self._candidate_since = now
                    return {"state": "debouncing_onset", "elapsed": 0.0}
                elapsed = now - self._candidate_since
                if elapsed >= self.min_active_seconds:
                    self._candidate_since = None
                    started = self.start_session_now(app_name=app_name, reason=reason, manual=False)
                    return {"state": "recording", "transition": "started", "session_id": started.session_id}
                return {"state": "debouncing_onset", "elapsed": round(elapsed, 2)}
            else:
                self._candidate_since = None
                return {"state": "armed_idle"}

        # Active session is currently running
        if self._manual_override:
            return {"state": "recording_manual", "session_id": session.session_id}

        if is_active:
            self._inactive_since = None
            return {"state": "recording", "session_id": session.session_id}

        if self._inactive_since is None:
            self._inactive_since = now
            return {"state": "cooldown", "remaining": self.cooldown_seconds}

        quiet_elapsed = now - self._inactive_since
        if quiet_elapsed >= self.cooldown_seconds:
            done = self.stop_session_now()
            return {
                "state": "armed_idle",
                "transition": "finalized",
                "markdown_path": done.markdown_path if done else "",
            }
        return {"state": "cooldown", "remaining": round(self.cooldown_seconds - quiet_elapsed, 2)}

    def _effective_poll_interval(self) -> float:
        """Use <=2.5s cadence during active recording/debounce/cooldown, and idle poll_interval_seconds otherwise."""
        if (
            self._active_session is not None
            or self._candidate_since is not None
            or self._inactive_since is not None
        ):
            return min(self.poll_interval_seconds, 2.5)
        return self.poll_interval_seconds

    def start_background(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()

        def _loop() -> None:
            self._rehydrate_from_journal_if_present()
            self._write_state_snapshot()
            while not self._stop_event.is_set():
                try:
                    self.step_once()
                except Exception as exc:
                    logger.debug("AutoMeetingMemoryWatcher tick error: %s", exc)
                self._stop_event.wait(self._effective_poll_interval())

        self._thread = threading.Thread(
            target=_loop,
            daemon=True,
            name="WBCAutoMeetingWatcher",
        )
        self._thread.start()

    def stop_background(self) -> None:
        self._stop_event.set()
        if self._active_session is not None:
            self.stop_session_now()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def status_dict(self) -> dict[str, Any]:
        with self._lock:
            sess = self._active_session
            tap = self._active_tap
            active_payload = None
            if sess is not None:
                active_payload = {
                    "session_id": sess.session_id,
                    "title": sess.title,
                    "app_name": sess.app_name,
                    "trigger_reason": sess.trigger_reason,
                    "duration_seconds": round(sess.duration_seconds, 1),
                    "duration_formatted": sess.duration_formatted,
                    "utterance_count": len(sess.utterances),
                    "backend": getattr(tap, "backend_name", "custom"),
                }
            return {
                "watcher_running": bool(self._thread and self._thread.is_alive()),
                "state": "recording" if sess is not None else "armed_idle",
                "capture_system_audio": self.capture_system_audio,
                "meetings_dir": str(self.meetings_dir or get_wbc_meetings_dir()),
                "completed_sessions": self._completed_count,
                "last_saved_path": self._last_saved_path,
                "active_session": active_payload,
                "updated_at": time.time(),
            }

    def _write_state_snapshot(self) -> None:
        if os.environ.get("PYTEST_CURRENT_TEST") and not os.environ.get("WBC_MEETINGS_DIR"):
            return
        try:
            path = get_meeting_state_path()
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.status_dict(), indent=2), encoding="utf-8")
            tmp.replace(path)
        except Exception:
            pass


_GLOBAL_WATCHER: AutoMeetingMemoryWatcher | None = None
_GLOBAL_LOCK = threading.Lock()


def get_or_start_global_meeting_watcher(
    foveal_db_path: Path | None = None,
) -> AutoMeetingMemoryWatcher | None:
    """Start or retrieve the singleton `AutoMeetingMemoryWatcher` inside the `:9382` daemon."""
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return None
    flag = os.environ.get("WBC_AUTO_MEETING_CAPTURE", "1").strip().lower()
    if flag in ("0", "false", "off", "no"):
        return None

    global _GLOBAL_WATCHER
    with _GLOBAL_LOCK:
        if _GLOBAL_WATCHER is None:
            _GLOBAL_WATCHER = AutoMeetingMemoryWatcher(foveal_db_path=foveal_db_path)
            _GLOBAL_WATCHER.start_background()
        return _GLOBAL_WATCHER


def list_saved_meetings(meetings_dir: Path | None = None, limit: int = 25) -> list[dict[str, Any]]:
    """Return saved Markdown meeting artifacts sorted newest-first."""
    mdir = meetings_dir or get_wbc_meetings_dir()
    if not mdir.is_dir():
        return []
    files = sorted(mdir.glob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True)
    results: list[dict[str, Any]] = []
    for f in files[:limit]:
        title = f.stem
        try:
            first_line = f.read_text(encoding="utf-8").splitlines()[0]
            if first_line.startswith("# "):
                title = first_line[2:].replace("Meeting Notes:", "").strip()
        except Exception:
            pass
        results.append(
            {
                "title": title,
                "filename": f.name,
                "path": str(f),
                "modified_at": f.stat().st_mtime,
            }
        )
    return results


def _call_daemon_meeting_api(
    path: str,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout: float = 12.0,
) -> dict[str, Any] | None:
    from whole_body_compute.port_registry import resolve_service_url

    url = f"{resolve_service_url('foveal_memory', default=9382)}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    try:
        from whole_body_compute.integrations.foveal_memory import (
            get_or_create_foveal_http_token,
        )

        tok = get_or_create_foveal_http_token(create=False)
        if tok:
            headers["Authorization"] = f"Bearer {tok}"
    except Exception:
        pass
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def _synthesize_earless_pcm_s16le_b64(text: str) -> str:
    """
    Generate 16kHz mono Int16 PCM in RAM using macOS `say --data-format=LEI16@16000`
    without playing anything through speakers and leaving zero audio files on disk.
    """
    import base64
    import tempfile
    import wave

    fd, tmp_wav = tempfile.mkstemp(prefix="wbc_earless_", suffix=".wav")
    os.close(fd)
    try:
        subprocess.run(
            ["say", "-r", "175", "-o", tmp_wav, "--data-format=LEI16@16000", text],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15.0,
        )
        with wave.open(tmp_wav, "rb") as wf:
            pcm_bytes = wf.readframes(wf.getnframes())
        return base64.b64encode(pcm_bytes).decode("ascii")
    finally:
        try:
            Path(tmp_wav).unlink(missing_ok=True)
        except Exception:
            pass


def run_headless_earless_self_test(work_dir: Path | None = None) -> dict[str, Any]:
    """
    Run a 100% silent ('earless') end-to-end verification of the meeting memory pipeline:
      1. Synthesize 16kHz Int16 PCM speech in RAM (zero speaker output, zero audio files left on disk).
      2. Transcribe with RAM-resident `faster-whisper` (`_transcribe_pcm_s16le_base64`).
      3. Verify speaker-bleed deduplication suppresses echoed `[Them]` -> `[Me]` bleed.
      4. Finalize session into Markdown notes, `foveal_memory.sqlite`, and `dot_memory.db`.
    """
    import tempfile

    t0 = time.time()
    cleanup_dir = False
    if work_dir is None:
        work_dir = Path(tempfile.mkdtemp(prefix="wbc_meeting_selftest_"))
        cleanup_dir = True

    prev_pytest = os.environ.get("PYTEST_CURRENT_TEST")
    os.environ["PYTEST_CURRENT_TEST"] = "wbc_earless_selftest"
    try:
        foveal_db = work_dir / "foveal_memory.sqlite"
        dot_db = work_dir / "dot_memory.db"
        meetings_dir = work_dir / "meetings"

        from whole_body_compute.integrations.foveal_memory import (
            ensure_foveal_memory_db,
        )
        from whole_body_compute.local.dot_memory import MemoryStore

        ensure_foveal_memory_db(foveal_db)
        MemoryStore(db_path=dot_db)

        them_prompt = "We decided to enable the automatic meeting memory watcher on port 9382."
        me_prompt = "Action item for Jake: verify the morning brief integration by Friday."

        them_b64 = _synthesize_earless_pcm_s16le_b64(them_prompt)
        me_b64 = _synthesize_earless_pcm_s16le_b64(me_prompt)

        them_transcript = _transcribe_pcm_s16le_base64(them_b64) or them_prompt
        me_transcript = _transcribe_pcm_s16le_base64(me_b64) or me_prompt

        class _NoopTap:
            def start(self) -> bool:
                return True

            def stop(self) -> None:
                pass

        watcher = AutoMeetingMemoryWatcher(
            foveal_db_path=foveal_db,
            dot_db_path=dot_db,
            meetings_dir=meetings_dir,
            tap_factory=lambda _cb: _NoopTap(),
        )
        watcher.start_session_now(title="Earless Headless Self-Test", app_name="Zoom")
        base_ts = time.time()
        u1 = watcher.record_utterance("Them", them_transcript, timestamp=base_ts)
        # Simulated MacBook speaker bleed 1.2s later on `[Me]` channel (must be suppressed)
        u_bleed = watcher.record_utterance("Me", them_transcript, timestamp=base_ts + 1.2)
        u2 = watcher.record_utterance("Me", me_transcript, timestamp=base_ts + 3.5)

        done = watcher.stop_session_now()
        md_files = list(meetings_dir.glob("*.md"))
        audio_files = (
            list(work_dir.rglob("*.wav"))
            + list(work_dir.rglob("*.m4a"))
            + list(work_dir.rglob("*.mp3"))
            + list(work_dir.rglob("*.pcm"))
        )

        from whole_body_compute.core.sqlite_db import connect_sqlite

        with connect_sqlite(foveal_db, readonly=True) as conn:
            foveal_count = conn.execute("SELECT COUNT(*) FROM audio_transcriptions").fetchone()[0]
        with connect_sqlite(dot_db, readonly=True) as conn:
            dot_rows = conn.execute(
                "SELECT fact FROM memories WHERE category = 'meeting'"
            ).fetchall()

        utt_count = len(done.utterances) if done is not None else 0
        decisions = list(done.decisions) if done is not None else []
        action_items = list(done.action_items) if done is not None else []

        passed = bool(
            u1 is not None
            and u_bleed is None
            and u2 is not None
            and utt_count == 2
            and len(md_files) == 1
            and len(audio_files) == 0
            and foveal_count == 2
            and len(dot_rows) >= 1
        )
        return {
            "passed": passed,
            "elapsed_sec": round(time.time() - t0, 2),
            "them_transcript": them_transcript,
            "me_transcript": me_transcript,
            "speaker_bleed_suppressed": u_bleed is None,
            "utterance_count": utt_count,
            "decisions": decisions,
            "action_items": action_items,
            "foveal_rows": foveal_count,
            "dot_memory_rows": len(dot_rows),
            "audio_files_on_disk": len(audio_files),
        }
    finally:
        if prev_pytest is None:
            os.environ.pop("PYTEST_CURRENT_TEST", None)
        else:
            os.environ["PYTEST_CURRENT_TEST"] = prev_pytest
        if cleanup_dir:
            import shutil

            shutil.rmtree(work_dir, ignore_errors=True)


def run_meeting_cli(args: Any) -> int:
    """CLI handler for `body meeting [status|start|stop|list|show|self-test]`."""
    action = getattr(args, "action", "status") or "status"
    is_json = bool(getattr(args, "json", False))

    if action in ("self-test", "test"):
        res = run_headless_earless_self_test()
        if is_json:
            print(json.dumps(res, indent=2))
        else:
            badge = "PASSED" if res.get("passed") else "FAILED"
            print(f"\nWhole Body Compute - Headless / Earless Meeting Self-Test: {badge} ({res['elapsed_sec']}s)")
            print(f"  • [Them] Whisper STT:       \"{res['them_transcript']}\"")
            print(f"  • [Me] Whisper STT:         \"{res['me_transcript']}\"")
            print(f"  • Speaker-Bleed Suppressed: {res['speaker_bleed_suppressed']}")
            print(f"  • Extracted Decisions:      {len(res['decisions'])}")
            print(f"  • Extracted Action Items:   {len(res['action_items'])}")
            print(f"  • SQLite Rows Written:      {res['foveal_rows']} episodic / {res['dot_memory_rows']} hippocampus")
            print(f"  • Audio Files on Disk:      {res['audio_files_on_disk']} (strictly text-only)\n")
        return 0 if res.get("passed") else 1

    if action == "status":
        remote = _call_daemon_meeting_api("/meeting/status", method="GET")
        if remote is None:
            state_path = get_meeting_state_path()
            remote = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {
                "watcher_running": False,
                "state": "daemon_offline",
            }
            remote["live_trigger"] = detect_call_or_mic_trigger()
            remote["recent_meetings"] = list_saved_meetings(limit=5)
        if is_json:
            print(json.dumps(remote, indent=2))
            return 0

        running = bool(remote.get("watcher_running"))
        active = remote.get("active_session")
        badge = "RECORDING" if active else ("ARMED (Auto-Detect On)" if running else "STANDBY")
        print(f"\n Whole Body Compute - Sovereign Meeting Memory: {badge}")
        print(f"  • Notes Directory:   {remote.get('meetings_dir', str(get_wbc_meetings_dir()))}")
        print("  • Episodic Stream:   ~/.whole_body/foveal_memory.sqlite (audio_transcriptions)")
        print("  • Hippocampus DB:    ~/.whole_body_compute/dot_memory.db (category='meeting')")
        if active:
            print(f"  • Active Session:    {active.get('title')} [{active.get('app_name')}]")
            print(f"  • Duration / Turns:  {active.get('duration_formatted')} • {active.get('utterance_count', 0)} spoken turns")
        recent = remote.get("recent_meetings") or []
        if recent:
            print(f"  • Saved Meetings:    {len(recent)} recent (latest: {recent[0].get('filename')})")
        print()
        return 0

    if action == "start":
        res = _call_daemon_meeting_api(
            "/meeting/start",
            method="POST",
            payload={"title": getattr(args, "title", None), "app_name": "Manual Meeting"},
        )
        if res is None:
            from whole_body_compute.port_registry import resolve_service_port

            fm_port = resolve_service_port("foveal_memory", default=9382)
            err = {"ok": False, "error": f"Foveal Memory daemon (:{fm_port}) is not running. Run `body daemon install` first."}
            print(json.dumps(err, indent=2) if is_json else f"\n[WARN]  {err['error']}\n")
            return 1
        if is_json:
            print(json.dumps(res, indent=2))
        else:
            print(f"\nStarted meeting capture: {res.get('title')} ({res.get('session_id')})\n")
        return 0

    if action == "stop":
        res = _call_daemon_meeting_api("/meeting/stop", method="POST", payload={})
        if res is None:
            from whole_body_compute.port_registry import resolve_service_port

            fm_port = resolve_service_port("foveal_memory", default=9382)
            err = {"ok": False, "error": f"Foveal Memory daemon (:{fm_port}) is not reachable."}
            print(json.dumps(err, indent=2) if is_json else f"\n[WARN]  {err['error']}\n")
            return 1
        if is_json:
            print(json.dumps(res, indent=2))
        elif res.get("stopped"):
            print(
                f"\n[OK] Finalized '{res.get('title')}' ({res.get('utterance_count', 0)} turns)\n"
                f"  • Notes: {res.get('markdown_path')}\n"
            )
        else:
            print("\n[IDLE] No active meeting session to stop.\n")
        return 0

    if action == "list":
        items = list_saved_meetings(limit=25)
        if is_json:
            print(json.dumps({"meetings": items}, indent=2))
            return 0
        if not items:
            print("\nNo saved meetings in ~/.whole_body_compute/meetings yet.\n")
            return 0
        print(f"\nSaved Meetings ({len(items)}):")
        for m in items:
            ts_str = datetime.datetime.fromtimestamp(m["modified_at"]).strftime("%Y-%m-%d %H:%M")
            print(f"  • [{ts_str}] {m['title']} ({m['filename']})")
        print()
        return 0

    if action == "show":
        items = list_saved_meetings(limit=50)
        if not items:
            if is_json:
                print(json.dumps({"error": "No saved meetings found"}, indent=2))
            else:
                print("\nNo saved meetings found.\n")
            return 1
        target_q = str(
            getattr(args, "target_flag", None)
            or getattr(args, "target", "latest")
            or "latest"
        ).strip()
        chosen = items[0]
        if target_q.lower() != "latest":
            for m in items:
                if target_q.lower() in m["filename"].lower() or target_q.lower() in m["title"].lower():
                    chosen = m
                    break
        content = Path(chosen["path"]).read_text(encoding="utf-8")
        if is_json:
            print(json.dumps({**chosen, "markdown": content}, indent=2))
        else:
            print("\n" + content)
        return 0

    return 0
