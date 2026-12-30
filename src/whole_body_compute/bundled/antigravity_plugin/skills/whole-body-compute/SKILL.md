---
name: whole-body-compute
description: Operate or inspect the Whole Body Compute (`body`) 5-Organ runtime (`body eyes`, `body hands`, `body doctor`, `body memory`, `body bbb`, thermal/RAM). Don't use for recording workflows (use pal-training).
---

# Whole Body Compute (`body`)

Autonomous AI agents need more than a cloud LLM and a prompt loop - they need a **physiological body** anchored on Apple Silicon Unified Memory. **Whole Body Compute** provides a **5-Organ sovereign runtime** that grounds agents directly in macOS hardware physics.

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                            WHOLE BODY COMPUTE (5 CORE ORGANS)                          │
├──────────────────────────┬──────────────────────────┬──────────────────────────────────┤
│ 01. THE HEART            │ 02. THE BRAINSTEM        │ 03. THE EYES, HANDS & EARS       │
│ Thermal, Perfusion & CSI │ Local Metal, Router & KV │ Foveal DOM, Tactile & Local STT  │
├──────────────────────────┼──────────────────────────┴──────────────────────────────────┤
│ 04. THE HIPPOCAMPUS      │ 05. THE BLOOD-BRAIN BARRIER                                 │
│ DotMemory WAL, Flush/REM │ Pre/Post Hooks, <3ms AST Slicer, CLI Digests & SecGate      │
└──────────────────────────┴─────────────────────────────────────────────────────────────┘
```

---

## 🛠️ Essential CLI Commands

When interacting with the Whole Body Compute runtime from Antigravity:

| Command | Subsystem | Purpose |
| :--- | :--- | :--- |
| `body doctor` | All 5 Core Organs | Sub-500ms concurrent anatomical health audit across all 5 core systems |
| `body context` | Heart (01) | Inspect Context Saturation Index (CSI), step bloat, and turn latency degradation |
| `body flush` | Hippocampus (04) | Grounded Ultradian Glymphatic Flush & State Capsule Handoff (`body flush --auto --goal "..." --milestone "..." --next-step "..."`) |
| `body exercise` | All 5 Core Organs | Closed-loop 5-step physiological reflex transaction across every organ |
| `body chaos` | Blood-Brain Barrier (05) | Adversarial fuzzer testing thermal spikes, deadlocks, and AST attacks |
| `body perfusion` | The Heart (01) | Audit or evict (`--evict`) idle Tier-1/2 models via Selective Vascular Perfusion |
| `body perfusion --prewarm <m>` | Brainstem (02) | Trigger Cephalic Phase Predictive Pre-Warm (5m TTL) during speech/keystroke onset |
| `body eyes` | Eyes, Hands & Ears (03) | Read and click live macOS app UI elements without taking screenshots (`<15ms`) |
| `body hands` | Eyes, Hands & Ears (03) | Fast file/git change verification & native UI action checks (`<50ms`, `--paste-stdin`) |
| `body train` | Eyes, Hands & Ears (03) | Compile/replay/export zero-token desktop flows (`compile`, `run`, `list`, `export`, `--heal-capsule`) |
| `body ears` (`body transcribe`) | Eyes, Hands & Ears (03) | Free local voice-to-code dictation (`Hold Fn` / `Fn+Space`, `--status`, `--install`, `--vocab`) |
| `body memory` | Hippocampus (04) | SQLite WAL `dot_memory.db` fact count, consolidated habits, and FTS5 search |
| `body bbb` (`body immune`) | Blood-Brain Barrier (05) | Status of Blood-Brain Barrier hooks, Airlock Blob Vault (`--blob`), APFS CoW & 3-Stage AST SecGates |
| `body sleep` | Hippocampus (04) | Trigger or inspect nocturnal REM sleep consolidation and LocalBench SMB gate |
| `body radix-cache --status` | Brainstem (02) | Inspect pre-warmed prompt prefix digests pinned in GPU memory |

### 📒 Internal Maintainer Ledgers (Organ 04 - Excluded from Open-Core)
- **`body feature`** (`track`, `list`, `show`, `status`, `tag`, `discover`): SQLite WAL feature attribution & FinOps/BBB savings rollups (`~/.whole_body_compute/active_feature.json`).
- **`body release`** (`new`, `group --auto`, `draft`, `update-site`, `preflight`, `ship --target all [--yes]`): Grounded `:9379` release notes/site diffs + deterministic PyPI/DMG/GitHub/Cloudflare runner (`~/.whole_body_compute/active_release.json`; see `release-open-core` skill).

### 👁️✋ `body eyes` & `body hands` Quick Cookbook
Use `body eyes` / `body hands` instead of `screencapture`, `osascript` (`System Events`), `cliclick`, or spawning an unauthenticated `browser` subagent for live macOS apps or logged-in Chrome tabs:
- **Inspect live app or Chrome tab (`<350ms`)**: `uv run body eyes --app "Google Chrome" --max-elements 60` (add `--title "<tab>"` or `--filter "<text>"` or `--json`)
- **Click element by ID or label**: `uv run body hands --app "Google Chrome" --click e12` (or `--click-title "Sign in"`)
- **Type / paste / hotkey**: `uv run body hands --app "Slack" --paste "Hello" --hotkey enter` (or pipe secrets via stdin with `--paste-stdin --allow-focus-steal --json` for zero-argv, zero-clipboard `AXValue` injection)
- **Compound macro**: `uv run body hands --app "Google Chrome" --chain "click:e5,paste:Hello,hotkey:enter,wait-reply:3"`
- **Compile & replay zero-token desktop flow**: `uv run body train compile <trace> --name my-flow` → `uv run body train run my-flow --activate --heal-capsule --json` (or `--host <ssh_host>`, `body train export my-flow -o scripts/flow.py`)

---

## 🧠 The 5 Core Organs

### 01. The Heart & Homeostasis (`ThermalSupervisor` & `CognitiveThermalSentry`)
- **Role**: Continuous monitoring of Apple Silicon thermal pressure (`NORMAL`, `FAIR`, `SERIOUS`, `CRITICAL`), Unified RAM headroom, swap pressure, Selective Vascular Perfusion (`body perfusion --evict`), runaway process reaping, and Context Saturation Index (CSI).

### 02. The Brainstem (`Local Metal`, `SpecialistRouter` & `RadixKVCache`)
- **Role**: Sub-40ms on-device perception-to-action using Apple Silicon Metal GPU (`:9379` MLX & Ollama), hardware-aware model routing (`HybridRouter`), Cephalic Phase Predictive Pre-Warming, and static prompt prefix pinning (`RadixKVCacheManager`) for `<20ms` TTFB.

### 03. The Eyes, Hands & Ears (`body eyes`, `body hands`, `body ears`)
- **Senses (`eyes` & `ears`)**:
  - Reads live macOS app UI elements directly without slow screenshots (`body eyes`).
  - Runs 100% local voice dictation (`body ears` / `body transcribe`) - hold `Fn` to talk or `Fn+Space` for hands-free.
  - Automatically spells your repo's actual function, class, and file names, plus custom words in `~/.whole_body_compute/vocab.txt`.
- **Actions (`hands` & voice stop)**:
  - Clicks and types into apps directly (`body hands`).
  - Types live as you speak without touching your clipboard.
  - Verifies file edits actually changed code.
  - Stops running tasks immediately when you say `"stop"` or `"cancel"`.

### 04. The Hippocampus (`DotMemory`, `StateCapsule` & `Nocturnal REM Sleep`)
- **Role**: Persistent SQLite WAL storage (`~/.whole_body_compute/dot_memory.db`) with FTS5 RAG search, automatic call & mic meeting text capture (`body meeting`), grounded `StateCapsule` thread handoffs (`body flush --auto`), and nocturnal REM sleep memory hygiene & LoRA distillation (`body sleep`).

### 05. The Blood-Brain Barrier (`Pre/Post Hooks`, `AST Slicer`, `CLI Digests`, `Airlock Vault`, `APFS CoW` & `AST SecGate`)
- **Role**: Zero-schema-bloat `PreToolUse` / `PostToolUse` IDE hooks (`bin/body-immune-hook`) enforcing multi-harness proprioceptive tool ceilings (`800L` Antigravity vs `2000L` Claude Code), `<3ms` AST Symbol Slicing + local import footers, semantic CLI stdout digests (`git`/`pytest`/`rg`), lossless SHA-256 Airlock Blob Vault (`body bbb --blob`), `<2ms` APFS Copy-on-Write shadow clones, Vascular shell security, and the 3-Stage AST SecGate (blocking reward hacking, `assert True`, and deleted tests).
