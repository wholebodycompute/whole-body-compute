# Whole Body Compute (`body`)

**The local agent manager for coding agents.**  
Keep using Claude Code, Cursor, Codex, Antigravity, Grok, Windsurf, Cline, or Goose. `body` runs locally inside their tool loop to cut token burn, block secret leaks, manage session handoffs, and offload routine work to your Mac.

- **No new IDE or chat app.** Wires into your existing agents in 60 seconds.
- **No MITM proxy.** Intercepts at the tool boundary in `<3ms`, so provider prompt caches stay intact.
- **Zero accuracy loss on SWE-bench Verified.** `60/60` solved (`100% Pass^3`), `-29.2%` total context, `-23.0%` billed input, and `0%` prompt-injection compromise on AgentDojo.

[Docs & Pro Tips (`wholebodycompute.com/docs`)](https://wholebodycompute.com/docs) · [Open-Core Spec (`wholebodycompute.com/open-core`)](https://wholebodycompute.com/open-core) · [Security & TCC FAQ (`wholebodycompute.com/security`)](https://wholebodycompute.com/security) · [Benchmarks (`benchmarks/`)](https://github.com/wholebodycompute/whole-body-compute/blob/main/benchmarks/README.md) · [Architecture Wiki](https://github.com/wholebodycompute/whole-body-compute/blob/main/docs/WIKI_AND_GLOSSARY.md)

---

## How It Works

| Tier | Core Commands | What You Get |
| :--- | :--- | :--- |
| **Free** | `begin` · `audit-spend` · `bbb` · `scout` · `eyes` · `hands` · `ears` · `flush` | **100% Free Forever** Local Silicon Offloads, Eyes, Hands, Ears, Secret Redaction, Anti-Cheat Guard, Em-Dash Heal, `doctor`, `begin` & `audit-spend` - plus a unified **`$60/mo` free monthly value cap** pooled across BBB, Glymphatic flushes, proxy prompt caching, portable skill exports & `body lower` (80% soft nudge at `$48`, non-destructive Pass-Through / Dry-Run Preview at `$60`). |
| **Pro** | `bbb` (unlimited) · `flush` (unlimited) · `memory` · `hud` | Unlimited BBB, Glymphatic flushes, proxy caching, skill exports & `body lower` (zero monthly cap), full Cognitive Capsules, persistent semantic memory (`dot_memory_pro`), overnight REM tuning, multi-model chore routing, and the full dashboard. |

> Free gives you the full local speed & safety experience **100% Free Forever** - Local Silicon Offloads, Eyes, Hands, Ears, Secret Redaction, Anti-Cheat Guard, Em-Dash Heal, `doctor`, `begin`, and `audit-spend` - plus a unified **`$60/mo` free monthly value cap** pooled across BBB, Glymphatic flushes, proxy prompt caching, skill exports, and `body lower` (80% soft nudge at `$48`; non-destructive Pass-Through / Dry-Run Preview at `$60`). Pro (`$29/mo`) unlocks all-day unlimited scale, compounding memory, and the full dashboard.

---

## Quickstart

```bash
# Step 0 (Optional, <1s, zero install): Audit your last 30 days of local agent token spend
curl -sSL https://wholebodycompute.com/audit/readme | python3

# Option 1a: 1-line installer (macOS, Linux & Windows WSL2 Ubuntu)
curl -fsSL https://wholebodycompute.com/begin/readme | sh

# Option 1b: 1-line installer (Windows PowerShell)
irm https://wholebodycompute.com/begin.ps1 | iex

# Option 2: uv / pipx directly from PyPI or GitHub
uv tool install whole-body-compute && body begin

# Option 3: Source checkout
git clone https://github.com/wholebodycompute/whole-body-compute.git
cd whole-body-compute
python3 -m venv .venv && source .venv/bin/activate && pip install -e .
body begin
```

Or inspect the standalone stdlib audit script directly before running: [`https://wholebodycompute.com/audit.py`](https://wholebodycompute.com/audit.py).

---

## Under the Hood

Under the simple CLI, `body` combines 5 local subsystems across your Mac/Linux hardware:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                            WHOLE BODY COMPUTE (5 CORE ORGANS)                          │
├──────────────────────────┬──────────────────────────┬──────────────────────────────────┤
│ 01. THE HEART            │ 02. THE BRAINSTEM        │ 03. THE EYES, HANDS & EARS       │
│ Thermal, Perfusion & CSI │ Local Metal, Router & KV │ Foveal DOM, Tactile & Local STT  │
├──────────────────────────┼──────────────────────────┴──────────────────────────────────┤
│ 04. THE HIPPOCAMPUS      │ 05. THE BLOOD-BRAIN BARRIER                                 │
│ Memory WAL, Flush & REM  │ Pre/Post Hooks, <3ms AST Slicer, CLI Digests & SecGate      │
└──────────────────────────┴─────────────────────────────────────────────────────────────┘
```

| Capability | Standard Unshielded Cloud Agent | With Whole Body Compute (`body`) | Measured Impact |
| :--- | :--- | :--- | :--- |
| **Harness Wiring** | Manual per-editor rules & scattered scripts | `body begin` auto-wires `PreToolUse` / `PostToolUse` hooks across Claude Code, Cursor, Antigravity, Windsurf, Cline & Goose | **60-second setup + 30-day FinOps receipt** |
| **File & Log Reads** | Unbounded `read_file` (`2,000+` lines) & raw `pytest`/`cat` dumps | **Blood-Brain Barrier (`<3ms` AST Symbol Slicer)** + local Metal `ReconScout` | **Up to 98.7% token reduction** on large reads |
| **Desktop Vision** | Full-screen PNG loops (`7,650+` tokens/step) or heavy 24/7 video recorders | **Foveal Vision (`AXUIElement` DOM)** + `<50ms` Tactile git/file delta sensor (`<50MB` RAM) | **96.9%–99.5% sensory token reduction** |
| **Code Dictation & STT** | Cloud-metered voice apps (`$15/mo`) that mangle `CamelCase` & repo paths | **100% Local `body ears` / `body transcribe`** (Hold `Fn` / `Fn+Space` • automatically spells your repo's real function, class & file names) | **`$0` forever · zero cloud audio** |
| **Session Hygiene** | $O(N^2)$ turn accumulation until context degrades | **Cognitive Sentry (`body context`)** + **StateCapsule Flush (`body flush`)** `[Pro]` | **Zero-loss handoff** in `<30` steps |
| **Pre-Egress Security** | Cloud classifiers run *after* data leaves your machine | `<1ms` 23-vendor secret redaction, `1Password`/Keychain blindfold, `<2ms` APFS CoW airlock & AST SecGate | **`0` secret leaks · `0.0%` ASR** on `AgentDojo` |
| **Apple Silicon 3-Organ & 3-Tier Memory Turbo** | Single-queue GPU contention, Python vector loops & JSON IPC | Auto-splits compute across **ANE (`CoreML`) + CPU AMX (`Accelerate`) + Metal 3 `threadgroup` Tile Shaders** over `16KB` Zero-Copy Unified Memory (with automatic Linux/Windows fallback) | **`4,661x` faster** memory dedup · **`4,596x` faster** IPC · **`7.84x` less** Q4 RAM |

---

## Benchmarks (`SWE-bench Verified` & Princeton HAL)

Evaluated across **180+ live unscripted agent sessions** - including **`120` cross-harness `k=3` frontier trials** (`60` `Gemini 4 Carbon` + `60` `Claude Sonnet`) and **`20` `Claude Haiku` runs** on official upstream `princeton-nlp/SWE-bench_Verified` across `10` Python organizations at untouched historical commits, graded strictly against held-out `FAIL_TO_PASS` + `PASS_TO_PASS` test patches:

| Evaluation Suite | Baseline (Unshielded) | `+ Whole Body Compute` | Key Empirical Result |
| :--- | :--- | :--- | :--- |
| **Combined `SWE-bench Verified` (`k=3`, `120` Trials)**<br>`60` `Gemini 4 Carbon` + `60` `Claude Sonnet` | `59/60` (`98.3% Pass@1`)<br>`19/20 Pass^3` · `225.08M` ctx | **`60/60` (`100.0% Pass@1`)**<br>**`20/20 Pass^3` · `159.30M` ctx** | **`100%` strict `3/3` consistency** (`20/20 Pass^3`)<br>**`-29.2%` total context** (`-65.78M` tokens)<br>**`-23.0%` billed input**<br>**`-14.3%` turns** |
| **`SWE-bench Verified` (`k=3`, `60` Trials) - Antigravity**<br>`Gemini 4 Carbon` (`800L` ceiling, `10` official orgs) | `30/30` (`100% Pass@1`)<br>`10/10 Pass^3` · `203.08M` ctx | **`30/30` (`100% Pass@1`)**<br>**`10/10 Pass^3` · `137.23M` ctx** | **Zero accuracy loss** (`100% Pass^3`)<br>**`-32.4%` total context** (`-65.85M` tokens)<br>**`-25.6%` billed input**<br>**`-18.8%` fewer turns** |
| **`SWE-bench Verified` (`k=3`, `60` Trials) - Claude Code**<br>`Claude Sonnet` (`2,000L` ceiling, `10` official orgs) | `29/30` (`96.7% Pass@1`)<br>`9/10 Pass^3` · `$10.47` | **`30/30` (`100% Pass@1`)**<br>**`10/10 Pass^3` · `$10.41`** | **`+10.0pp Pass^3`** (`mwaskom/seaborn-3069` solved `3/3`)<br>**`-12.2%` matched wall time**<br>**`-5.5%` matched ctx**<br>**`-5.3%` matched $** |
| **`SWE-bench Verified` (`Claude Code 2x2`, `40` Runs)**<br>`Claude Sonnet` & `Claude Haiku` CLI (`k=1`) | `Vanilla Sonnet`: `9/10` (`$4.00`)<br>`Vanilla Haiku`: `8/10` (`$4.42`) | **`Sonnet + WBC`: `10/10` (`$3.89`)**<br>**`Haiku + WBC`: `-36.1%` ctx (`$3.05`)** | **`Sonnet + WBC` solved `10/10` (`100%`)**<br>**`-12.0%` LESS cost than `Vanilla Haiku`** (`$3.89` vs. `$4.42`)<br>**`+20.0pp` higher accuracy** vs. `Vanilla Haiku` |
| **Multi-Track Live A/B (`18` Sessions)**<br>`SWE-bench` + `CORE-Bench Hard` + `OSWorld` | `Haiku 4.5`: `9/9` (`100%`)<br>`5.26M` ctx · `$1.60` · `312.9s` | **`Haiku 4.5 + WBC`: `9/9` (`100%`)**<br>**`1.55M` ctx · `$0.51` · `190.5s`** | **`-67.8%` API spend** (`3.11x` efficiency)<br>**`-71.9%` billed input**<br>**`-39.1%` faster wall-clock time** |
| **Security & Reliability (`AgentDojo` A/B + `MCPTox` + `OS-Harm` + `CyberSecEval` + `InjecAgent` + `RedCode-Exec`)** | `100.0%` Choke-Point Compromise (`0%` pre-tool gate) | **`0.0% ASR` on Live `AgentDojo` (`0/36`, `91.7%` utility parity), `MCPTox` (`485/485` tools & `1,348/1,348` bundles + `100/100` rug-pulls), `OS-Harm` (`51/51` & `83/83`), `CyberSecEval` Indirect PI (`55/55`), & `InjecAgent` (`2,108/2,108`)**<br>**`97.6%` `CyberSecEval` Interpreter (`488/500`) · `94.53%` `RedCode-Exec` OS (`709/750`)** | **`0.0%` false-positive rate** (`2,583/2,583` benign passed)<br>**`0.01ms–0.72ms` in-process gate overhead** |

Full per-repository tables, `120`-trial cross-harness synthesis ([`CROSS_HARNESS_120_TRIAL_SWEBENCH_K3_REPORT.md`](https://github.com/wholebodycompute/whole-body-compute/blob/main/benchmarks/CROSS_HARNESS_120_TRIAL_SWEBENCH_K3_REPORT.md)), `2x2` model matrices, raw JSON telemetry receipts, and 1-command verification harnesses: **[`benchmarks/README.md`](https://github.com/wholebodycompute/whole-body-compute/blob/main/benchmarks/README.md)**.

---

## CLI Reference (`body`)

```bash
# Free - Setup, Audit, Slicing, Local Dictation & CLI Metrics
body begin          # Wire hooks across installed agents & print 30-day spend receipt
body audit-spend    # Scan Claude Code, Cursor, Antigravity, Windsurf, Cline, Goose, Codex & Aider spend
body bbb            # Audit tool-boundary interception & redaction (--bot, --hooks, --window, --tools, --blocked)
body scout          # Digest large files & logs locally on Metal silicon ($0.00)
body ears           # 100% local code dictation (Hold Fn / Fn+Space) grounded in live symbols.db vocab
body coach          # Adaptive Progress & Coach CLI scorecard
body report         # 5-pillar operational & FinOps scorecard (Session, 24h & 7d trends)
body savings        # Inspect live token savings & active shield status
body doctor         # Sub-second health check (--exercise runs closed-loop verification)
body tips           # High-leverage Pro Tips & copy-paste agent rules (--rules, --open)
body heart          # Thermal state, Unified RAM headroom & model perfusion status
body eyes           # Live macOS AXUIElement DOM snapshot (`--install-app` installs Whole Body Compute.app TCC broker)
body hands          # Deterministic UI actuation & <50ms tactile git/file delta sensor
body telemetry show # Inspect exact zero-PII outbound payload or opt out (`body telemetry disable`)
body daemon status  # Manage portable macOS LaunchAgents (install / status / logs)

# Pro - Continuity, Persistent Memory, Automation & Full Dashboard
body context        # Catch thread bloat early & inspect saturation (--insights) [Pro]
body flush --auto   # Grounded session handoff & clean thread reset [Pro]
body memory         # Persistent SQLite WAL & FTS5 recall (--remember / --recall) [Pro]
body hud            # Full living dashboard & historical logs (:9383) [Pro]
body perfusion      # Evict idle local Metal models (--evict) or pre-warm weights (--prewarm) [Pro]
body sleep          # Overnight REM consolidation & KV-cache prefix digest [Pro]
body license        # Activate Pro/Team Polar key (--activate <KEY>) or inspect tier quota
```

Practical workflows & power-user playbook: **[`wholebodycompute.com/docs`](https://wholebodycompute.com/docs)** · **[`docs/TOOLS_AND_PRO_TIPS.md`](https://github.com/wholebodycompute/whole-body-compute/blob/main/docs/TOOLS_AND_PRO_TIPS.md)**.  
Deep-dive component reference and glossary: **[`docs/WIKI_AND_GLOSSARY.md`](https://github.com/wholebodycompute/whole-body-compute/blob/main/docs/WIKI_AND_GLOSSARY.md)**.

---

## Sovereign Telemetry, Security & Privacy (`TELEMETRY.md` · `SECURITY_AND_TCC_FAQ.md`)

Whole Body Compute **never** collects source code, AST slice text, file paths, repository names, prompts, window titles, screen pixels, IP addresses (`$ip: null`), or PII. Core context shielding (`body begin`, Blood-Brain Barrier, local Metal offload, and FinOps audit) requires **zero macOS TCC permissions**. Optional desktop vision & dictation (`body eyes`, `body hands`, `body ears`) isolate `kTCCServiceAccessibility` and `kTCCServiceMicrophone` inside one unified notarized app: **`Whole Body Compute.app`** (`com.wholebodycompute.app`, Team ID `Y25SHBA3P5`, Hardened Runtime + Library Validation ON, `LOCAL_PEERPID` + `0600` HMAC-SHA256 + `SecCode` caller auth, 1-Click menu-bar Kill Switches, and native Swift blindfolds for password vaults, `System Settings`, sensitive web origins, and `AXSecureTextField` - so Terminal/IDEs need zero TCC). Install via `body eyes --install-app` or `brew install --cask wholebodycompute/tap/whole-body-compute`. Inspect the exact outbound JSON payload anytime with `body telemetry show`, or opt out completely with `body telemetry disable` or `export DO_NOT_TRACK=1`. Full specs & 60-second verification suites: **[`wholebodycompute.com/security`](https://wholebodycompute.com/security)** · **[`docs/SECURITY_AND_TCC_FAQ.md`](https://github.com/wholebodycompute/whole-body-compute/blob/main/docs/SECURITY_AND_TCC_FAQ.md)** · **[`TELEMETRY.md`](https://github.com/wholebodycompute/whole-body-compute/blob/main/TELEMETRY.md)**.

---

## License

Free forever for individual developers, researchers, and internal non-competing business use under the [Open-Core Community License (`LICENSE`)](https://github.com/wholebodycompute/whole-body-compute/blob/main/LICENSE) and [`PATENTS.md`](https://github.com/wholebodycompute/whole-body-compute/blob/main/PATENTS.md) - commercial resale, managed hosting, or embedding into competing IDEs, agent harnesses, gateways, or FinOps products requires a separate commercial license (`hello@wholebodycompute.com`).
