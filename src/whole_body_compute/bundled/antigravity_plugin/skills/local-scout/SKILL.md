---
name: local-scout
description: Pre-digest monster files (>800L), directories, or logs locally on Metal GPU (`body scout`) before cloud reasoning. Don't use for edits (use local-dev).
---

# 🔭 Local-Scout: Zero-Bloat Context Compression & Air-Gapped Recon

The **`local-scout`** skill provides pure, read-only reconnaissance and context compression. By executing on-device via local Ollama and LiteRT on Apple Silicon Metal GPU, it inspects multi-megabyte log files, crash dumps, and codebases in unified memory with **sub-0.2ms ingress latency** (typically 0.04–0.08 ms), returning distilled signals down to ~200 tokens (delivering **85%+ context compression**).

Use this skill whenever:
- You need to inspect monster files (>800 lines, consistent with `WBC-BBB-SHIELD`), crash logs, compiler outputs, or test failure traces before pulling them into cloud context.
- You want to pre-digest raw code to isolate specific functions, symbols, or anomaly root causes.
- You are working on sensitive or air-gapped files (`.env`, credentials, auth tokens, database dumps) that must **never** be transmitted over WAN.
- You want to eliminate cloud prompt degradation and save thousands of cloud tokens ($0 API cost).

---

## ⚡ Architecture: Zero-Copy Unified Memory Ingress

```
Raw File / Directory / Massive Log (>500 KB)
         │
         ▼ (<0.2 ms Unified Memory Ingress)
┌────────────────────────────────────────────────────────┐
│  ThermalSupervisor (pmset -g therm & Unified RAM Check) │  --> Blocks if thermal state is SERIOUS/CRITICAL
└──────────────────────────┬─────────────────────────────┘      or free unified RAM < 4.0 GB
                           │
                           ▼
┌────────────────────────────────────────────────────────┐
│  Active Recon Scout (Ollama / LiteRT on Metal GPU)     │  --> Ingests up to 500 KB locally;
│  • Primary: Ollama (qwen2.5-coder:1.5b, gemma2:2b,     │      extracts symbols, call traces, root causes
│             llama3.2:1b, tev1:latest, nimble:latest)   │
│  • Secondary: In-process LiteRT (gemma4-2b)            │
│  • Fallback: Fast AST/Regex Heuristic Extraction       │
└──────────────────────────┬─────────────────────────────┘
                           │
                           ▼ (Distilled Insight ~200 tokens | 85%+ Context Saved)
┌────────────────────────────────────────────────────────┐
│  Cloud Orchestrator (Antigravity / Claude Code)        │  --> Reads ONLY the concentrated summary!
└────────────────────────────────────────────────────────┘      Preserves 85–98% context window
```

---

## 🛠️ How to Trigger

### 1. High-Level CLI (`body scout`)
```bash
# Scout a source file for key logic and anomalies
body scout src/whole_body_compute/local/supervisor.py -q "Summarize thermal thresholds and guard decorator"

# Extract deterministic <3ms multi-file AST symbol slices
body scout --slice src/whole_body_compute/local/supervisor.py:ThermalSupervisor src/whole_body_compute/cli.py:1-120

# Scout crash or audit logs
body scout .agents/QA_AUDIT.md -q "Summarize the latest test and lint failure causes"

# Emit structured JSON output (includes tokens_saved, duration, read_latency_ms, model_name)
body scout src/whole_body_compute/cli.py -q "Where are organ commands routed?" --json
```

### 2. Direct Python Module CLI (`whole_body_compute.local.scout`)
Run directly with `uv run`:

```bash
# Scout a source file
uv run python -m whole_body_compute.local.scout src/whole_body_compute/local/supervisor.py -q "Summarize thermal thresholds and guard decorator"

# Scout an entire directory structure
uv run python -m whole_body_compute.local.scout src/whole_body_compute/organs/ -q "List all 5 core organ classes and entrypoints"

# Scout system or application crash logs
uv run python -m whole_body_compute.local.scout /var/log/system.log -q "Find thermal throttling or memory pressure warnings"
```

### 3. In Python Code
```python
import asyncio
from whole_body_compute.local.scout import ReconScout
from whole_body_compute.local.supervisor import default_supervisor

async def run():
    # Hardware check: ensure thermals and RAM are safe
    default_supervisor.wait_if_throttled(poll_interval=2.0, max_wait=10.0)

    scout = ReconScout()
    result = await scout.scout(
        target_path="src/whole_body_compute/local/supervisor.py",
        query="Explain thermal and memory safety guardrails",
        max_bytes=500_000,
    )

    print(f"Model Used:      {result.model_name}")
    print(f"Read Latency:    {result.read_latency_ms} ms (Ingress: {result.ingress_mode})")
    print(f"Duration:        {result.duration_seconds} s")
    print(f"Tokens Saved:    {result.tokens_saved} ({result.savings_pct}% compression)")
    print("\nFindings:\n", result.findings)

asyncio.run(run())
```

---

## 🔬 Model Tier Hierarchy & Auto-Discovery

The Recon Scout evaluates local inference engines in prioritized order:
1. **Local Ollama Daemon (`http://127.0.0.1:11434`)**: Automatically queries `/api/tags` and selects the fastest installed coder/reasoning model:
   - `qwen2.5-coder:1.5b` (ultra-fast coding recon, ~980MB RAM)
   - `gemma2:2b` (Google high-density general recon, ~1.6GB RAM)
   - `llama3.2:1b` (Meta lightweight recon, ~1.3GB RAM)
   - `tev1:latest` / `tev1:0.8b` (Qwen 3.5 edge fine-tunes)
   - `nimble:latest` (Qwen 3.5 9B reasoning)
2. **In-Process LiteRT Engine**: Apple Silicon Metal GPU execution via `litert_lm.Engine` or `google.antigravity.Agent` if model weights exist under `~/.litert-lm/models/`.
3. **Deterministic Heuristic Extractor**: Sub-millisecond regex and stack-trace parser if local LLM servers are offline, ensuring scout calls never fail.

---

## 🛡️ Guardrails & Best Practices

1. **Read-Only Invariant**: `local-scout` is strictly non-mutating. Never modifies files on disk. To execute code edits or generate diffs, transition to the **`local-dev`** skill (`body implement` or `body loop`).
2. **Thermal & RAM Protection**: Local inference is guarded by `ThermalSupervisor`. If macOS reports `SERIOUS` or `CRITICAL` thermal pressure (`pmset -g therm`) or available unified RAM drops below 4.0 GB, execution automatically pauses until hardware cools down.
3. **Air-Gapped Confidentiality**: Always route `.env` secrets, authentication tokens, customer data, and proprietary patent disclosures through `local-scout` so that raw content remains in unified RAM and is never sent to cloud model providers.
