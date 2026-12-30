# 3-Stage Hybrid Cloud + Local Gate, Telemetry & Boost Recipes

Detailed reference for pipeline ID correlation, `HybridRouter` Unified RAM thresholds, `local_qa.py` verification, and multi-agent debugging/feature playbooks.

---

## 1. The 3-Stage Hybrid Cloud + Local Gate

1. **Correlated Pipeline ID (`VOICEFI_PIPELINE_ID`):**
   ```bash
   export VOICEFI_PIPELINE_ID="boost-$(date +%Y%m%d)-$(openssl rand -hex 3)"
   ```
   Or in Python via `HybridPipelineContext(pipeline_id=...)` (`whole_body_compute.local.telemetry`).
2. **Stage 1 - On-Device Scout Pre-Digest (`<0.2ms` Unified RAM ingress, 50–90% compression):**
   Before loading files `> 300` lines or large crash logs into cloud context:
   ```bash
   uv run python -m whole_body_compute.local.scout <target_file> -q "<specific question or symbols>"
   ```
3. **Stage 2 - Hardware-Aware Tier Routing (`HybridRouter` + `ThermalSupervisor`):**
   - **70B Tier** (`llama3.3:70b`): `>= 46.0 GB` free Unified RAM + `NORMAL` thermal state.
   - **32B / 26B Tier** (`qwen2.5-coder:32b`, `gemma4-26b`): `>= 20.0 GB` free Unified RAM.
   - **7B Tier** (`qwen2.5-coder:7b`): `>= 6.0 GB` free Unified RAM.
   - **1.5B / 2B Scout Tier** (`qwen2.5-coder:1.5b`, `gemma2:2b`, `tev1`): `>= 2.0 GB` free Unified RAM.
   - **Cloud Frontier Fallback** (`cloud:gemini-pro`, `cloud:gemini-flash`): Triggered automatically under memory/thermal pressure.
4. **Stage 3 - Automated Local QA Gate (`local-qa`):**
   Before merging branches or finishing:
   ```bash
   uv run ruff check --select E9,F63,F7,F82 src/ tests/ && VOICEFI_MOCK_AUDIO=1 VOICEFI_HEADLESS=1 uv run pytest -q
   # In VoiceFi workspace (where scripts/local_qa.py is present):
   test -f scripts/local_qa.py && uv run python scripts/local_qa.py
   ```
   Runs `ruff check`, headless `VOICEFI_MOCK_AUDIO=1 VOICEFI_HEADLESS=1 pytest`, and syncs telemetry metrics to `~/.whole_body_compute/analytics.db`.

---

## 2. Standard Multi-Agent Boost Recipes

### Recipe A: Multi-Surface Feature Rollout (Daemon + CLI + MCP + HUD)
1. **Root Orchestrator:** Locks Pydantic/type contracts, CLI flags, and MCP schemas up front.
2. **Subagent 1 (Core Implementer):** Implements core module changes.
3. **Subagent 2 (Surface Adapter):** Synchronizes `cli.py`, `mcp_server.py`, and web/Cocoa HUD.
4. **Subagent 3 (Verifier):** Updates unit tests and runs headless `pytest` + `ruff` across all touched surfaces.

### Recipe B: Race Condition & Audio Mutex Triangulation
1. **Subagent 1 (Mutex Scout):** Audits lock acquisition order across `tts/`, `audio/`, and `integrations/` (e.g., `/tmp/voicefi_audio_output.lock`).
2. **Subagent 2 (Git Historian):** Inspects recent commits touching lock/device lifecycle code.
3. **Subagent 3 (Stress Verifier):** Writes a minimal concurrent reproducer in `scratch/` and verifies the root fix.
