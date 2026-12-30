---
name: boost-orchestrator
description: Orchestrate `/boost` pipelines and multi-subagent engineering tasks across Whole Body Compute and VoiceFi.
---

# Boost Orchestrator (`boost-orchestrator`)

Standard 3-phase multi-agent architecture for `/boost` tasks: **Phase 1 Strategic Decomposition & Interface Lock** → **Phase 2 Parallel Subagents (`<= 3` concurrent)** → **Phase 3 Adversarial Verification & Reconcile**.

---

## 1. The 5 Subagent Roles (`invoke_subagent`)

| Role | `TypeName` & `Model` | `Workspace` | Scope & Output Contract |
| :--- | :--- | :--- | :--- |
| **1. Scout / Investigator** | `"wbc-scout"` (`"flash_lite"`) | `"inherit"` (read-only) | Uses `body scout --slice`, bounded `read_file` slices (`<= 160` lines), `git log/blame`, or `search_web`; returns `<= 180` words / `<= 8` bullets (`<= 300` tokens) with `file:line` anchors. Fan out `2+` unrelated domains across parallel scouts. |
| **2. Core Implementer** | `"wbc-builder"` (`"inherit"`) | `"share"` / `"branch"` (clean parallel) or `"inherit"` (sequential / dirty) | Edits assigned core files via native `edit_file`/`write_file`; verifies with headless `pytest` + `ruff`; returns `<= 250`-token phase receipt. |
| **3. Surface Adapter** | `"wbc-builder"` (`"inherit"`) | `"share"` / `"branch"` (clean parallel) or `"inherit"` (sequential / dirty) | Synchronizes `cli.py`, `mcp_server.py`, AppKit HUD, or Web UI against locked contracts; returns `<= 250`-token phase receipt. |
| **4. Benchmark Runner** | `"wbc-bench"` (`"flash"`) | `"inherit"` (single-flight `concurrency = 1`) | Runs SWE-bench/AgentDojo/Pareto waves or `benchmarks/launches/*` harnesses serially with Metal cache cleanup; writes `results.json` + report and returns `<= 300`-token scorecard. |
| **5. Adversarial Verifier** | `"wbc-auditor"` (`"inherit"`, or `"flash_lite"` for lint/pytest-only) | `"inherit"` (structurally read-only) | Runs `VOICEFI_MOCK_AUDIO=1 VOICEFI_HEADLESS=1 WBC_TESTING=1` headless `pytest` + `ruff` + math/security checks; returns `PASS/FAIL` + `file:line` defects (`<= 300` tokens). |

---

## 2. Mandatory Execution & Isolation Guardrails

1. **Complete Audio Silence During Background Subagents:** Never trigger TTS chimes or partial speech while subagents run; speak/report only once the root plan finishes.
2. **Dirty-Tree Overwrite Guard (`git status --porcelain`):**
   - **Clean Tree (Parallel Slices):** Dispatch concurrent `wbc-builder` workers with `Workspace: "share"` (or `"branch"`).
   - **Sequential Phases or Dirty Tree (uncommitted/untracked files exist):** **NEVER** use `Workspace: "branch"` or `"share"` on a dirty tree (which branch from `HEAD` and risk clobbering uncommitted edits on merge). Use `Workspace: "inherit"` with **strict disjoint file ownership** (explicitly list allowed files in each prompt; `wbc-builder` forbids `git checkout/restore/reset/clean/stash`).
   - **Shared Entrypoint Check:** Before editing shared files (`cli.py`, `immune.py`, `brief.py`), check `find . -mmin -2` so concurrent threads don't collide.
3. **Concurrency Cap:** Maximum **3 concurrent subagents** at once to avoid CPU/RAM contention and API rate limits.
4. **Local Metal vs. Cloud Subagent Division of Labor:**
   - **Pre-Subagent Bypass (`$0` Local Metal):** For 1-file surgical edits or lint fixes when local Metal (`:9380` / `:9379` / `:11434`) is warm, invoke `body implement` (`whole_body_compute.local.implementer`) or `body loop` (`whole_body_compute.local.agent_loop`) directly instead of spawning a cloud subagent.
   - **Inside Cloud Subagents:** Always write code via native `edit_file` (never double-infer by shelling out to a local LLM for edits), while offloading input compression (`body scout`, Organ 05 Immune AST Symbol Maps) and verification (`scripts/local_qa.py`, headless `pytest`, `ruff`) locally.

---

## 3. Multi-Stage `run_workflow` Quartet Pipeline (`3+` Stages)

When chaining `3+` scripted stages (`parallel(wbc-scout) -> wbc-builder -> [wbc-bench] -> wbc-auditor`) without intermediate root-orchestrator wakeups, invoke `run_workflow` with `ScriptPath="<repo_root>/scripts/workflows/wbc_phased_build.py"` and pass `Args`:
- `goal` (`str`), `scout_targets` (`list[str]`), `builder_phases` (`[{"role", "files", "prompt", "model"}]`), optional `parallel_builders` (`bool`, requires clean tree + disjoint `files`), optional `bench` (`{"role", "output_path", "prompt"}`), and optional `audit` (`{"model": "inherit" | "flash_lite"}`).

---

## 4. Hybrid Telemetry, `HybridRouter` Thresholds & Playbooks (Load on Demand)

For `VOICEFI_PIPELINE_ID` tracing, `HybridRouter` Unified RAM tier cutoffs (`70B` → `32B/26B` → `7B` → `1.5B`), `local_qa.py` scorecard sync, and Multi-Surface / Mutex Debugging recipes, read [`./references/hybrid_telemetry_and_recipes.md`](./references/hybrid_telemetry_and_recipes.md).
