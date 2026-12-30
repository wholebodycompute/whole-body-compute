---
name: local-qa
description: Audit git diffs, run targeted ruff + pytest gates, and synthesize unit tests locally (`scripts/local_qa.py`). Don't use for chaos testing (use local-uat).
---

# 🧪 Local-QA: On-Device Verification, Diff Auditing & Test Synthesis

The **`local-qa`** skill serves as the on-device test gatekeeper and quality auditor. It ingests thousands of lines of raw test runner outputs, compiler errors, and lint traces in unified memory (sub-0.2ms latency), validates git diffs before merging, synthesizes missing unit tests locally on Apple Silicon Metal GPU, and generates a structured scorecard to `.agents/QA_AUDIT.md`.

Use this skill whenever:
- You need to verify a pending git diff for syntax errors, typing mismatches, or regression risks before cloud acceptance.
- You have large test suites (`pytest`) or lint runs (`ruff check`) producing massive output that would blow out cloud context.
- You want to synthesize targeted unit test cases for newly added functions or uncovered branches.
- You want to benchmark on-device inference speed, RAM ingress, or WAN transfer deltas with zero cloud API token cost.

---

## ⚡ Architecture: The 5-Stage Verification Gate

```
Pending Git Diff (Working Tree, Staged, or Revision Range)
         │
         ▼ (<0.2 ms Unified Memory Ingress)
┌────────────────────────────────────────────────────────┐
│  Stage 1: ThermalSupervisor Telemetry Guard            │  --> Verifies pmset -g therm is NORMAL/FAIR
│           (wait_if_throttled)                          │      and free unified RAM >= 4.0 GB
└──────────────────────────┬─────────────────────────────┘
                           │
                           ▼
┌────────────────────────────────────────────────────────┐
│  Stage 2: Fast Linter Gate (`uvx ruff check`)          │  --> Lints only modified Python files in diff
└──────────────────────────┬─────────────────────────────┘
                           │
                           ▼
┌────────────────────────────────────────────────────────┐
│  Stage 3: Targeted Unit Tests (`uv run pytest`)        │  --> Runs targeted test suite with --maxfail=3
└──────────────────────────┬─────────────────────────────┘
                           │
                           ▼
┌────────────────────────────────────────────────────────┐
│  Stage 4: On-Device Model Audit & Test Synthesis       │  --> Ollama (qwen2.5-coder:1.5b, gemma2:2b)
│           (Risk Assessment, Edge Cases, Test Code)     │      performs deep code review & test synthesis
└──────────────────────────┬─────────────────────────────┘
                           │
                           ▼
┌────────────────────────────────────────────────────────┐
│  Stage 5: Scorecard Emission (`.agents/QA_AUDIT.md`)   │  --> Emits actionable markdown report;
└────────────────────────────────────────────────────────┘      Antigravity inspects ONLY the scorecard
```

---

## 🛠️ How to Trigger

### 1. Whole Body Compute Verification Gate (`ruff` + `pytest` + `daily_efficiency_audit.py`)
Run directly via `uv run`:

```bash
# 🔍 Fast syntax, undefined-symbol, and import gate on modified Python modules
uv run ruff check --select E9,F63,F7,F82,F811 src/ tests/

# 🧪 Run headless, zero-audio unit test suite on affected modules
VOICEFI_MOCK_AUDIO=1 VOICEFI_HEADLESS=1 uv run pytest tests/ -k "<target_area>" -q

# 📊 Generate deterministic 24h BBB + Cognitive Sentry + DotMemory efficiency scorecard
uv run python scripts/daily_efficiency_audit.py

# 📋 Optional (VoiceFi workspace): Run dedicated git-diff QA auditor if present in workspace
test -f scripts/local_qa.py && uv run python scripts/local_qa.py --staged
```

### 2. High-Level `body` CLI & Benchmark Harnesses
```bash
# 📊 Check 5-Organ anatomical health, local Metal readiness, and thermal/RAM headroom
body doctor

# 📈 Inspect consolidated KPI scorecard (Turn Inflation, CSI, BBB Shield, Local %, Attempt-#1 FTR)
body scorecard

# 🔍 Benchmark unified memory vs cloud ingress (~/.whole_body_compute/benchmarks.json)
uv run python -m whole_body_compute.local.benchmark

# 🤖 Trigger an autonomous local repair loop on lint or test failures
body loop "Fix ruff lint errors and missing type annotations in src/whole_body_compute/local/scout.py" --max-turns 5

# 🏟️ Run the 4-Way WBC Head-to-Head Benchmark Arena
body arena
```

---

## 📊 Scorecard Output (`.agents/QA_AUDIT.md`)

When `local_qa.py` completes, it generates a comprehensive verification scorecard containing:
1. **Model & Hardware Metadata**: Model identifier (e.g. `qwen2.5-coder:1.5b`), inference duration, and local tokens processed ($0 cloud spend).
2. **Automated Test Gates**: Status of `ruff` lint check and `pytest` test run.
3. **Architectural Review & Risk Assessment**: Risk classification (`Low`, `Medium`, `High`).
4. **Edge Cases & Vulnerabilities**: Boundary conditions, unhandled exceptions, and concurrency concerns.
5. **Proposed Missing Unit Test Cases**: Complete copy-pasteable `def test_*` functions ready to paste into `tests/`.

---

## 🛡️ Guardrails & Best Practices

1. **Hardware Telemetry Check**: `local_qa.py` invokes `default_supervisor.wait_if_throttled(poll_interval=2.0, max_wait=10.0)` before executing tests or inference. If the machine is experiencing heavy thermal pressure (`pmset -g therm`) or unified memory is below 4.0 GB, it pauses execution until nominal.
2. **Deterministic Pre-Commit Gate**: Always run `uv run python scripts/local_qa.py --staged` before submitting a pull request or finalizing a multi-file refactor.
3. **Escalation Protocol**: If local tests fail and cannot be repaired within 3 autonomous turns, inspect `.agents/QA_AUDIT.md` and escalate the minimal failing test reproduction to the cloud orchestrator.
