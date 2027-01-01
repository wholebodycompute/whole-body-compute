---
name: wbc-plan
description: Right-size engineering plans (T0-T3) with WBC tool routing, subagent/model tables, verification gates, and deterministic body flush checkpoints.
---

# WBC Right-Sized Planning Standard (T0-T3)

Right-size every implementation plan to its actual blast radius before writing code or spawning subagents.

## 1. Sizing Matrix (T0-T3)

| Tier | File Count | `>800L` Monolith Touch | `git status --porcelain` | Surface Blast Radius | Execution Mode |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **T0 Micro** | `1` file | No | Any | Single symbol, doc, or config tweak | Direct edit in root; no plan artifact, no subagent |
| **T1 Surgical** | `1-3` files | Optional (use `local_scout`) | Clean or isolated | Single module + targeted unit test | Direct edit or 1 `wbc-local-coder` leaf; inline checklist |
| **T2 Feature** | `4-8` files (`1-2` phases) | Yes or multi-module | Check before `Workspace` choice | Cross-module feature, CLI/hook/test slice | Structured `T2` plan + `body plan start` (`gemini-helium-medium`) + `wbc-builder` + `wbc-auditor` |
| **T3 Autonomous Epic** | `9+` files (`3+` phases) | Likely (`<=750L` ratchet) | Requires `Phase 0` barrier if dirty | Multi-organ, open-core export, or benchmark wave | Canonical `T3` plan + `body plan start` (`gemini-helium-medium`) + `body flush` checkpoints |

## 2. WBC Tool & Subagent Routing Rules

- **Symbol & Doc Lookup:** Run `uv run body memory --where <symbol>` (or `--docs "<query>"`) before broad `rg` sweeps.
- **Monster Files (`>800L`) & Multi-File Recon:** Always pre-digest via `local_scout` (`slices: ["path.py:Symbol"]` or `target` + `query`, `$0.00` on `:9379`) or `wbc-scout` (`Model: "flash_lite"`, `Workspace: "inherit"`) before `read_file`.
- **Test-Fix Loop (`body loop`):** After `2` consecutive failing `pytest`/`ruff` fix attempts on the same target, run `uv run body loop "<fix objective>"` on local Metal (`:9379`, `$0.00`) instead of multi-turn cloud retries.
- **1-File Leaves (`wbc-local-coder`):** Route well-scoped single-file edits to `wbc-local-coder` (`Model: "Gemini Helium (Medium)"` or `"inherit"` on Helium roots, `Workspace: "inherit"`, concurrency `= 1`) via `:8080` (`$0.00`).
- **Multi-File Phases (`wbc-builder`):**
  - Check `git status --porcelain` first.
  - Use `Workspace: "share"` **only** on clean git trees for parallel disjoint file slices.
  - Use `Workspace: "inherit"` with explicit disjoint `Allowed-Files` lists on dirty trees or sequential phases (`Phase 1 -> Phase 2`).
  - Default `Model: "Gemini Helium (Medium)"` (or `"inherit"` when root is already Helium).
- **Benchmarks (`wbc-bench`):** Single-flight (`concurrency = 1`), `Model: "Gemini Helium (Medium)"` (never `"flash_lite"`), `Workspace: "inherit"`. Zero root polling.
- **Verification Gate (`wbc-auditor`):** Required before closing any `4+`-file (`T2`/`T3`) build or benchmark report.
- **Core Package Ratchet (`src/whole_body_compute/`):** Enforce the `<=750L` module ratchet on new/split files and run `uv run python scripts/export_open_core.py --dry-run` when touching `src/whole_body_compute/` or packaging boundaries.

## 3. Deterministic `body flush` & Execution Model Right-Sizing

Run `uv run body plan start <plan.md>` (at plan approval) or `uv run body flush` (mid-build) whenever **any** of the following triggers fire:
1. **Plan Approval Handoff (`T2`/`T3`):** Transitioning from a frontier planning thread (`Neon` / `Carbon`) to implementation - `body plan start <plan.md>` registers the plan, marks it `active`, and flushes into a fresh **`gemini-helium-medium`** execution thread automatically.
2. **Scale Threshold:** Plan spans `3+` phases, touches `9+` files, or root context exceeds `>35K` tokens.
3. **Dirty-Tree `Phase 0` Barrier:** `git status --porcelain` has unrelated dirty changes before a `T2`/`T3` build - isolate or commit/checkpoint `Phase 0` first, then flush before `Phase 1`.

**Execution Model Override:** `body plan start` defaults to `gemini-helium-medium` so you never have to switch models manually after planning on Neon/Carbon. Override only when a specific epic genuinely needs a heavier driver by setting `**Execution Model:** gemini-helium-high` (or `inherit`) in the plan header or passing `--model <id>`.

## 4. Plan Approval & Launch Contract (`Proceed` = Register + Flush)

Whenever you present a `T2` or `T3` plan artifact (`RequestFeedback: true`) and/or confirmation questions to the user:
1. **Always state the launch action explicitly** in the final line of your message:
   > *Clicking **Proceed** (or replying with your answers) will register this plan and flush to a fresh `gemini-helium-medium` implementation thread via `uv run body plan start <plan.md>` (say "build here" to stay in this thread, or specify a different model).*
2. **On user approval (`Proceed` or answers to your questions):**
   - If any user answers change the plan, update `<plan.md>` first.
   - Unless the user explicitly says *"build here"* / *"stay in this thread"* / *"skip flush"*, **do not start editing code in the planning thread** - immediately run:
     ```bash
     uv run body plan start "<plan.md>"
     ```
   - Report the registered plan ID, execution model, and clickable link to the newly spawned implementation thread, then stop.

## 5. Canonical `T2` and `T3` Plan Templates

Every `T2` and `T3` plan MUST include `Tier`, `Execution Model`, `Phase / Subagent / Model / Allowed-Files Table`, `Verification Gate`, and `Flush Policy`.

### T2 Feature Plan Template

```markdown
# <Feature Name>

**Tier:** T2 Feature
**Execution Model:** `gemini-helium-medium`
**Git Tree:** <clean | dirty (Phase 0 isolated)>

## Phase / Subagent / Model / Allowed-Files Table

| Phase | Subagent | Model | Workspace | Allowed-Files (Strict) | Goal |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 0 (if needed) | `wbc-scout` | `flash_lite` | `inherit` | Read-only | Trace contracts & `>800L` slices |
| 1 | `wbc-builder` | `Gemini Helium (Medium)` | `inherit` (or `share` if clean parallel) | `src/...`, `tests/...` | Implement feature + unit tests |
| 2 | `wbc-auditor` | `Gemini Helium (Medium)` | `inherit` | Read-only | Final pytest, ruff, diff audit |

## Verification Gate
- `VOICEFI_MOCK_AUDIO=1 VOICEFI_HEADLESS=1 WBC_TESTING=1 uv run pytest <targets> -q --tb=short`
- `uv run ruff check --output-format=concise <touched_files>`
- If `src/whole_body_compute/` touched: `uv run python scripts/export_open_core.py --dry-run`

## Flush Policy
- On **Proceed**: run `uv run body plan start <plan.md>` (registers + flushes to `gemini-helium-medium`).
```

### T3 Autonomous Epic Plan Template

```markdown
# <Epic Name>

**Tier:** T3 Autonomous Epic
**Execution Model:** `gemini-helium-medium`
**Pipeline Sync:** `uv run body plan start <plan.md>` (registers item + phases as `active` in `.agents/state.db` and flushes to fresh execution thread)

## Phase / Subagent / Model / Allowed-Files Table

| Phase | Subagent | Model | Workspace | Allowed-Files (Strict) | Goal |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 0 | `root` / `wbc-scout` | `flash_lite` | `inherit` | Read-only | Dirty-tree barrier + monolith `local_scout` |
| 1 | `wbc-builder` | `Gemini Helium (Medium)` | `inherit` | `<disjoint slice 1>` | Core contracts & implementation |
| 2 | `wbc-builder` | `Gemini Helium (Medium)` | `inherit` | `<disjoint slice 2>` | Integration, CLI, & tests |
| 3 (opt) | `wbc-bench` | `Gemini Helium (Medium)` | `inherit` | `benchmarks/...` | Single-flight empirical benchmark |
| 4 | `wbc-auditor` | `Gemini Helium (Medium)` | `inherit` | Read-only | Full verification & invariant audit |

## Verification Gate
- Per-phase: `VOICEFI_MOCK_AUDIO=1 VOICEFI_HEADLESS=1 WBC_TESTING=1 uv run pytest <phase_tests> -q --tb=short && uv run ruff check <phase_files>`
- Epic close: `wbc-auditor` PASS + `<=750L` ratchet check + `uv run python scripts/export_open_core.py --dry-run` (if `src/whole_body_compute/` touched)

## Flush Policy
- On **Proceed**: run `uv run body plan start <plan.md>` (registers + flushes to `gemini-helium-medium`).
- Mid-epic: mandatory `uv run body flush` between `3+` phases or whenever root context >`35K` tokens.
```

## 6. SQLite Work-State Lifecycle (`.agents/state.db`)

Do not manually edit `.agents/ACTIVE_PIPELINES.md` or `.agents/ROADMAP.md` (both are generated read-only views). Drive the entire lifecycle via `body plan` and `body commit`:

- **Launch (`T2`/`T3` approval):** `uv run body plan start <plan.md>` registers the item + phases as `active` in `.agents/state.db`, regenerates the short views, and flushes to a fresh `gemini-helium-medium` execution thread.
- **Register only (no flush):** `uv run body plan register <plan.md>` (or `body plan start <plan.md> --no-flush`).
- **Phase transitions:** Run `uv run body plan advance <id>` or `uv run body plan done <id> [--phase N] [--ref SHA]` as each phase finishes so `uv run body plan next --json` stays accurate for `/next` and `/catchup`.
- **Flush checkpoints:** When `body plan start` or `body flush` triggers, the fresh session pulls active goals straight from `get_capsule_goals()` and the hashed plan artifact instead of re-reading planning chatter.
- **Commit-to-plan closeout:** Tag commits with `[<item-id>]` or `closes <item-id>` so `body commit` reconciles them against `.agents/state.db` and auto-updates/closes finished items.
