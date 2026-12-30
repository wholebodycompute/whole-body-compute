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
| **T2 Feature** | `4-8` files (`1-2` phases) | Yes or multi-module | Check before `Workspace` choice | Cross-module feature, CLI/hook/test slice | Structured `T2` plan + `wbc-builder` + `wbc-auditor` |
| **T3 Autonomous Epic** | `9+` files (`3+` phases) | Likely (`<=750L` ratchet) | Requires `Phase 0` barrier if dirty | Multi-organ, open-core export, or benchmark wave | Canonical `T3` plan + `body plan register` + `body flush` checkpoints |

## 2. WBC Tool & Subagent Routing Rules

- **Symbol & Doc Lookup:** Run `uv run body memory --where <symbol>` (or `--docs "<query>"`) before broad `rg` sweeps.
- **Monster Files (`>800L`) & Multi-File Recon:** Always pre-digest via `local_scout` (`slices: ["path.py:Symbol"]` or `target` + `query`, `$0.00` on `:9379`) or `wbc-scout` (`Model: "flash_lite"`, `Workspace: "inherit"`) before `read_file`.
- **Test-Fix Loop (`body loop`):** After `2` consecutive failing `pytest`/`ruff` fix attempts on the same target, run `uv run body loop "<fix objective>"` on local Metal (`:9379`, `$0.00`) instead of multi-turn cloud retries.
- **1-File Leaves (`wbc-local-coder`):** Route well-scoped single-file edits to `wbc-local-coder` (`Model: "flash"`, `Workspace: "inherit"`, concurrency `= 1`) via `:8080` (`$0.00`).
- **Multi-File Phases (`wbc-builder`):**
  - Check `git status --porcelain` first.
  - Use `Workspace: "share"` **only** on clean git trees for parallel disjoint file slices.
  - Use `Workspace: "inherit"` with explicit disjoint `Allowed-Files` lists on dirty trees or sequential phases (`Phase 1 -> Phase 2`).
  - Default `Model: "flash"` (or `"inherit"` when root is already Helium/Neon).
- **Benchmarks (`wbc-bench`):** Single-flight (`concurrency = 1`), `Model: "flash"` (never `"flash_lite"`), `Workspace: "inherit"`. Zero root polling.
- **Verification Gate (`wbc-auditor`):** Required before closing any `4+`-file (`T2`/`T3`) build or benchmark report.
- **Core Package Ratchet (`src/whole_body_compute/`):** Enforce the `<=750L` module ratchet on new/split files and run `uv run python scripts/export_open_core.py --dry-run` when touching `src/whole_body_compute/` or packaging boundaries.

## 3. Deterministic `body flush` Triggers

Run `uv run body flush` (or checkpoint to a fresh session) whenever **any** of the following triggers fire:
1. **Scale Threshold:** Plan spans `3+` phases, touches `9+` files, or root context exceeds `>35K` tokens.
2. **Model Right-Sizing Switch:** Transitioning from frontier planning (`Neon` / `Carbon`) to execution (`Helium` / `flash`) or vice versa.
3. **Dirty-Tree `Phase 0` Barrier:** `git status --porcelain` has unrelated dirty changes before a `T2`/`T3` build - isolate or commit/checkpoint `Phase 0` first, then flush before `Phase 1`.

## 4. Canonical `T2` and `T3` Plan Templates

Every `T2` and `T3` plan MUST include `Tier`, `Phase / Subagent / Model / Allowed-Files Table`, `Verification Gate`, and `Flush Policy`.

### T2 Feature Plan Template

```markdown
# <Feature Name>

**Tier:** T2 Feature
**Git Tree:** <clean | dirty (Phase 0 isolated)>

## Phase / Subagent / Model / Allowed-Files Table

| Phase | Subagent | Model | Workspace | Allowed-Files (Strict) | Goal |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 0 (if needed) | `wbc-scout` | `flash_lite` | `inherit` | Read-only | Trace contracts & `>800L` slices |
| 1 | `wbc-builder` | `flash` | `inherit` (or `share` if clean parallel) | `src/...`, `tests/...` | Implement feature + unit tests |
| 2 | `wbc-auditor` | `flash` | `inherit` | Read-only | Final pytest, ruff, diff audit |

## Verification Gate
- `VOICEFI_MOCK_AUDIO=1 VOICEFI_HEADLESS=1 WBC_TESTING=1 uv run pytest <targets> -q --tb=short`
- `uv run ruff check --output-format=concise <touched_files>`
- If `src/whole_body_compute/` touched: `uv run python scripts/export_open_core.py --dry-run`

## Flush Policy
- Flush if context exceeds `35K` tokens or a `Phase 0` dirty-tree barrier is required.
```

### T3 Autonomous Epic Plan Template

```markdown
# <Epic Name>

**Tier:** T3 Autonomous Epic
**Pipeline Sync:** `uv run body plan register <plan.md>` (inserts item + phases into `.agents/state.db` and regenerates short views)

## Phase / Subagent / Model / Allowed-Files Table

| Phase | Subagent | Model | Workspace | Allowed-Files (Strict) | Goal |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 0 | `root` / `wbc-scout` | `flash_lite` | `inherit` | Read-only | Dirty-tree barrier + monolith `local_scout` |
| 1 | `wbc-builder` | `flash` | `inherit` | `<disjoint slice 1>` | Core contracts & implementation |
| 2 | `wbc-builder` | `flash` | `inherit` | `<disjoint slice 2>` | Integration, CLI, & tests |
| 3 (opt) | `wbc-bench` | `flash` | `inherit` | `benchmarks/...` | Single-flight empirical benchmark |
| 4 | `wbc-auditor` | `flash` | `inherit` | Read-only | Full verification & invariant audit |

## Verification Gate
- Per-phase: `VOICEFI_MOCK_AUDIO=1 VOICEFI_HEADLESS=1 WBC_TESTING=1 uv run pytest <phase_tests> -q --tb=short && uv run ruff check <phase_files>`
- Epic close: `wbc-auditor` PASS + `<=750L` ratchet check + `uv run python scripts/export_open_core.py --dry-run` (if `src/whole_body_compute/` touched)

## Flush Policy
- Mandatory `uv run body flush` after `Phase 0` (dirty-tree barrier or Neon->Helium switch), between `3+` phases, or whenever root context >`35K` tokens.
```

## 5. `T3` SQLite Work-State Lifecycle (`.agents/state.db`)

Do not manually edit `.agents/ACTIVE_PIPELINES.md` or `.agents/ROADMAP.md` (both are generated read-only views). Drive the entire lifecycle via `body plan` and `body commit`:

- **Register (`T3` epic start):** `uv run body plan register <plan.md>` inserts the item and its phases directly into `.agents/state.db` and regenerates the short views.
- **Phase transitions:** Run `uv run body plan advance <id>` or `uv run body plan done <id> [--phase N] [--ref SHA]` as each phase finishes so `uv run body plan next --json` stays accurate for `/next` and `/catchup`.
- **Flush checkpoints:** When `body flush` triggers (dirty-tree barrier, `>35K` context, or model switch), the fresh session pulls active goals straight from `get_capsule_goals()` instead of re-reading long plan docs.
- **Commit-to-plan closeout:** Tag commits with `[<item-id>]` or `closes <item-id>` so `body commit` reconciles them against `.agents/state.db` and auto-updates/closes finished items.
