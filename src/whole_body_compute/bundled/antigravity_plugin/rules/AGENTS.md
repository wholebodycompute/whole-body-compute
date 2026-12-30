# Whole Body Compute Subagent Auto-Delegation Rules

Keep the root orchestrator context lean (`<35K` tokens) by delegating multi-file phases, broad recon, benchmarks, and verification gates to named subagents:

1. **Phased Plans & `4+` File Builds (`wbc-builder`):**
   - Delegate each self-contained plan phase - or `<=3` parallel disjoint file slices - to `wbc-builder` (`Model: "inherit"` when the root model is already Helium/lightweight; `Model: "Gemini Helium (Medium)"` when the root model is Carbon/heavy, or set `WBC_SUBAGENT_MODEL` to override).
   - Check `git status --porcelain` first: use `Workspace: "inherit"` with explicit allowed-file lists for sequential phases (`Phase 1 -> Phase 2`) or dirty trees; use `Workspace: "share"` only for parallel builders on a clean tree. Use `run_workflow` (`scripts/workflows/wbc_phased_build.py`) for `3+` scripted stages.
2. **Broad Recon (`wbc-scout`):**
   - Spawn `wbc-scout` (`Model: "flash_lite"`, `Workspace: "inherit"`) when exploring `4+` unfamiliar files, tracing contracts across `2+` repos, or sweeping web/competitor/launch sources (fan out `2+` unrelated recon domains in parallel so each stays `<=180` words / `<=300` tokens).
3. **Benchmarks & A/B Waves (`wbc-bench`):**
   - Spawn a **single** `wbc-bench` (`Model: "Gemini Helium (Medium)"`, `Workspace: "inherit"`, concurrency `= 1` to avoid GPU/CPU contention) when running SWE-bench/AgentDojo/CyberSecEval/OS-Harm/Pareto waves, MeMo QLoRA/fine-tuning runs, `shadow_ledger` / Tool-Usage Shadow Suites, Metal microbenchmarks, or `benchmarks/launches/*` counter-plays. Never use `"flash_lite"` as its driver (it breaks zero-polling discipline on long-running async waves and can fabricate results). Zero root polling: never run `schedule` or `manage_task` polling loops on `carbon`/`helium`/`hydrogen`.
4. **Verification Gates (`wbc-auditor`):**
   - Spawn `wbc-auditor` (`Model: "inherit"` when root is Helium/lightweight, `"Gemini Helium (Medium)"` when root is Carbon/heavy, or `"flash_lite"` for simple lint/pytest-only checks) before closing `4+`-file refactors, benchmark reports, or releases.
5. **Local Background Edits (`wbc-local-coder`):**
   - Spawn a **single** `wbc-local-coder` (`Model: "inherit"` when the root model is Helium/lightweight, `"Gemini Helium (Medium)"` when the root model is Carbon/heavy, `Workspace: "inherit"`, concurrency `= 1`) for well-scoped 1-file background edits via `body implement --model-coder auto` across available local backends (Ollama `:11434`, `:8080`, or `:9379`, `$0.00`). Never use `"flash_lite"` as its driver (to preserve single-flight async discipline on local coding endpoints).
6. **Mandatory Local Metal Scout, Loop & Fast-Path Rules:**
   - Never spawn subagents for `1-3` file surgical edits, quick lookups, or live `body eyes` / `body hands` actions.
   - **Avoid generic `TypeName: "self"` with `Model: "inherit"`:** Route to `wbc-scout` / `wbc-builder` / `wbc-auditor` / `wbc-bench` / `wbc-local-coder` (`[keep-self]`/`[frontier]` only when explicitly required).
   - **Local Scout (`>800L` / multi-file / logs, `$0.00` on `:9379`):** Before paging `>800L` files or running a 2nd `rg` in the same dir, call `local_scout` MCP (`whole-body-compute-plugin_local_agents`) or `body scout`.
   - **Local Test-Fix Loop (`body loop`):** After `2` consecutive failing `pytest`/`ruff` fix attempts on the same target, run `body loop "<fix objective>"` (`:9379`, `$0.00`).
   - Never trigger TTS/speech while subagents run.
