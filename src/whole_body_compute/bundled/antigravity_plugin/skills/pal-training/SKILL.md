---
name: pal-training
description: Record and compile desktop/web workflow demonstrations ("watch me do this", "Hey Pal, start training") into scripts or `.skill.zip` bundles. Don't use for cron reminders (use automation).
---

# Pal Training & Teach-by-Showing (`pal-training`)

Guides a human from a **20-second spoken + GUI demonstration** to a **deterministic workflow recipe, lowered Tier 0/1/1.5 program, or portable `.skill.zip` bundle** - orchestrated across Whole Body Compute's **5 Core Organs**:

- **01 Heart & 02 Brainstem**: Hardware health (`body doctor`) & local compilation (`PalWorkflowCompiler`).
- **03 Eyes & Hands**: `<5ms` PyObjC `AXUIElement` Foveal DOM target resolution + passive Quartz click/keystroke tap + VoiceFi narration alignment (`:5141`) + optional Screenpipe OCR (`:3030`).
- **04 Hippocampus**: Denoises jitter, extracts dynamic parameters, and saves `recipes/*.yaml`.
- **05 Immune System**: Enforces the Auth-Pause Blindfold, Hoare `{P} C {Q}` contracts, and closed-loop `PalWorkflowHarness` replay.

---

## Step 1: Pre-Flight & Auth Boundary Check

Verify local organs/daemons before asking the user to demonstrate (or run [`./scripts/verify_environment.py`](./scripts/verify_environment.py)):

```bash
# 1. Verify Whole Body Compute CLI & 5-Organ health (install if missing):
command -v body >/dev/null 2>&1 || curl -fsSL https://wholebodycompute.com/begin | sh
body doctor

# 2. Optional: Check VoiceFi Pal HUD (:5141) & Screenpipe OCR (:3030):
curl -sf http://localhost:5141/api/pal/training/status >/dev/null || true
curl -sf "http://localhost:3030/search?limit=1" >/dev/null || true
```

- **Auth-Pause Blindfold (Mandatory Security Rule):** Never record passwords, 2FA codes, or API keys. If a target app requires login, instruct the user: *"Say `'Pause for authentication'`, log in, and say `'Authenticated'` once on the dashboard."*

---

## Step 2: Coach a 20-Second "Show & Tell" Demonstration

Give the user 3 short bullets to record the task:

1. **Start Recording:**
   - Say aloud: **`"Hey Pal, start training <Workflow Name>"`** (or `curl -X POST http://localhost:5141/api/pal/training/start`, or use `PalTrainer` below).
   - A **Crimson Red Border (`#FF2A2A`)** frames the display and a floating checklist HUD (`● REC`) opens top-right (`http://localhost:5141/training`).
2. **Click & Narrate Semantic Intent (Eyes + Ears Together):**
   - Speak *what* is a dynamic variable vs. constant: *"Select the active customer ID here, then click Export CSV and wait 2 seconds for confirmation."*
3. **Stop & Save:**
   - Say **`"Stop training"`** (or click **✓ Save Workflow** on the HUD). Saved to `~/.whole_body_compute/workflows/` (or `recipes/`).

### Python API (Direct Session Control & Replay)
```python
from whole_body_compute.integrations.pal_trainer import PalTrainer
from whole_body_compute.integrations.pal_harness import PalWorkflowHarness

trainer = PalTrainer(workflow_name="Export Client Report")
trainer.start()
# ... user demonstrates task ...
recipe = trainer.finish(optimize=True)

result = PalWorkflowHarness().execute_recipe(recipe, parameters={"client_id": "10492"})
assert result.success
```

---

## Step 3: Export as a Portable Skill Bundle or Lower to Code

### Option A: Export Portable Local + Cloud Skill Bundle (`.skill.zip`)
```bash
# Export an existing recipe into .agents/skills/<slug>/ + .skill.zip:
body skills export <recipe_name_or_yaml_path>

# Or promote a discovered habit candidate and export in one step:
body candidates --promote <candidate_id> --as-skill
```
Produces `.agents/skills/<slug>/{SKILL.md, recipe.yaml, scripts/run.py}` (zero cloud vision tokens locally) plus `<slug>.skill.zip` for 1-click upload to Claude Duet / headless Linux cloud bots. *(Note: Community tier `$0/mo` includes unlimited `body eyes`/`hands`, dry-runs, and 1 portable export; Pro `$29/mo` via `body license --activate <KEY>` unlocks unlimited compiler passes & `.skill.zip` exports.)*

### Option B: Zero-Token Desktop Flow Compiler (`body train compile / run / export`)
When an AI agent (via `body eyes` + `body hands`) or `PalWorkflow` YAML completes a repeatable macOS GUI task, lower it into a portable `.wbc/flows/<name>.json` spec or standalone Python script (`0` LLM tokens, `$0.00`/run):
```bash
# 1. Compile agent transcript, shell log, or PalWorkflow YAML -> .wbc/flows/<name>.json
body train compile <transcript_or_log> --name email-otp

# 2. Replay deterministically (local or remote Mac over multiplexed SSH ControlMaster)
body train run email-otp --activate --var-env otp_code=OTP_SECRET --json
body train run email-otp --host old-laptop --var-env license_key=WBC_UAT_LICENSE_KEY --json

# 3. Emit compact live AX candidate capsule for 1-turn self-healing when UI selectors drift
body train run email-otp --heal-capsule

# 4. List flows or export a zero-dependency standalone Python script
body train list
body train export email-otp -o scripts/flow_email_otp.py
```

### Option C: Strength-Reduction Lowering & Hoare `{P} C {Q}` Contracts
When compiling a raw demonstration into a standalone production script (Tier 0 Local Python, Tier 1 REST API, Tier 1.5 Playwright DOM, or Tier 2 `AXUIElement`) or scheduling recurring batches, read [`./references/compiler_and_contracts.md`](./references/compiler_and_contracts.md) and reference [`./examples/billcom_invoice_tier1.py`](./examples/billcom_invoice_tier1.py).
