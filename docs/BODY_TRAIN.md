# `body train` - Turn Any Desktop Process Into Zero-Token Code

**Train once. Replay in seconds. Pay \$0 in AI tokens.**

`body train` lets you take any repeatable macOS desktop process - testing your own app, clicking through Chrome, pulling data from Gemini or Claude Desktop, or filling out an internal tool - and compile it from a single run into deterministic, zero-LLM code powered by `body eyes` and `body hands`.

Because it targets native macOS Accessibility labels and roles (`AXButton`, `AXTextField`, `AXStaticText`) instead of brittle pixel coordinates or screenshots, compiled flows stay fast, readable, and resilient.

---

## Why It Matters (Live Empirical Proof)

On our live macOS Email OTP sign-in flow (`FirstRunSetupView`, `N=3` trials per arm, graded server-side in [LIVE_DESKTOP_UAT_AB_REPORT.md](../benchmarks/LIVE_DESKTOP_UAT_AB_REPORT.md)):

| Approach | Pass Rate | Mean Wall Time | LLM Turns | Total Tokens | Cost / Run |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Default AI** (`screencapture` + `osascript`) | 0/3 (0%) | 133.3s *(timed out)* | 6.7 | 159,180 | ∞ / pass |
| **AI + WBC** (`body eyes` + `body hands`) | 3/3 (100%) | 114.0s | 12.3 | 433,590 | ~\$0.05–\$0.45 |
| **Compiled (`body train` prototype)** | **3/3 (100%)** | **4.65s** *(24.5× faster)* | **0** | **0** | **\$0.0000** |

The workflow shift:
1. **Discover once** with an AI (or by hand) at 100% reliability.
2. **Compile to code** so every future run takes ~4–5 seconds and **0 tokens**.
3. **Self-heal only on drift** - wake the AI back up *only* if a UI change breaks a selector.

---

## Two Ways to Train a Flow

1. **AI-Trained (from an agent run):** Have an AI agent complete the task once using `body eyes` and `body hands`, then compile its verified trace into a reusable flow.
2. **Human-Trained (watch me do it):** Click through the process yourself once while `body` records semantic accessibility targets (unifying with `PalWorkflow` / `pal-training`).

Both produce the exact same portable, deterministic runner.

---

## CLI (`v1.2`)

```bash
# 1. Compile a successful agent trace into a reusable flow
body train compile <transcript_or_log> --name email-otp

# 2. Export a compiled flow into a standalone executable Python script (stdlib-only)
body train export email-otp -o scripts/flow_email_otp.py

# 3. Replay deterministically at 0 AI tokens (returns exit 0/1 + JSON receipt for CI)
body train run email-otp --activate --json

# 4. Replay on a remote Mac via multiplexed SSH ControlMaster with concealed secrets
body train run email-otp --host old-laptop --var-env license_key=WBC_UAT_LICENSE_KEY --json

# 5. List trained flows in .wbc/flows/
body train list

# 6. Self-heal when a UI update breaks a step (emits compact failure capsule for 1-turn repair)
body train run email-otp --heal-capsule
```

### Packaging & Tier Availability

- **Community (\$0)**: Unlimited `body train list`, unlimited local `body train run` (including `--heal-capsule`), **1 free** `body train compile`, **1 free** `body train export`, and unlimited `--dry-run` previews.
- **Pro (\$29/mo)**: Unlimited `body train compile` and standalone Python exports (`body train export`), plus remote multiplexed SSH execution (`--host <ssh_host>`).

### Remote SSH, Concealed Secrets & Focus Recovery (`v1.1`)

- **Remote Multiplexed Execution (`--host <ssh_host>`)**: Opens a single SSH `ControlMaster` socket, automatically wakes the remote display (`caffeinate -u`, override with `--wake` / `--no-wake`), resolves `body` remotely (or `--body-bin <path>`), and runs `http_get` against the remote Mac's loopback unless `"local": true` is set on the step.
- **Zero-Argv Concealed Secrets (`--var-env` & `"secret_vars"`)**: Pass `--var-env ENV_NAME` (maps to `{{ENV_NAME}}`) or `--var-env flow_key=ENV_NAME` (maps to `{{flow_key}}`), or list runtime-captured keys in `"secret_vars": ["otp_code"]`. Secret `paste` and `paste:{{var}}` segments inside `chain` pipe secrets over `stdin` into `NSPasteboard` with `ConcealedType` + `TransientType`, restore the prior clipboard in `finally`, reject argv-exposed ops (`type`, `click_label`), and scrub `"***"` across all receipts and heal capsules.
- **Foreground Activation (`activate_app` & `--activate`)**: Pass `--activate` (or add `{ "op": "activate_app", "settle_s": 0.25 }`) to foreground raw debug binaries by `--pid` / executable name via JXA `NSRunningApplication`, falling back to `open -a`.
- **Post-Condition Click Retries (`until_visible` / `until_hidden` + `retries`)**: Add `"retries": 1, "retry_timeout_s": 1.5, "until_hidden": "..."` (or `"until_visible": "..."`) on `click_label` / `click_id` to auto-activate and re-click when macOS swallows an inactive-window click.

---

## What It Works On

- **App QA / E2E / UAT**: Native macOS apps (SwiftUI, AppKit, Electron, Tauri) - verify buttons, disclosures, forms, login codes, and status states on every commit for \$0.
- **Repeatable Desktop Ops**: Any app on your Mac - Chrome, Gemini, Claude Desktop, Slack, Linear, Stripe, Finder, or internal web portals.

---

## Portable Flow Spec (`.wbc/flows/email-otp.json`)

Compiled flows are plain, human-editable JSON backed by `body eyes --json` and `body hands` primitives (and optionally exportable to standalone Python like [compiled_desktop_uat.py](../benchmarks/compiled_desktop_uat.py)):

```json
{
  "name": "email-otp",
  "app": "WholeBodyCompute",
  "steps": [
    { "op": "assert_visible", "text": "Email sign-in links this Mac's anonymous usage cohort" },
    { "op": "click_label", "label": "Use license key", "role": "AXButton" },
    { "op": "assert_hidden", "text": "Email sign-in links this Mac's anonymous usage cohort" },
    { "op": "click_label", "label": "Use email", "role": "AXButton" },
    { "op": "hotkey", "key": "tab" },
    { "op": "chain", "value": "hotkey:cmd+a,hotkey:backspace,paste:uat-trial@wholebodycompute.test" },
    { "op": "click_label", "label": "Send Code", "role": "AXButton" },
    { "op": "http_get", "url": "{{base_url}}/mock-inbox?email=uat-trial@wholebodycompute.test", "capture": { "otp_code": "code" } },
    { "op": "wait_for", "role": "AXButton", "text": "Verify" },
    { "op": "hotkey", "key": "tab" },
    { "op": "chain", "value": "hotkey:cmd+a,hotkey:backspace,paste:{{otp_code}}" },
    { "op": "click_label", "label": "Verify", "role": "AXButton" },
    { "op": "assert_visible", "text": "No active Pro/Team license found" }
  ]
}
```

---

## Architecture & Patent Alignment

- **Sensory & Actuation Layer**: Zero-screenshot `AXUIElement` Foveal DOM (`body eyes`), atomic paste, and compound macro chaining (`body hands`) - covered by pending U.S. & international patent applications (see [PATENTS.md](../PATENTS.md) and https://wholebodycompute.com/patents).
- **Tier 2 -> Tier 0 Lowering**: Compiling cloud/GUI agent traces into deterministic zero-LLM JSON flows and standalone Python scripts (`body train compile` / `body train export`) - see [PATENTS.md](../PATENTS.md) and https://wholebodycompute.com/patents.
- **Reverse Fault Escalation**: Escalating back to an AI agent only when a compiled selector drifts (`--heal-capsule`), then re-compiling the fix - see [PATENTS.md](../PATENTS.md) and https://wholebodycompute.com/patents.
