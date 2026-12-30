# PalCompiler Lowering, Screenpipe Fusion & Hoare Contracts

Detailed Phase 3–5 reference for compiling human demonstrations into deterministic Tier 0/1/1.5 programs and scheduled jobs.

---

## 1. Multimodal Fusion & Screenpipe Cross-Referencing

When a recording session finishes, cross-reference both event streams to extract SSA variables (`$order_ids`, `$quantities`, `$dates`, `$memo_blocks`):

1. **Inspect Spoken & AX Process Traces:**
   - Read `~/.whole_body_compute/training_data/pal_spoken_processes.jsonl` (latest record).
   - Read `~/.whole_body_compute/workflows/<slug>.yaml` or `~/.whole_body_compute/recipes/<slug>.yaml`.
2. **Screenpipe OCR Fallback for On-Screen Generated IDs:**
   - When an ID is rendered on screen (e.g., a newly created invoice number or modal banner) without being copied to the clipboard (`Cmd+C`), query Screenpipe's local OCR index:
   ```bash
   curl -s "http://localhost:3030/search?limit=5&content_type=ocr&app_name=<TargetApp>"
   ```

---

## 2. Strength-Reduction Hierarchy (Lowering GUI Clicks to Code)

Never leave an automation as brittle coordinate clicks (`Tier 3`). Lower every step as far up this table as possible:

| Target Tier | When to Use | Output Format |
| :--- | :--- | :--- |
| **Tier 0 (Local)** | Database lookups, file parsing, regex, CSV generation | Pure Python function using local filesystem / SQLite |
| **Tier 1 (Headless API)** | SaaS services with REST/GraphQL APIs (Bill.com, Slack, Drive, GitHub) | Python `requests` / `httpx` script with `.env` / Keychain credentials |
| **Tier 1.5 (Active DOM)** | Web apps without public APIs, running in an authenticated browser | Playwright script / Chrome DevTools Protocol (CDP) |
| **Tier 2 (Semantic AX)** | Native macOS desktop apps with Accessibility trees | PyObjC `AXUIElement` selectors / AppleScript (`OrganEyes.drive`) |

See [`../examples/billcom_invoice_tier1.py`](../examples/billcom_invoice_tier1.py) for a complete Tier 1 lowered reference implementation.

---

## 3. Hoare Logic `{P} C {Q}` Contract Requirements

Every lowered workflow program must enforce 4 invariants:

1. **Precondition Gate `{P}`:** Verify input availability, auth/session token validity, and non-empty work batch before mutating anything.
2. **Idempotent Mutation:** Deduplicate by natural key (e.g., order/invoice ledger) to prevent double-invoicing or duplicate uploads on retry.
3. **Postcondition Read-Back `{Q}`:** Read back the remote or local resource to confirm creation and payload parity.
4. **Local State Reconciliation:** Update internal registries, SQLite WAL ledgers, and audit logs.

---

## 4. Scheduling & Supervised Deployment

Deploy verified workflows to an autonomous or human-gated trigger:

1. **Scheduled Cron / `launchd` Batch:**
   ```text
   0 16 * * 5 /path/to/.venv/bin/python /path/to/script.py
   ```
   *(Or recommend Antigravity's `/schedule` command for recurring agent runs.)*
2. **Human-in-the-Loop Slack Review (Hermes / SuperAgent):**
   - Post a preview summary card (*"8 orders ready (\$3,160.00). Reply `approve` to execute"*) and run inside an APFS CoW sandbox only upon approval.
3. **LocalBench SMB Regression Gate:**
   - Append a test case to `localbench_smb_v1.jsonl` so nocturnal `body sleep` verifies reliability across model updates.
