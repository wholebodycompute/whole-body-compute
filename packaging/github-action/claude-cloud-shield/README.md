# Whole Body Compute - Claude Cloud Shield (`claude-cloud-shield`)

Drop-in 2-line composite GitHub Action that wraps `anthropics/claude-code-action` or headless `claude -p` CI runners with **Whole Body Compute** Organ 05 Blood-Brain Barrier hooks (`body begin --ci`), 0-use MCP schema pruning, and secret-redacted FinOps receipts in `$GITHUB_STEP_SUMMARY`.

## 2-Line Setup (Alongside `anthropics/claude-code-action`)

```yaml
- uses: wholebodycompute/whole-body-compute/packaging/github-action/claude-cloud-shield@main
  with:
    prune-unused-mcp: true
    post-pr-finops-receipt: true

- uses: anthropics/claude-code-action@v1
  with:
    anthropic_api_key: ${{ secrets.ANTHROPIC_API_KEY }}
```

## Inputs

| Input | Default | Description |
| :--- | :--- | :--- |
| `prune-unused-mcp` | `"true"` | Prune dormant 0-use MCP server schemas before Claude Code starts |
| `post-pr-finops-receipt` | `"true"` | Append a `redact_secrets()`-filtered Markdown FinOps receipt to `$GITHUB_STEP_SUMMARY` |
| `python-version` | `"3.12"` | Python version passed to `actions/setup-python@v5` (`"system"` to skip) |
| `wbc-extras` | `""` | Optional comma-separated extras for `whole-body-compute` |
| `transcript-dir` | `""` | Optional directory of Claude Code JSONL transcripts for bloat + Tier 0/1 lowering detection |
| `workspace` | `${{ github.workspace }}` | Target repository workspace directory |
| `dry-run` | `"false"` | Preview hook wiring and receipt output without modifying files |

## Outputs

| Output | Description |
| :--- | :--- |
| `receipt-path` | Path to `.agents/ci_finops_receipt.json` |
| `hooks-wired` | `"true"` when Organ 05 `PreToolUse` / `PostToolUse` hooks are active |
| `mcp-tokens-saved` | Turn-0 MCP schema tokens saved per session |
| `elapsed-ms` | `body begin --ci` startup latency in milliseconds |
| `summary-written` | `"true"` when `post_receipt.py` appended the FinOps receipt to `$GITHUB_STEP_SUMMARY` |

## Security & Secret Redaction

- All action inputs are passed via `env:` (zero `${{ inputs.* }}` interpolation inside `run:` shell scripts).
- `post_receipt.py` filters every Markdown receipt and JSON artifact through `whole_body_compute.redaction.redact_secrets()` (with a built-in stdlib regex fallback) before appending to `$GITHUB_STEP_SUMMARY`, and refuses symlinked targets.
- Audit your own CI logs locally or model team ROI:
  - `curl -sSL https://wholebodycompute.com/audit/cloud | python3`
  - `https://wholebodycompute.com/roi`
