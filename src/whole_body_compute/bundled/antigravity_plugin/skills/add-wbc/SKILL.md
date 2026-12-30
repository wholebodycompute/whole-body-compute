---
name: add-wbc
description: Add Whole Body Compute API savings, per-feature spend categories per LLM call, prompt caching, runaway-thread guardrails, and zero-custody BYO PostHog LLM Analytics to any cloud AI app or local coding repo (defaults to direct-to-provider Mode 1 with zero third-party proxy; Mode 2 edge gateway is opt-in).
---

# Add Whole Body Compute (`add-wbc`)

Integrate Whole Body Compute into any cloud AI app (Node/TS, Python, Next.js, FastAPI, Render, Vercel, etc.) or local coding repo.

> **Security & Consent Rule:**
> - **Default to Mode 1 (Direct-to-Provider, zero third-party proxy)** so API keys and prompts never leave the user's stack.
> - **Never** route `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` through `gateway.wholebodycompute.com` (Mode 2) without the user's explicit confirmation.
> - **Zero-custody telemetry:** Never send prompt text, completions, or upstream API keys to PostHog - emit numeric tokens, latency, USD cost, cache savings, and spend-category slugs only.

---

## Step 1 - Detect Project Type & Scan LLM Call Sites

Classify the repo as:
1. **Cloud AI App** - uses Anthropic (`@anthropic-ai/sdk`, `anthropic`, `api.anthropic.com`) or OpenAI (`openai`, `api.openai.com`).
2. **Local Coding Repo** - no cloud LLM SDK calls.
3. **Both** - cloud AI app built with a local coding agent.

For Cloud AI Apps, list each LLM call site (`file:line`, function/route, model, and whether `messages[]` is bounded).

---

## Step 2 - Propose Spend Categories & Confirm Mode

Assign every LLM call site a concise, lowercase **spend category** (`[a-zA-Z0-9._-]{1,64}`), e.g., `captions`, `reel-hooks`, `script-polish`, `coach-chat`, `content-classify`.

Unless the user already specified a mode, show the proposed category table and confirm:
- **Mode 1 (Default - Direct-to-Provider, Zero Proxy):** Traffic stays direct to `api.anthropic.com` / `api.openai.com`. Drops in a tiny helper (`wbcFinOps.ts` or `wbc_finops.py`) that injects Anthropic `cache_control: { type: "ephemeral" }` in-app, computes exact cost/savings, and emits numeric `$ai_generation` events directly to the user's own PostHog (`https://us.i.posthog.com` or `https://eu.i.posthog.com`).
- **Mode 2 (Opt-In - Managed or Self-Hosted WBC Edge Gateway):** Routes via `https://gateway.wholebodycompute.com` (or a self-hosted copy of `workers/finops_edge_proxy/src/index.js`) with `x-wbc-license`, `x-wbc-task`, optional `x-wbc-client` / `x-wbc-user`, and optional `x-wbc-posthog-key` + `x-wbc-posthog-host` (strictly `https://us.i.posthog.com` or `https://eu.i.posthog.com`). Always falls back directly to upstream when `WBC_LICENSE_KEY` is unset.

---

## Step 3 - Wire the Chosen Mode

### Mode 1 (Direct-to-Provider)
- Create a zero-dependency helper (`src/wbcFinOps.ts` or `wbc_finops.py` - see canonical snippets in `site/apisavings.md`) providing:
  - `cachedSystemBlock(staticPrompt)` -> `[{ type: "text", text: staticPrompt, cache_control: { type: "ephemeral" } }]`
  - `trackAnthropicUsage({ task, model, usage, latencyMs, userId, client })` -> fail-open POST to `${posthogHost}/capture/` (`$ai_generation` with `$ai_provider`, `$ai_model`, `$ai_input_tokens`, `$ai_output_tokens`, `$ai_cache_creation_input_tokens`, `$ai_cache_read_input_tokens`, `$ai_latency` in seconds, `$ai_input_cost_usd`, `$ai_output_cost_usd`, `$ai_total_cost_usd`, `$ip: null`, `wbc_user` or `$process_person_profile: false`, `wbc_client`, `wbc_task`, `wbc_spend_category`, `wbc_cost_usd`, `wbc_baseline_cost_usd`, `wbc_cache_savings_usd`, `wbc_latency_ms`, `wbc_pricing_fallback`, `wbc_pricing_match`, `wbc_zero_custody: true` + a deduped 1x `console.warn`/`stderr` log when `wbc_pricing_fallback` is `true`; zero network calls to WBC).
  - Normalize `WBC_POSTHOG_HOST` with `.toLowerCase().replace(/\/+$/, "")` / `.lower().rstrip("/")` and strictly allow only `https://us.i.posthog.com` and `https://eu.i.posthog.com`.

### Mode 2 (Opt-In WBC Edge Gateway)
- Route `baseURL` to `WBC_GATEWAY_URL || "https://gateway.wholebodycompute.com"` **only** when `WBC_LICENSE_KEY` is set; otherwise return direct upstream URL with `{}` headers.
- Attach `x-wbc-license`, `x-wbc-task`, optional `x-wbc-client`, `x-wbc-user`, and (when `WBC_POSTHOG_KEY` is set) `x-wbc-posthog-key` + strict US/EU `x-wbc-posthog-host`.
- URL-prefix alternative when custom headers aren't supported:
  - `https://gateway.wholebodycompute.com/t/<category>/v1/messages`
  - `https://gateway.wholebodycompute.com/c/<project>/t/<category>/v1/messages`
  (Works identically for `/v1/chat/completions`.)
- Document optional env vars in `.env.example` (never hardcode secrets).

---

## Step 4 - Code-Level FinOps Hygiene Audit (Both Modes)

Inspect and fix or flag:
1. **Cache-Prefix Ordering, Prefix Stabilization & Moving Chat Breakpoints:** Move static system prompts/brand guides/transcripts **above** dynamic timestamps, UUIDs, or per-turn state capsules (relocate volatile context into the tail user message so prefix hashes stay identical across turns), sort `tools` deterministically by name, keep `system`/`developer` messages first for OpenAI/Gemini, and add a moving `cache_control: ephemeral` breakpoint on the prior turn's last message in multi-turn chats (up to 90% input savings on Anthropic).
2. **Runaway-Thread Guardrails & Post-Breakpoint Tool Aging:** Cap unbounded `messages[]` arrays or compact raw tool outputs `>6` turns old **only after** the last pinned `cache_control` breakpoint so prefix caching is never invalidated.
3. **Model Right-Sizing:** Drop simple classification/extraction/tagging calls from Opus/Sonnet/GPT-4o to Haiku / mini models.
4. **Output-Size & `max_tokens` Bloat:** Flag missing/oversized `max_tokens` or verbose prose prompts where terse JSON or a single label suffices (output tokens cost 3x-5x input).
5. **Batch API Candidates (50% Off):** Flag high-volume non-realtime/offline jobs (bulk transcripts, overnight summaries) eligible for Anthropic/OpenAI Batch APIs.
6. **Local Coding Repo Bonus:** If `body` CLI is installed (`command -v body`) and the user wants local IDE shielding, offer `body begin`.

---

## Step 5 - Verification & PostHog Setup Guide

Run existing tests/typechecks. If live keys are present, verify a 2-turn static-prompt call reports `cache_read_input_tokens > 0` (and in Mode 2, `X-WBC-Zero-Custody: true`, `X-WBC-Task-Slug`, `X-WBC-Cache-Breakpoints >= 1`, `X-WBC-PostHog-Queued: true`).

Share this 4-line guide + optimization cheat sheet with the user:
1. Open **PostHog -> LLM Analytics** (or **Product Analytics**) and filter on `$ai_generation`.
2. Group by **`wbc_task`** (or **`wbc_spend_category`**) for spend per feature.
3. Plot **`wbc_cost_usd`** alongside **`wbc_cache_savings_usd`** (and break down by `wbc_user` for per-customer unit economics).
4. (Mode 2) Run `body audit --sync-edge` to pull edge savings and category rollups in the terminal.
5. **Next-savings signals (by `wbc_spend_category`):** `input_tokens > 1024` with `cache_read ≈ 0` -> fix cache prefix; flagship model with avg `output_tokens < 100` -> downgrade to Haiku/mini; p95 `input_tokens` spikes -> cap history; `output_cost_usd > input_cost_usd` -> tighten `max_tokens`/JSON; high-volume offline category -> Batch API (50% off).
6. **AI Spend PostHog Dashboard (13 tiles):** 4 Headline KPIs (`Actual Spend`, `Cache Savings`, `Savings Rate`, `Total Calls`), Feature & Trend charts (`Spend by Feature`, `Cache Savings by Feature`, `Spend vs. Cache Savings`, `Token Mix Over Time`), and Audits & Unit Economics (`Model Right-Sizing` including `wbc_pricing_fallback` status, `Top Spenders` by `wbc_user`, `Spend by Model`, `Latency by Model P95`, and `Cache Performance` SQL Insight — full layout & HogQL queries in `https://wholebodycompute.com/apisavings.md`). Always include `$ai_trace_id` (UUID) on `$ai_generation` events so rows open in PostHog's AI Observability Trace viewer.
