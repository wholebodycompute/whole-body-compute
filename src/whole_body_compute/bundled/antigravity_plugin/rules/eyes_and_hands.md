---
trigger: model_decision
description: Prefer `body eyes` and `body hands` over Chrome DevTools MCP or screenshot automation for routine live Chrome and macOS desktop UI tasks.
---

# Live Desktop & Chrome: Prefer `body eyes` & `body hands`

1. **Default to `body eyes` & `body hands` for routine Chrome UI tasks** instead of Chrome DevTools MCP, `screencapture`, `osascript` (`System Events`), `cliclick`, or `pyautogui`:
   - `body eyes` reads live macOS Accessibility (`AXUIElement`) DOMs in `<350ms` (~1K tokens vs ~15K tokens for screenshots) and works on logged-in Chrome tabs without `--remote-debugging-port`.
2. **Standard 2-Step Action Pattern**:
   - **See**: `body eyes --app "<AppName>" --max-elements 60` (optional: `--title "<tab>"`, `--filter "<label>"`, `--json`).
   - **Act**: `body hands --app "<AppName>" --click <e_id>` (or `--click-title "<label>"`, `--paste "<text>"`, `--hotkey enter`, `--chain "click:e5,paste:hi,hotkey:enter"`).
3. **When to keep Chrome DevTools MCP**: Reserve `chrome-devtools-mcp` for network waterfalls, console logs, Lighthouse/performance audits, or CDP-only inspection.
