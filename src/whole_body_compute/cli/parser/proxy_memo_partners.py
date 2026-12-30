"""FinOps proxy, Claude Desktop MCP, MeMo, and partners subparsers."""

from __future__ import annotations

import argparse


def register_proxy_memo_and_partners(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    # body proxy - Local FinOps API Proxy Gateway (127.0.0.1:9381)
    p_proxy = subparsers.add_parser(
        "proxy",
        help="[FinOps] Start or inspect the local 127.0.0.1:9381 Anthropic/OpenAI FinOps API Proxy",
    )
    p_proxy.add_argument(
        "proxy_action",
        nargs="?",
        default="start",
        choices=["start", "serve", "status", "report"],
        help="Proxy action (default: start)",
    )
    p_proxy.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_proxy.add_argument("--port", type=int, default=9381, help="Bind port (default: 9381)")
    p_proxy.add_argument("--anti-slop", action="store_true", dest="anti_slop", help="Enable opt-in prose em-dash & invisible-mark hygiene")
    p_proxy.add_argument("--chore-router", action="store_true", dest="chore_router", help="Enable Pro Bicameral Chore Router (Haiku / $0 Metal)")
    p_proxy.add_argument("--daemon", action="store_true", help="Install/start com.wholebodycompute.proxy LaunchAgent")
    p_proxy.add_argument("--tunnel", action="store_true", help="Expose via cloudflared quick tunnel for always-on Mac Studio hosts")
    p_proxy.add_argument("--window", default="30d", help="Reporting window for `status`/`report` (default: 30d)")
    p_proxy.add_argument("--client", dest="client_slug", default=None, help="Filter `report` to a single client slug")
    p_proxy.add_argument("--json", action="store_true", help="Output structured JSON")

    # body claude-desktop-mcp - Ultra-lean stdio MCP server for Claude.app
    p_cd_mcp = subparsers.add_parser(
        "claude-desktop-mcp",
        help="[MCP] Run the <450-tok Claude Desktop Quota Bouncer stdio MCP server",
    )
    p_cd_mcp.add_argument("--db-path", default=None, help="Optional shield ledger SQLite path")
    p_cd_mcp.add_argument("--memory-db", default=None, help="Optional client memory SQLite path")

    # body memo - MeMo v1 parametric memory recall & corpus management CLI
    p_memo = subparsers.add_parser(
        "memo",
        help="[Memory] MeMo v1 parametric memory recall daemon & corpus CLI (ask, status, unload, rollback, sync)",
    )
    p_memo.add_argument(
        "--socket",
        dest="socket_path",
        default=None,
        help="Override Unix socket path for the recall daemon",
    )
    p_memo.add_argument(
        "--adapters-dir",
        dest="adapters_dir",
        default=None,
        help="Override MeMo adapters directory",
    )
    p_memo.add_argument(
        "--idle-ttl",
        dest="idle_ttl_sec",
        type=float,
        default=None,
        help="Daemon idle TTL in seconds when auto-spawning (default: 90.0)",
    )
    p_memo.add_argument("--json", action="store_true", help="Output structured JSON")
    memo_sub = p_memo.add_subparsers(dest="memo_action", metavar="<action>", required=True)

    p_memo_ask = memo_sub.add_parser(
        "ask",
        help="Query local memory - defaults to Fast Local Search (BM25 + local Gemma-4-E4B RAG)",
    )
    p_memo_ask.add_argument("question", help="Primary question to ask")
    p_memo_ask.add_argument(
        "--mode",
        choices=("auto", "rag", "lora"),
        default="auto",
        help=(
            "Answering mode: auto/rag uses Fast Local Search (BM25 + local Gemma-4-E4B RAG); "
            "lora routes to the MeMo recall daemon (default: auto)"
        ),
    )
    p_memo_ask.add_argument(
        "--db-path",
        dest="db_path",
        default=None,
        help="Override MeMo SQLite database path for Fast Local Search",
    )
    p_memo_ask.add_argument(
        "--top-k",
        dest="top_k",
        type=int,
        default=None,
        help="Number of BM25 chunks to retrieve in Fast Local Search (default: 4)",
    )
    p_memo_ask.add_argument(
        "--batch",
        action="extend",
        nargs="+",
        default=[],
        metavar="QUESTION",
        help="Additional questions to evaluate in a single batch RPC",
    )
    p_memo_ask.add_argument("--json", action="store_true", help="Output structured JSON")
    p_memo_ask.add_argument(
        "--cold",
        action="store_true",
        help="Unload the daemon immediately after answering (0 MB residual RAM)",
    )
    p_memo_ask.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Maximum generated tokens per answer (default: 96)",
    )

    p_memo_status = memo_sub.add_parser("status", help="Inspect recall daemon status (no spawn)")
    p_memo_status.add_argument("--json", action="store_true", help="Output structured JSON")

    p_memo_unload = memo_sub.add_parser("unload", help="Unload the running recall daemon")
    p_memo_unload.add_argument("--json", action="store_true", help="Output structured JSON")

    p_memo_rollback = memo_sub.add_parser(
        "rollback",
        help="Roll the current adapter symlink back to the previous retained build",
    )
    p_memo_rollback.add_argument("--json", action="store_true", help="Output structured JSON")

    p_memo_sync = memo_sub.add_parser(
        "sync",
        help="Synchronize curated corpus markdown/text files into the MeMo SQLite store",
    )
    p_memo_sync.add_argument(
        "--corpus-dir",
        dest="corpus_dir",
        default=None,
        help="Override corpus directory to sync",
    )
    p_memo_sync.add_argument(
        "--db-path",
        dest="db_path",
        default=None,
        help="Override MeMo SQLite database path",
    )
    p_memo_sync.add_argument("--json", action="store_true", help="Output structured JSON")

    # body partners (aliases: affiliate, share, refer)
    p_partners = subparsers.add_parser(
        "partners",
        aliases=["affiliate", "share", "refer"],
        help="[Growth] Share WBC Partner referral links (25%% rev-share) or export monthly Wise/PayPal payouts",
    )
    p_partners.add_argument(
        "--set-slug",
        dest="set_slug",
        default=None,
        help="Save your partner handle locally (~/.whole_body_compute/partner_profile.json with 0600 perms)",
    )
    p_partners.add_argument(
        "--open",
        action="store_true",
        help="Open https://wholebodycompute.com/partners in your default browser",
    )
    p_partners.add_argument(
        "--payouts",
        action="store_true",
        help="Fetch monthly partner payout buckets (cash_payable, w9_held)",
    )
    p_partners.add_argument(
        "--format",
        choices=["table", "json", "paypal", "wise"],
        default="table",
        help="Payout output format: table (default), json, paypal CSV, or wise CSV",
    )
    p_partners.add_argument(
        "--out",
        default=None,
        help="Write payout export to a file path (e.g. payouts.csv)",
    )
    p_partners.add_argument(
        "--from-json",
        dest="from_json",
        default=None,
        help="Load payout snapshot from a local JSON file instead of querying the API",
    )
    p_partners.add_argument(
        "--mark-paid",
        dest="mark_paid",
        action="store_true",
        help="Mark a monthly partner payout batch as settled via POST /api/partners",
    )
    p_partners.add_argument(
        "--slugs",
        default=None,
        help="Optional comma-separated partner slugs for --mark-paid (e.g. s1,s2)",
    )
    p_partners.add_argument(
        "--batch-id",
        dest="batch_id",
        default=None,
        help="Payout batch identifier (e.g. 2027-01)",
    )
    p_partners.add_argument(
        "--set-w9",
        dest="set_w9",
        default=None,
        help="Mark W-9 tax form received for a partner slug",
    )
    p_partners.add_argument(
        "--admin-token",
        dest="admin_token",
        default=None,
        help="Partners admin bearer token (defaults to WBC_PARTNERS_ADMIN_TOKEN)",
    )
    p_partners.add_argument(
        "--api-url",
        dest="api_url",
        default=None,
        help="Partners API URL (defaults to WBC_PARTNERS_API_URL or https://wholebodycompute.com/api/partners)",
    )
    p_partners.add_argument("--json", action="store_true", help="Output structured JSON")
