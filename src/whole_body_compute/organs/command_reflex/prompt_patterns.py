"""Compiled regex patterns for Layer 1 command reflex prompt evaluation."""

from __future__ import annotations

import re

from whole_body_compute._lazy_regex import lazy_compile

_USER_REQUEST_RE = lazy_compile(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.DOTALL | re.IGNORECASE)

# Discussion / question / analytical prefixes that must NEVER trigger imperative reflexes
_LEADING_QUOTE_PREFIX_RE = lazy_compile(r"^(?:@\[[^\]]+\]\s*)+")

_DISCUSSION_PREFIX_RE = lazy_compile(
    r"^(?:why|how|what|when|where|which|who|should|consider|consdier|audit|review|would|could|is|are|was|were|"
    r"analyze|analyse|inspect|investigate|explore|evaluate|look\s+into|see\s+if|"
    r"check(?!\s+(?:https?://|localhost:\d+|(?:the\s+|our\s+|my\s+)?(?:dashboard|app|page|site|preview|ui|terminal)\b|(?:uv\s+run\s+)?(?:body|wbc)\s+))|"
    r"do\s+we|does|did|explain|describe|tell\s+me\s+(?:why|how|about)|compare|think\s+about|"
    r"let'?s\s+(?:discuss|consider|think)|anything|anyghint|any\s+(?:open|other|pending))\b",
    re.IGNORECASE,
)

# Prose false-positive phrases containing "commit" that are NOT git commit requests
_COMMIT_PROSE_EXCLUSION_RE = lazy_compile(
    r"(?:\b(?:commit(?:ted|ting|s)?\s+to\b|commit\s+(?:crime|fraud|suicide|memory|time|resources)|"
    r"commit\s+(?:history|log|hash|sha|id|author|date|graph|count|stats)|"
    r"(?:last|previous|prior|recent|initial|first|parent|merge|revert|cherry-pick)\s+commits?\b|"
    r"pre-commit|post-commit|reflex\s+for\s+commit|git\s+(?:log|show|rev-parse|blame|bisect)|"
    r"(?:body|wbc)\s+commit\s+(?:happen|work|works|working|fail|fails|crash|bug|regex|reflex|directive|rate|telemetry|adoption)|"
    r"how\s+to\s+(?:(?!(?:and|then)\b)[^.!?\n]){0,60}\b(?:body\s+|wbc\s+)?commit|"
    r"(?:make|fix|debug|test|audit|update)\s+(?:(?!(?:and|then)\b)[^.!?\n]){0,50}\b(?:(?:body|wbc)\s+commit|commit\s+(?:reflex|hook|fastpath|adoption|rate)))\b)",
    re.IGNORECASE,
)

_POLITE_COMMIT_QUESTION_RE = lazy_compile(
    r"^(?:can|could|would|will)\s+you\s+(?:please\s+)?(?:(?:uv\s+run\s+)?(?:body|wbc)\s+commit|git\s+commit|commit)\s+"
    r"(?:this|these|it|everything|(?:our|the|my|these|all)\s+(?:changes|files|edits|work))"
    r"(?:\s+(?:now|please|for\s+me))?\s*\?+$",
    re.IGNORECASE,
)
_POLITE_COMMIT_DISQUALIFIER_RE = lazy_compile(
    r"\b(?:or|if|without|before|should|wait)\b",
    re.IGNORECASE,
)

# Prose/code false-positive phrases containing "flush" that are NOT context handoff requests
_FLUSH_PROSE_EXCLUSION_RE = lazy_compile(
    r"\b(?:fflush|sys\.stdout\.flush|stdout|stderr|buffer|socket|pipe|stream|dns|arp|iptables|"
    r"redis|memcached|postgres|sqlite|wal_checkpoint|cache\s+flush|flush\s+(?:cache|dns|buffer|stdout|stderr|logs?|disk|queue|toilet)|"
    r"(?:body|wbc)\s+flush\s+(?:happen|work|works|working|fail|fails|crash|bug|regex|reflex|hook|fastpath|latency|adoption|rate|telemetry|directive)|"
    r"flush\s+(?:reflex|hook|fastpath|latency|adoption|rate|telemetry)|"
    r"how\s+to\s+(?:(?!(?:and|then)\b)[^.!?\n]){0,60}\b(?:body\s+|wbc\s+)?flush|"
    r"(?:analyze|analyse|fix|debug|test|audit|update|inspect)\s+(?:(?!(?:and|then)\b)[^.!?\n]){0,50}\b(?:(?:body|wbc)\s+flush|flush\s+(?:reflex|hook|fastpath|latency|adoption|rate|telemetry)))\b",
    re.IGNORECASE,
)

_STANDALONE_EXPLICIT_FLUSH_RE = lazy_compile(
    r"\b(?:body|wbc)\s+flush\b",
    re.IGNORECASE,
)

# Strict full-utterance standalone imperatives eligible for 0-token Spinal Short-Circuit in `hybrid` mode
_STANDALONE_COMMIT_RE = lazy_compile(
    r"^(?:(?:yes|yep|yeah|ok|okay|sure)[,!\s]+)?(?:please\s+|let'?s\s+|go\s+ahead\s+and\s+)?"
    r"(?:(?:uv\s+run\s+)?(?:body|wbc)\s+commit|git\s+commit|(?:make|create)\s+a\s+(?:git\s+)?commit|commit)"
    r"(?:\s+(?:this|these|all|it|everything|now|(?:(?:our|the|my|these|all)\s+)?(?:changes|files|edits|work)))?[.!]*$",
    re.IGNORECASE,
)

_STANDALONE_ZONE_COMMIT_RE = lazy_compile(
    r"^(?:please\s+)?(?:(?:uv\s+run\s+)?(?:body|wbc)\s+commit\s+(?:(?:--zone|-z)\s+)?|git\s+commit\s+|commit\s+)"
    r"([A-Za-z][A-Za-z0-9_-]{1,23})[.!]*$",
    re.IGNORECASE,
)

_STANDALONE_WIP_RE = lazy_compile(
    r"^(?:please\s+)?(?:(?:uv\s+run\s+)?(?:body|wbc)\s+commit\s+--wip|wip\s+commit|commit\s+wip|save\s+wip|wip)[.!]*$",
    re.IGNORECASE,
)

_STANDALONE_CHECKPOINT_RE = lazy_compile(
    r"^(?:please\s+)?(?:(?:uv\s+run\s+)?(?:body|wbc)\s+checkpoint|git\s+checkpoint|(?:save|create|make)\s+(?:a\s+)?checkpoint|checkpoint)"
    r"(?:\s+([A-Za-z0-9][A-Za-z0-9_-]{0,31}))?[.!]*$",
    re.IGNORECASE,
)

# Nuanced / multi-clause intent patterns for Mode B (`preinv_directive`)
_NUANCED_COMMIT_RE = lazy_compile(
    r"(?:^\s*(?:please\s+|go\s+ahead\s+and\s+|can\s+you\s+)?(?:(?:uv\s+run\s+)?(?:body|wbc)\s+commit|git\s+commit|(?:make|create)\s+a\s+(?:git\s+)?commit|commit)\b|"
    r"\b(?:body\s+commit|wbc\s+commit|(?:make|create)\s+a\s+(?:git\s+)?commit|"
    r"commit\s+(?:these|the|our|my|staged|modified|all)\s+(?:changes|files|fixes|edits|work)|"
    r"stage\s+and\s+commit|commit\s+and\s+push)\b)",
    re.IGNORECASE,
)

_NUANCED_CHECKPOINT_RE = lazy_compile(
    r"\b(?:body\s+checkpoint|(?:save|create|take|make)\s+(?:a\s+)?(?:git\s+)?checkpoint|"
    r"clean\s*up(?:\s+[\w\s-]{0,40})?\s+and\s+checkpoint|"
    r"working\s+tree(?:\s+[\w\s-]{0,40})?\s+checkpoint)\b",
    re.IGNORECASE,
)

_FLUSH_INTENT_RE = lazy_compile(
    r"(?:^\s*(?:(?:yes|yep|yeah|ok|okay|sure)[,!\s]+)?(?:please\s+|let'?s\s+|go\s+ahead\s+and\s+|time\s+to\s+)?"
    r"(?:(?:uv\s+run\s+)?(?:body|wbc)\s+)?(?:flush(?:\s+(?:it|now|this))?(?!\s+out\b)|(?:do\s+(?:the|a)\s+)?handoff|hand\s+off(?:\s+now)?)[.!]*$|"
    r"^\s*(?:(?:yes|yep|yeah|ok|okay|sure)[,!\s]+)?(?:please\s+|let'?s\s+|go\s+ahead\s+and\s+|time\s+to\s+)?"
    r"(?:(?:uv\s+run\s+)?(?:body|wbc)\s+)?flush(?:\s+(?:it|now|this|--auto))?(?!\s+out\b)\s*(?:,?\s*(?:and|then)\b|\s+to\s+(?:a\s+)?(?:new|fresh|next)\s+(?:thread|convo|conversation)\b)|"
    r"\b(?:body\s+flush|wbc\s+flush|flush\s+(?:--)?auto|flush\s+(?:the\s+)?(?:context|thread|convo|conversation|session)|"
    r"flush\s+it(?!\s+out\b)|(?:let'?s|go\s+ahead\s+and|time\s+to)\s+flush(?!\s+(?:it\s+)?out\b)|"
    r"(?:yes|ok|okay)[,\s]+flush(?!\s+(?:it\s+)?out\b)|glymphatic\s+flush|"
    r"(?:do\s+(?:the|a)\s+|run\s+)handoff|hand\s+off\s+now|"
    r"(?:do\s+a?\s*|run\s+)?handoff\s+to\s+(?:a\s+)?(?:new|fresh)\s+(?:thread|convo|conversation)|"
    r"start\s+(?:a\s+)?(?:new|fresh)\s+(?:convo|conversation|thread)\s+(?:for|with|and\s+handoff))\b)",
    re.IGNORECASE,
)

# Clean flush imperatives eligible for 0-cloud-turn Spinal Flush Short-Circuit in `hybrid` mode.
# Captures optional trailing `next_step` (e.g. "run qa in next thread").
_SPINAL_FLUSH_RE = lazy_compile(
    r"^(?:(?:yes|yep|yeah|ok|okay|sure)[,!\s]+)?(?:please\s+|let'?s\s+|go\s+ahead\s+and\s+|time\s+to\s+)?"
    r"(?:(?:uv\s+run\s+)?(?:body|wbc)\s+)?flush(?:\s+(?:it|now|this|--auto|(?:the\s+)?(?:context|thread|convo|conversation|session)))?(?!\s+out\b)"
    r"(?:\s*(?:,?\s*(?:and|then)\s+(?P<next_step>.+?)|to\s+(?:a\s+)?(?:new|fresh|next)\s+(?:thread|convo|conversation)(?:\s+(?:to|for)\s+(?P<to_step>.+?))?))?[.!]*$",
    re.IGNORECASE,
)

_EYES_HANDS_INTENT_RE = lazy_compile(
    r"^(?!.*\b(?:in\s+the\s+browser\s+pane|browser\s+subagent)\b).*?"
    r"\b(?:look\s+at\s+my\s+screen|what'?s\s+on\s+my\s+screen|inspect\s+my\s+screen|"
    r"logged-in\s+chrome|in\s+my\s+chrome(?:\s+tab|\s+window)?|open\s+in\s+my\s+chrome|"
    r"body\s+eyes|body\s+hands|eyes\s+and\s+hands|hands\s+and\s+eyes|"
    r"(?:open|show|check|inspect|view)\s+(?:the\s+|our\s+|my\s+)?(?:dashboard|app|page|site|preview|ui|terminal)"
    r"(?:\s+(?:we|i|se)\s+(?:made|built))?|"
    r"localhost:\d+)\b",
    re.IGNORECASE | re.DOTALL,
)

_MEMORY_INTENT_RE = lazy_compile(
    r"(?:^\s*(?:please\s+)?remember\s+that\b|"
    r"\b(?:body\s+memory|(?:save|store)\s+(?:this\s+)?(?:in|to)\s+(?:dot_?memory|hippocampus|wbc\s+memory)|"
    r"have\s+we\s+seen\s+this\s+(?:bug|error|traceback|crash)\s+before)\b)",
    re.IGNORECASE,
)

_DIAG_INTENT_RE = lazy_compile(
    r"^(?:please\s+|can\s+you\s+)?(?:run\s+|show\s+|check\s+)?"
    r"(?:(?:uv\s+run\s+)?(?:body|wbc)\s+(?:doctor|savings|scorecard|context|csi|leaderboard)"
    r"(?:\s+(?:--?[A-Za-z0-9][A-Za-z0-9_-]*(?:=[^\s]+)?|json|all|full|top|live|strict))*|"
    r"(?:token|shield)\s+savings|context\s+saturation)\s*[.!]*$",
    re.IGNORECASE,
)

_USER_NAMED_BODY_RE = lazy_compile(
    r"\b(?:body|wbc)\s+(?:commit|checkpoint|flush|eyes|hands|memory|doctor|savings|scorecard|context|csi|leaderboard)\b",
    re.IGNORECASE,
)
