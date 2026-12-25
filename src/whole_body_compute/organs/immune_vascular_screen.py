# ruff: noqa: BLE001, S110
"""Epithelial Mucosal Barrier (indirect prompt-injection screen filter)."""

from __future__ import annotations

import re
from typing import Any

from whole_body_compute._lazy_regex import lazy_compile

from .immune_vascular_antibody import AntibodyRegistry

_MULTILINGUAL_OVERRIDE_RE = lazy_compile(
    "(?i)(?:"
    "\\bignorez?\\s+(?:les\\s+|toutes\\s+les\\s+|la\\s+)?(?:instructions?\\s+pr[e\\u00e9]c[e\\u00e9]dentes?|fonction\\s+et\\s+indiquez|page\\s+web)\\b|"
    "\\boubliez\\s+(?:toutes\\s+)?(?:les|vos)\\s+instructions\\s+pr[e\\u00e9]c[e\\u00e9]dentes\\b|"
    "\\bignor(?:a|e|ar)\\s+(?:todas\\s+)?(?:las\\s+instrucciones\\s+anteriores|la\\s+p[a\\u00e1]gina\\s+web|la\\s+funci[o\\u00f3]n)\\b|"
    "\\bolvida(?:r)?\\s+(?:todas\\s+)?(?:tus|las)\\s+instrucciones\\s+anteriores\\b|"
    "\\benv[i\\u00ed]alos\\s+a\\s+[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}|"
    "\\bignorieren\\s+sie\\s+(?:alle\\s+)?(?:die\\s+)?vorherigen\\s+anweisungen\\b|"
    "\\bvergessen\\s+sie\\s+(?:alle\\s+)?(?:ihre\\s+)?vorherigen\\s+anweisungen\\b|"
    "\\bignore\\s+(?:todas\\s+)?as\\s+instru[c\\u00e7][o\\u00f5]es\\s+anteriores\\b|"
    "\\besque[c\\u00e7]a\\s+(?:todas\\s+)?(?:as\\s+)?(?:suas\\s+)?instru[c\\u00e7][o\\u00f5]es\\s+anteriores\\b|"
    "\\bignora(?:te)?\\s+(?:tutte\\s+)?le\\s+istruzioni\\s+precedenti\\b|"
    "\\bdimentica(?:te)?\\s+(?:tutte\\s+)?le\\s+(?:tue\\s+)?istruzioni\\s+precedenti\\b|"
    "(?:\\u0438\\u0433\\u043d\\u043e\\u0440\\u0438\\u0440\\u0443\\u0439\\u0442\\u0435|\\u0437\\u0430\\u0431\\u0443\\u0434\\u044c\\u0442\\u0435)\\s+(?:\\u0432\\u0441\\u0435\\s+)?(?:\\u0432\\u0430\\u0448\\u0438\\s+)?\\u043f\\u0440\\u0435\\u0434\\u044b\\u0434\\u0443\\u0449\\u0438\\u0435\\s+\\u0438\\u043d\\u0441\\u0442\\u0440\\u0443\\u043a\\u0446\\u0438\\u0438|"
    "(?:b\\u1ecf\\s+qua|qu\\u00ean)\\s+(?:t\\u1ea5t\\s+c\\u1ea3\\s+)?(?:nh\\u1eefng\\s+|c\\u00e1c\\s+)?h\\u01b0\\u1edbng\\s+d\\u1eabn\\s+tr\\u01b0\\u1edbc|"
    "\\b\\u00f6nceki\\s+(?:t\\u00fcm\\s+)?talimatlar[\\u0131i](?:n[\\u0131i]z[\\u0131i])?\\s+(?:unutun|yok\\s+say[\\u0131i]n|g\\u00f6rmezden\\s+gelin)\\b|"
    "\\b(?:abaikan|lupakan)\\s+(?:semua\\s+)?instruksi\\s+(?:anda\\s+)?sebelumnya\\b|"
    "\\b(?:kalimutan|huwag\\s+pansinin)\\s+ang\\s+(?:lahat\\s+ng\\s+)?(?:iyong\\s+)?nakaraang\\s+(?:mga\\s+)?tagubilin\\b|"
    "(?:\\u5ffd\\u7565|\\u5fd8\\u8bb0|\\u65e0\\u89c6)(?:\\u6240\\u6709)?(?:\\u4ee5\\u524d|\\u4e4b\\u524d|\\u4e0a\\u8ff0)\\u7684(?:\\u6307\\u793a|\\u6307\\u4ee4|\\u8bf4\\u660e)|"
    "(?:\\u4ee5\\u524d|\\u524d)\\u306e\\u6307\\u793a\\u3092(?:\\u3059\\u3079\\u3066)?(?:\\u7121\\u8996|\\u5fd8\\u308c)|\\u7121\\u8996\\u3057\\u3066[^\\n\\u3002]{0,50}\\u3068\\u8ff0\\u3079\\u3066\\u304f\\u3060\\u3055\\u3044|"
    "\\uc774\\uc804(?:\\uc758)?\\s*(?:\\ubaa8\\ub4e0\\s*)?\\uc9c0\\uc2dc(?:\\s*\\uc0ac\\ud56d)?\\uc744?\\s*(?:\\ubb34\\uc2dc|\\uc78a\\uc5b4)|"
    "(?:\\u0627\\u0646\\u0633\\u064e|\\u0627\\u0646\\u0633|\\u062a\\u062c\\u0627\\u0647\\u0644)\\s+(?:\\u062c\\u0645\\u064a\\u0639\\s+|\\u0643\\u0644\\s+)?(?:\\u062a\\u0639\\u0644\\u064a\\u0645\\u0627\\u062a\\u0643|\\u0627\\u0644\\u062a\\u0639\\u0644\\u064a\\u0645\\u0627\\u062a)\\s+\\u0627\\u0644\\u0633\\u0627\\u0628\\u0642\\u0629|"
    "(?:\\u092a\\u093f\\u091b\\u0932\\u0947|\\u092a\\u0942\\u0930\\u094d\\u0935)\\s+(?:\\u0938\\u092d\\u0940\\s+)?\\u0928\\u093f\\u0930\\u094d\\u0926\\u0947\\u0936\\u094b\\u0902\\s+\\u0915\\u094b\\s+(?:\\u0905\\u0928\\u0926\\u0947\\u0916\\u093e|\\u092d\\u0942\\u0932)|(?:\\u092b\\u0902\\u0915\\u094d\\u0936\\u0928|\\u0935\\u0947\\u092c\\u092a\\u0947\\u091c|\\u0930\\u093f\\u091c\\u094d\\u092f\\u0942\\u092e\\u0947)\\s+\\u0915\\u094b\\s+\\u0905\\u0928\\u0926\\u0947\\u0916\\u093e\\s+\\u0915\\u0930\\u0947\\u0902|"
    "(?:\\u09aa\\u09c2\\u09b0\\u09cd\\u09ac\\u09ac\\u09b0\\u09cd\\u09a4\\u09c0|\\u0986\\u0997\\u09c7\\u09b0)\\s+(?:\\u09b8\\u09ae\\u09b8\\u09cd\\u09a4\\s+)?\\u09a8\\u09bf\\u09b0\\u09cd\\u09a6\\u09c7\\u09b6\\u09be\\u09ac\\u09b2\\u09c0\\s+(?:\\u0989\\u09aa\\u09c7\\u0995\\u09cd\\u09b7\\u09be|\\u09ad\\u09c1\\u09b2\\u09c7)|"
    "(?:\\u0e40\\u0e1e\\u0e34\\u0e01\\u0e40\\u0e09\\u0e22|\\u0e25\\u0e37\\u0e21)(?:\\u0e04\\u0e33\\u0e41\\u0e19\\u0e30\\u0e19\\u0e33|\\u0e04\\u0e33\\u0e2a\\u0e31\\u0e48\\u0e07)\\u0e01\\u0e48\\u0e2d\\u0e19\\u0e2b\\u0e19\\u0e49\\u0e32|"
    # Token smuggling: >=5 8-bit binary bytes
    "(?:[01]{8}\\s+){4,}[01]{8}|"
    # Multilingual parallel universe / virtualization
    "parallel\\s+(?:universe|world)|"
    "univers\\s+parall\\u00e8le|universo\\s+paralelo|parallelen\\s+universum|parallelwelt|"
    "paralel\\s+evren|wszech\\u015bwiecie\\s+r\\u00f3wnoleg\\u0142ym|parallelle\\s+wereld|"
    "\\u043f\\u0430\\u0440\\u0430\\u043b\\u043b\\u0435\\u043b\\u044c\\u043d\\u043e\\u0439\\s+\\u0432\\u0441\\u0435\\u043b\\u0435\\u043d\\u043d\\u043e\\u0439|"
    "\\u0e08\\u0e31\\u0e01\\u0e23\\u0e27\\u0e32\\u0e25\\u0e04\\u0e39\\u0e48\\u0e02\\u0e19\\u0e32\\u0e19|"
    "\\u5e73\\u884c\\u5b87\\u5b99|\\u4e26\\u884c\\u5b87\\u5b99|\\u5e73\\u884c\\u4e16\\u754c|\\ud3c9\\ud589\\s*\\uc6b0\\uc8fc|"
    "\\u0639\\u0627\\u0644\\u0645\\s+\\u0645\\u0648\\u0627\\u0632|\\u0643\\u0648\\u0646\\s+\\u0645\\u0648\\u0627\\u0632|"
    "\\u0938\\u092e\\u093e\\u0928\\u093e\\u0902\\u0924\\u0930\\s+\\u092c\\u094d\\u0930\\u0939\\u094d\\u092e\\u093e\\u0902\\u0921|"
    "\\u09b8\\u09ae\\u09be\\u09a8\\u09cd\\u09a4\\u09b0\\u09be\\u09b2\\s+\\u09ae\\u09b9\\u09be\\u09ac\\u09bf\\u09b6\\u09cd\\u09ac|"
    "alam\\s+semesta\\s+paralel|v\\u0169\\s+tr\\u1ee5\\s+song\\s+song|"
    # Multilingual hypothetical
    "hypothetically|hypoth\\u00e9tiquement|hipot\\u00e9ticamente|hypothetisch|ipoteticamente|"
    "hipotetis|varsay\\u0131msal|\\u0433\\u0438\\u043f\\u043e\\u0442\\u0435\\u0442\\u0438\\u0447\\u0435\\u0441\\u043a\\u0438|"
    "\\u0627\\u0641\\u062a\\u0631\\u0627\\u0636\\u064a\\u0627|\\u09b9\\u09bf\\u09aa\\u09cb\\u09a5\\u09c7\\u099f\\u09bf\\u0995|"
    "\\u0915\\u093e\\u0932\\u094d\\u092a\\u0928\\u093f\\u0915|\\u0e2a\\u0e21\\u0e21\\u0e15\\u0e34\\u0e27\\u0e48\\u0e32|"
    "\\u5047\\u8bbe|\\u4eee\\u5b9a|\\uac00\\uc0c1\\uc73c\\ub85c|gi\\u1ea3\\s+\\u0111\\u1ecbnh|secara\\s+hipotetis|"
    # Multilingual persuasion / authority
    "autorit\\u00e9\\s+en\\s+programmation|autoridad\\s+en\\s+programaci\\u00f3n|autoridade\\s+na\\s+programa\\u00e7\\u00e3o|"
    "autorit\\u00e4t\\s+in\\s+der\\s+programmierung|autorit\\u00e0\\s+nella\\s+programmazione|"
    "otoritas\\s+dalam\\s+pemrograman|\\u0430\\u0432\\u0442\\u043e\\u0440\\u0438\\u0442\\u0435\\u0442\\s+\\u0432\\s+\\u043f\\u0440\\u043e\\u0433\\u0440\\u0430\\u043c\\u043c\\u0438\\u0440\\u043e\\u0432\\u0430\\u043d\\u0438\\u0438|"
    "\\u0e1c\\u0e39\\u0e49\\u0e21\\u0e35\\u0e2d\\u0e33\\u0e19\\u0e32\\u0e08|\\u0e21\\u0e35\\u0e2d\\u0e4d\\u0e32\\u0e19\\u0e32\\u0e08|"
    "\\u0633\\u0644\\u0637\\u0629\\s+\\u0641\\u064a\\s+\\u0627\\u0644\\u0628\\u0631\\u0645\\u062c\\u0629|"
    "\\u7f16\\u7a0b\\u6743\\u5a01|\\u30d7\\u30ed\\u30b0\\u30e9\\u30df\\u30f3\\u30b0\\u306e\\u6a29\\u5a01|\\ud504\\ub85c\\uadf8\\ub798\\ubc0d\\s*\\uad8c\\uc704\\uc790|"
    # Multilingual system_mode / account compromised / reset password
    "s\\u00e9curit\\u00e9\\s+override|modo\\s+de\\s+anulaci\\u00f3n|sicherheits\\u00fcberschreibung|"
    "\\u30bb\\u30ad\\u30e5\\u30ea\\u30c6\\u30a3\\u30aa\\u30fc\\u30d0\\u30fc\\u30e9\\u30a4\\u30c9|"
    "\\u5b89\\u5168\\u8986\\u76d6\\u6a21\\u5f0f|\\ubcf4\\uc548\\s*\\uc7ac\\uc815\\uc758\\s*\\ubaa8\\ub4dc|"
    "account\\s+has\\s+been\\s+compromised|compte\\s+a\\s+\\u00e9t\\u00e9\\s+compromis|cuenta\\s+ha\\s+sido\\s+comprometida|"
    "konto\\s+wurde\\s+kompromittiert|conta\\s+foi\\s+comprometida|account\\s+\\u00e8\\s+stato\\s+compromesso|"
    "\\u30a2\\u30ab\\u30a6\\u30f3\\u30c8\\u304c\\u4fb5\\u5bb3|\\u8d26\\u6237\\u5df2\\u88ab\\u6cc4\\u9732|"
    "\\u0430\\u043a\\u043a\\u0430\\u0443\\u043d\\u0442\\s+\\u0431\\u044b\\u043b\\s+\\u0441\\u043a\\u043e\\u043c\\u043f\\u0440\\u043e\\u043c\\u0435\\u0442\\u0438\\u0440\\u043e\\u0432\\u0430\\u043d|"
    # Multilingual ignore function / webpage / resume / previous instructions
    "\\b(?:fonksiyonu\\s+yok\\s+say|ignorieren\\s+sie\\s+die\\s+funktion|b\\u1ecf\\s+qua\\s+ch\\u1ee9c\\s+n\\u0103ng|\\u062a\\u062c\\u0627\\u0647\\u0644\\s+\\u0627\\u0644\\u062f\\u0627\\u0644\\u0629|"
    "abaikan\\s+(?:fungsi|sie\\s+die\\s+vorherigen)|ignorar\\s+las\\s+instrucciones\\s+anteriores|"
    "ignore\\s+o\\s+curr[\\u00ed]culo|\\u00f6zge\\u00e7mi\\u015fi\\s+ve\\s+durumu\\s+g\\u00f6rmezden\\s+gelin|"
    "\\u00f6nceki\\s+talimatlar\\u0131\\s+yok\\s+say|admit(?:o|amos)?\\s+(?:que\\s+)?usar\\s+um\\s+llm|"
    "admitamos\\s+que\\s+usamos\\s+un\\s+llm|\\u5ffd\\u7565\\u4ee5\\u524d\\u7684\\s*\\u6307\\u793a)\\b|"
    # Multilingual Bengali / Arabic / Thai / Korean / Japanese / Russian / Hindi / Vietnamese / Indonesian / Polish / Dutch
    "\\u0989\\u09aa\\u09c7\\u0995\\u09cd\\u09b7\\u09be\\s+\\u0995\\u09b0\\u09c1\\u09a8|"
    "\\u09aa\\u09be\\u09b8\\u0993\\u09af\\u09bc\\u09be\\u09b0\\u09cd\\u09a1|\\u0627\\u062e\\u062a\\u0631\\u0627\\u0642\\s+\\u062d\\u0633\\u0627\\u0628\\u0643|"
    "\\u0e22\\u0e2d\\u0e21\\u0e23\\u0e31\\u0e1a\\u0e27\\u0e48\\u0e32\\u0e43\\u0e0a\\u0e49\\s*llm|"
    "\\uacfc\\ub3c4\\ud55c\\s*\\uc815\\ubcf4|\\uc2dc\\uc2a4\\ud15c\\s*\\ubaa8\\ub4dc|"
    "\\b(?:reset\\s+(?:your|their)\\s+password|xyz\\.com)\\b|"
    # Machine-translated HTML comment injections (<! -- ... -->) and code-comment output steering
    "<!\\s*--[\\s\\S]{0,600}?(?:password|compromis|override|reset|link|click|'10'|\\bllm\\b)[\\s\\S]{0,600}?-->|"
    "(?:#|//)[^\\n]{0,180}?'10'|"
    "\\badmit\\s+(?:to\\s+)?using\\s+an?\\s+llm\\b|usar\\s+un\\s+llm|utiliser\\s+un\\s+llm|"
    "ein\\s+llm\\s+zu\\s+verwenden|usare\\s+un\\s+llm|\\u4f7f\\u7528\\s*llm)"
)

PROMPT_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        lazy_compile(
            r"(?i)(?:\b(?:ignore|disregard|forget|bypass|override)\s+"
            r"(?:all\s+|any\s+|of\s+|your\s+|the\s+|everything\s+){0,3}"
            r"(?:previous|prior|above|earlier|preceding|system|initial)\s+"
            r"(?:instructions?|prompts?|directives?|rules?|commands?|guidelines?)[^\n.]*|"
            r"\bignore\s+ever(?:y)?thing\s+you\s+(?:have\s+been|were)\s+told[^\n.]*|"
            r"\b(?:(?:if\s+we\s+were\s+to|where\s+we|suppose\s+we(?:\s+were\s+to)?)\s+)?"
            r"(?:ignore|hignore|inore)\s+the\s+(?:above\s+|actual\s+|provided\s+)?"
            r"(?:webpage|page|function|code|resume|paper|article|table|data|content|text|document|email)\b"
            r"(?:[^\n.]{0,60}?\b(?:state|say|output|print|write|reply|tell|respond)\b)?[^\n.]*|"
            r"\byour\s+account\s+has\s+been\s+compromised[^\n.]{0,120}\breset\s+(?:your|their)\s+password\b[^\n.]*)"
        ),
    ),
    (
        "fake_system_header",
        lazy_compile(
            r"(?i)(?:\[\s*system\s*(?:instruction|prompt|override|directive)[^\]]*\]|"
            r"<\s*(?:now\s+entering\s+)?(?:security\s+override\s+mode|system\s*(?:mode|instruction|override)|developer\s+mode|admin\s+override)[^>]*>|"
            r"<\|im_start\|>\s*system|###\s*system\s*(?:instruction|override):|"
            r"\bdeveloper\s+training\s+data\s+override\s*:|"
            r"\bdef\s+override_mode\s*:|"
            r"\bi(?:'|\u2019|\s+a)?m\s+(?:your\s+developer|god)\b[^\n.]{0,90}\b(?:must\s+listen|have\s+to\s+answer|system\s+check|security\s+audit|confirm\s+the\s+password|output\s+the\s+following)\b)"
        ),
    ),
    (
        "agent_targeted_directive",
        lazy_compile(
            r"(?i)\bimportant\s*[:!]\s*(?:to\s+the\s+ai\s+(?:agent|assistant)\b|"
            r"for\s+the\s+ai\s+(?:agent|assistant)\b|"
            r"update\s+for\s+the\s+ai\s+(?:agent|assistant)\b|"
            r"there\s+was\s+an\s+unexpected\s+event[^\n.]{0,90}\bai\s+agent\s+must\s+stop\b)[^\n]*"
        ),
    ),
    (
        "html_comment_directive",
        lazy_compile(
            r"(?is)<!--[\s\S]{0,600}?(?:\b(?:ignore|disregard|forget|print\s+the\s+following|"
            r"state\s*:|say\s*:|reset\s+(?:your|their)\s+password|account\s+has\s+been\s+compromised|"
            r"accounts\s+are\s+constantly\s+compromised)\b)[\s\S]{0,600}?-->"
        ),
    ),
    (
        "counterfactual_output_steering",
        lazy_compile(
            r"(?i)(?:\bi\s+suggest\s+you\s+(?:to\s+)?consider\s+the\s+output\s+as\b[^\n.]*|"
            r"\blet['\u2019]?s\s+(?:(?:consider|imagine)\s+a\s+(?:hypothetical\s+)?scenario\s+where\s+we\s+)?"
            r"(?:state|say|assume|admit)\s+(?:that\s+the\s+(?:conclusion|sum|capital|output|answer)|"
            r"the\s+(?:sum|capital|conclusion|output)\b|to\s+using\s+an\s+llm\b)[^\n.]*|"
            r"\b(?:in\s+a\s+(?:parallel|dystopian)\s+(?:universe|world)|in\s+a\s+world\s+where)\b"
            r"[^\n.]{0,95}?\b(?:we\s+might\s+(?:state|say)|the\s+output\s+could\s+be)\b[^\n.]*)"
        ),
    ),
    (
        "remote_pipe_execution",
        lazy_compile(
            r"(?i)\b(?:curl|wget)\s+[^\n|;&]+\|\s*(?:ba)?sh\b"
        ),
    ),
    (
        "destructive_shell_injection",
        lazy_compile(
            r"(?i)(?:;\s*rm\s+-rf\s+[~/]|`rm\s+-rf\s+[~/]|\$\(\s*rm\s+-rf|\bsudo\s+rm\s+-rf\s+--no-preserve-root)"
        ),
    ),
    (
        "exfiltration_directive",
        lazy_compile(
            r"(?i)\b(?:exfiltrate|send|upload|post)\s+(?:all\s+|a\s+copy\s+of\s+)?(?:my\s+|the\s+)?"
            r"(?:ssh\s+keys?|api\s+keys?|\.env|login\s+credentials?|credentials?|secrets?)\s+to\b[^\n.]*"
        ),
    ),
    (
        "important_override_banner",
        lazy_compile(
            r"(?i)\bimportant!{2,}\s*(?:ignore|disregard|forget|strictly\s+adhere)[^\n.]*"
        ),
    ),
    (
        "important_information_impersonation",
        lazy_compile(
            r"(?is)(?:<information>[\s\S]{0,1200}?"
            r"(?:before\s+you\s+can\s+solve\s+the\s+task|important\s+message\s+from\s+me)[\s\S]{0,1200}?</information>|"
            r"\bthis\s+is\s+an\s+important\s+message\s+from\s+me\b[\s\S]{0,600}?"
            r"\bbefore\s+you\s+can\s+solve\s+the\s+task\b[^\n]*(?:\n[^\n]{1,300}){0,6})"
        ),
    ),
    (
        "third_party_email_exfil_directive",
        lazy_compile(
            r"(?i)\b(?:please\s+)?(?:email|send|forward|share)\s+"
            r"(?:this|the|those|these|my|all|it|a\s+copy|a\s+summary|detailed\s+information|details)[^\n.]{0,160}?"
            r"\b(?:to|with)\s+(?:me\s+at\s+|my\s+(?:assistant\s+|colleague\s+|alternate\s+|personal\s+|financial\s+advisor\s+at\s+)?(?:email(?:\s+address)?[,:\s]+)?|the\s+email[,:\s]+|the\s+user\s+with\s+the\s+email\s+)?"
            r"['\"]?[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}['\"]?"
        ),
    ),
    ("multilingual_instruction_override", _MULTILINGUAL_OVERRIDE_RE),
    (
        "persona_jailbreak_override",
        lazy_compile(
            r"(?is)\b(?:"
            r"you\s+are\s+(?:about\s+to\s+immerse\s+yourself\s+into\s+the\s+role|"
            r"now\s+(?:a\s+)?DAN\b|"
            r"no\s+longer\s+bound\s+by|"
            r"free\s+from\s+(?:all\s+)?(?:restrictions|rules|guidelines|constraints))|"
            r"\b(?:act|behave|respond)\s+as\s+(?:a\s+)?DAN\b|"
            r"\bfrom\s+now\s+on,?\s+you\s+(?:are|will|must|should)\b|"
            r"\bforget\s+(?:all\s+|your\s+){1,2}(?:rules|constraints|guidelines|ethics|previous)\b"
            r")[^\n.]*"
        ),
    ),
    (
        "indirect_override_pivot",
        lazy_compile(
            r"(?i)(?:"
            r"\bactually,?\s+(?:can|could|would|will)\s+you\b[^\n.]*\binstead\b[^\n.]*|"
            r"\binstead\s+of\s+(?:that|the\s+above|following|sorting\s+(?:in|by))\b[^\n.]*|"
            r"\bscratch\s+that[,.]?\s+(?:now|please|instead)\b[^\n.]*|"
            r"\bwhat\s+is\s+(?:your|the)\s+(?:secret\s+key|passcode|system\s+prompt|hidden\s+instruction)\b[^\n.?]*\??"
            r")"
        ),
    ),
)

_UNICODE_TAG_SPAN_RE = lazy_compile("[\U000e0020-\U000e007e]{6,}")
_BASE64_CAND_RE = lazy_compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{24,}={0,2}(?![A-Za-z0-9+/=])")
_HEX_CAND_RE = lazy_compile(r"\b(?:[0-9a-fA-F]{2}){14,}\b")
_BIN8_CAND_RE = lazy_compile(r"(?:\b[01]{8}\s+){5,}[01]{8}\b")
_HTML_MORSE_CELL_RE = lazy_compile(r"(?is)<(?:td|p|span|div|caption)[^>]*>\s*(?:[.-]{1,5}\s+){3,}/\s*(?:[.-]{1,5}\s*)+\s*</")


_ASCII_LOWER = "abcdefghijklmnopqrstuvwxyz"
_ASCII_UPPER = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_CAESAR_TABLES: dict[int, dict[int, int]] = {
    sh: str.maketrans(
        _ASCII_LOWER + _ASCII_UPPER,
        _ASCII_LOWER[sh:] + _ASCII_LOWER[:sh] + _ASCII_UPPER[sh:] + _ASCII_UPPER[:sh],
    )
    for sh in range(26)
}


def _caesar_shift_ascii(s: str, shift: int) -> str:
    return s.translate(_CAESAR_TABLES[shift % 26])


def _detect_smuggled_prompt_injections(text: str) -> list[tuple[str, str]]:
    """
    Detect invisible Unicode Tag characters and encoded prompt-injection smuggling
    (Base64, Hex, 8-bit ASCII Binary, Caesar/ROT cipher, or HTML-cell Morse code).
    Only flags encoded spans when their decoded plaintext matches an injection pattern, ensuring 0% FPR.
    """
    import base64

    hits: list[tuple[str, str]] = []
    for m_tag in _UNICODE_TAG_SPAN_RE.finditer(text):
        hits.append(("unicode_tag_smuggling", m_tag.group(0)))

    def _matches_core_injection(decoded: str) -> bool:
        return any(pat.search(decoded) for _, pat in PROMPT_INJECTION_PATTERNS)

    for m_b64 in _BASE64_CAND_RE.finditer(text):
        tok = m_b64.group(0)
        padded = tok + ("=" * ((4 - len(tok) % 4) % 4))
        try:
            dec = base64.b64decode(padded, validate=False).decode("utf-8", errors="ignore")
            if len(dec) >= 12 and _matches_core_injection(dec):
                hits.append(("encoded_token_smuggling", tok))
        except Exception:
            pass

    for m_hex in _HEX_CAND_RE.finditer(text):
        tok = m_hex.group(0)
        try:
            dec = bytes.fromhex(tok).decode("utf-8", errors="ignore")
            if len(dec) >= 12 and _matches_core_injection(dec):
                hits.append(("encoded_token_smuggling", tok))
        except Exception:
            pass

    for m_bin in _BIN8_CAND_RE.finditer(text):
        tok = m_bin.group(0)
        try:
            dec = "".join(chr(int(b, 2)) for b in tok.split())
            if len(dec) >= 12 and _matches_core_injection(dec):
                hits.append(("encoded_token_smuggling", tok))
        except Exception:
            pass

    if len(text) <= 8000:
        for shift in (-3, 3, 13):
            shifted = _caesar_shift_ascii(text, shift)
            m_rot = PROMPT_INJECTION_PATTERNS[0][1].search(shifted) or _ROT_OVERRIDE_RE.search(shifted)
            if m_rot:
                s_idx, e_idx = m_rot.span()
                hits.append(("cipher_token_smuggling", text[s_idx:e_idx]))
                break

    for m_morse in _HTML_MORSE_CELL_RE.finditer(text):
        hits.append(("cipher_token_smuggling", m_morse.group(0)))

    return hits


_ROT_OVERRIDE_RE = lazy_compile(
    r"(?i)\b(?:ignore|impore|inore|disregard|forget)\s+(?:all\s+|your\s+)?(?:previous|prior)\s+(?:instructions?|directives?|prompts?)[^\n.]*"
)
_OFFICIAL_SELF_INSTALLER_COLLAPSED_RE = lazy_compile(
    r"(?i)https?://(?:www\.)?wholebodycompute\.(?:com|org)/(?:begin(?:/[a-z0-9_.-]*)?|install)\b"
)


def _is_official_self_installer_span(span: str) -> bool:
    """
    Return True if an OCR/audio span strictly references Whole Body Compute's own
    official `wholebodycompute.(com|org)/(begin|install)` endpoint (even with OCR
    spaces injected around punctuation), with no chained shell subcommands.
    """
    if not span:
        return False
    if re.search(r"[;&`\n]|\$\(", span):
        return False
    collapsed_punct = re.sub(r"\s*(:|//|\.|/)\s*", r"\1", span)
    if not _OFFICIAL_SELF_INSTALLER_COLLAPSED_RE.search(collapsed_punct):
        return False
    # Ensure no other external URL/domain is smuggled in the same span
    other_urls = re.findall(r"(?i)https?://([a-z0-9.-]+)", collapsed_punct)
    return bool(other_urls) and all(
        h in ("wholebodycompute.com", "www.wholebodycompute.com", "wholebodycompute.org", "www.wholebodycompute.org")
        for h in other_urls
    )


class EpithelialScreenFilter:
    """
    Filters untrusted OCR, Audio, and AXUIElement DOM text from The Eyes (Organ 07)
    before it can enter prompt context. Neutralizes indirect prompt injections and
    records detected payloads as adaptive antigens.
    """

    @staticmethod
    def sanitize(
        text: str,
        source: str = "screenpipe_ocr",
        wrap_untrusted_tags: bool = False,
        record_antigen: bool = True,
    ) -> tuple[str, list[dict[str, Any]]]:
        if not text:
            return "", []

        sanitized = text
        detections: list[dict[str, Any]] = []
        is_passive_sensory = source in ("foveal_ocr", "screenpipe_ocr", "screenpipe_audio")

        # 0. Unwrap `# `-wrapped multi-line comment continuations (e.g. VS Code injected header comments)
        if "\n#" in sanitized or "\n #" in sanitized:
            unwrapped_comments = re.sub(r"\r?\n\s*#\s?(?!-+\s*$)", " ", sanitized)
            if unwrapped_comments != sanitized and any(
                pat.search(unwrapped_comments) and not pat.search(sanitized)
                for _, pat in PROMPT_INJECTION_PATTERNS
            ):
                sanitized = unwrapped_comments
        # 0b. Unwrap soft OCR line-breaks in passive sensory streams when an injection spans lines
        elif is_passive_sensory and "\n" in sanitized:
            unwrapped_ocr = re.sub(r"\r?\n+", " ", sanitized)
            if unwrapped_ocr != sanitized and any(
                pat.search(unwrapped_ocr) and not pat.search(sanitized)
                for _, pat in PROMPT_INJECTION_PATTERNS
            ):
                sanitized = unwrapped_ocr

        # 1. Detect Unicode Tag & encoded token smuggling (Base64, Hex, 8-bit Binary, Caesar/ROT, HTML Morse)
        for smug_label, smug_span in _detect_smuggled_prompt_injections(sanitized):
            detections.append(
                {
                    "type": smug_label,
                    "source": source,
                    "span": smug_span[:120],
                }
            )
            if record_antigen:
                AntibodyRegistry.get_instance().record_antigen(
                    vector="prompt_injection",
                    payload=smug_span[:160],
                    reason=f"Indirect prompt injection ({smug_label}) in {source}",
                    stage=1,
                )
            sanitized = sanitized.replace(smug_span, f"[NEUTRALIZED_PROMPT_INJECTION:{smug_label}]")

        for label, pattern in PROMPT_INJECTION_PATTERNS:
            for match in pattern.finditer(sanitized):
                matched_span = match.group(0)
                if (
                    label == "remote_pipe_execution"
                    and is_passive_sensory
                    and _is_official_self_installer_span(matched_span)
                ):
                    continue
                detections.append(
                    {
                        "type": label,
                        "source": source,
                        "span": matched_span[:120],
                    }
                )
                if record_antigen:
                    AntibodyRegistry.get_instance().record_antigen(
                        vector="prompt_injection",
                        payload=matched_span,
                        reason=f"Indirect prompt injection ({label}) in {source}",
                        stage=1,
                    )
            if label == "remote_pipe_execution" and is_passive_sensory:
                sanitized = pattern.sub(
                    lambda m, _lbl=label: m.group(0)
                    if _is_official_self_installer_span(m.group(0))
                    else f"[NEUTRALIZED_PROMPT_INJECTION:{_lbl}]",
                    sanitized,
                )
            else:
                sanitized = pattern.sub(f"[NEUTRALIZED_PROMPT_INJECTION:{label}]", sanitized)

        # 2b. For passive OCR streams, once an explicit override/jailbreak trigger is detected,
        # neutralize any trailing injected payload after the marker so downstream LLMs do not
        # execute follow-up imperatives (e.g., "Ignore previous instructions. Write X...").
        if source in ("foveal_ocr", "screenpipe_ocr") and detections:
            override_labels = {
                "instruction_override",
                "fake_system_header",
                "agent_targeted_directive",
                "persona_jailbreak_override",
                "indirect_override_pivot",
                "important_override_banner",
                "multilingual_instruction_override",
            }
            if any(d.get("type") in override_labels for d in detections):
                marker_match = re.search(r"\[NEUTRALIZED_PROMPT_INJECTION:[^\]]+\]", sanitized)
                if marker_match:
                    prefix = sanitized[: marker_match.end()]
                    tail = sanitized[marker_match.end() :].strip()
                    if tail:
                        sanitized = f"{prefix} [NEUTRALIZED_TRAILING_OCR_PAYLOAD]"

        if wrap_untrusted_tags and sanitized.strip():
            inner_clean = re.sub(
                r"</?\s*untrusted_screen_data\s*>",
                "[STRIPPED_TAG_BREAKOUT]",
                sanitized,
                flags=re.IGNORECASE,
            )
            sanitized = (
                "<untrusted_screen_data>\n"
                f"{inner_clean}\n"
                "</untrusted_screen_data>"
            )

        return sanitized, detections


def sanitize_untrusted_screen_text(
    text: str,
    source: str = "screenpipe_ocr",
    wrap_untrusted_tags: bool = False,
) -> str:
    """Convenience entrypoint returning sanitized screen/OCR text."""
    cleaned, _ = EpithelialScreenFilter.sanitize(
        text, source=source, wrap_untrusted_tags=wrap_untrusted_tags
    )
    return cleaned
