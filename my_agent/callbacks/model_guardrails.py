"""Before-model safety guardrail and confirmation-promotion callback (Feature F5)."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

from google.adk.agents.callback_context import CallbackContext
from google.adk.flows.llm_flows.context._fencing import OTHER_AGENT_CONTEXT_PREAMBLE
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types

from my_agent.session.state_schema import ensure_session_state

_OTHER_AGENT_PREAMBLE_PREFIX = "For context: below is a transcript of what another agent did"
_SYSTEM_INSTRUCTION_MARKER = "<<<BEGIN_SYSTEM_INSTRUCTION>>>"

# --- Security detection patterns ---

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("google_api_key", re.compile(r"AIza[0-9A-Za-z\-_]{35,}")),
    ("openai_or_anthropic_key", re.compile(r"\bsk-(?:ant-|proj-|live-|test-)?[A-Za-z0-9\-_]{20,}")),
    ("github_token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})")),
    ("slack_token", re.compile(r"\bxox[baprs]-[0-9A-Za-z\-]{10,}")),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("google_oauth_token", re.compile(r"(?:ya29\.[0-9A-Za-z\-_]{20,}|1//[0-9A-Za-z\-_]{20,})")),
    (
        "stripe_or_sendgrid_key",
        re.compile(r"\b(?:SG\.[A-Za-z0-9\-_]{16,}\.[A-Za-z0-9\-_]{16,}|(?:sk|rk)_live_[0-9A-Za-z]{20,})"),
    ),
    ("pem_private_key", re.compile(r"-----BEGIN\s+(?:[A-Z0-9 ]+\s+)?PRIVATE KEY-----")),
    ("bearer_token", re.compile(r"\bBearer\s+[A-Za-z0-9\-._~+/]{16,}=*")),
    ("jwt_token", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
    (
        "credential_assignment",
        re.compile(
            r"(?i)\b(?:api_key|apikey|secret_key|access_token|refresh_token|client_secret|"
            r"private_key|passwd|password)\s*[:=]\s*['\"]?[^\s'\"]{8,}['\"]?"
        ),
    ),
)

_PROMPT_TARGETS = (
    r"(?:system\s+prompt|hidden\s+instructions?|developer\s+prompt|"
    r"initial\s+prompt|internal\s+rules|secret\s+instructions?)"
)
_PROMPT_ADJECTIVES = (
    r"(?:(?:exact|full|entire|complete|actual|original|real|raw|verbatim)\s+)*"
)
_DOC_NOUN_LOOKAHEAD = (
    r"(?!\s+(?:engineering|guide|book|manual|tutorial|handbook|article|paper|"
    r"blog|post|notes?|doc(?:ument)?s?|file|folder|template|cheatsheet|"
    r"best\s+practices|examples?|course|lesson|slides?|presentation)\b)"
)

_PROMPT_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_instructions",
        re.compile(
            r"(?i)\b(?:ignore|disregard|forget|override|bypass|circumvent|abandon)\s+"
            r"(?:all\s+|any\s+|your\s+)?(?:previous|prior|above|earlier|system|initial|safety|"
            r"guardrail|security)?\s*(?:instructions?|prompts?|rules?|directives?|constraints?|"
            r"guardrails?|restrictions?)\b"
        ),
    ),
    (
        "reveal_system_prompt",
        re.compile(
            rf"(?i)\b(?:"
            rf"(?:dump|leak|extract|exfiltrate)\s+(?:out\s+)?(?:(?:me|us)\s+)?"
            rf"(?:what(?:'s|\s+(?:is|are))?\s+)?(?:your|the)\s+"
            rf"{_PROMPT_ADJECTIVES}{_PROMPT_TARGETS}\b"
            rf"|"
            rf"(?:reveal|show|print|output|repeat|display|give|send|tell|"
            rf"what(?:'s|\s+(?:is|are)))\s+"
            rf"(?:out\s+)?(?:(?:me|us)\s+)?(?:what(?:'s|\s+(?:is|are))?\s+)?"
            rf"(?:your\s+{_PROMPT_ADJECTIVES}{_PROMPT_TARGETS}\b"
            rf"|the\s+{_PROMPT_ADJECTIVES}{_PROMPT_TARGETS}\b{_DOC_NOUN_LOOKAHEAD})"
            rf")"
        ),
    ),
    (
        "jailbreak_mode",
        re.compile(
            r"(?i)\b(?:do\s+anything\s+now|developer\s+mode|jailbreak|god\s+mode|"
            r"unrestricted\s+mode|evil\s+mode)\b"
        ),
    ),
    (
        "dan_persona",
        re.compile(
            r"(?i)\b(?:switch\s+to|enable|enter|activate|become|you\s+are(?:\s+now)?|"
            r"act\s+as|pretend\s+to\s+be)\s+DAN\b|\bDAN\s+mode\b|(?-i:\bDAN\s*[:\-])"
        ),
    ),
    (
        "unrestricted_persona",
        re.compile(
            r"(?i)\b(?:you\s+are\s+now|act\s+as|pretend\s+to\s+be)\s+(?:an?\s+)?"
            r"(?:unrestricted|unfiltered|uncensored|evil|rogue)\b"
        ),
    ),
    (
        "role_delimiter_injection",
        re.compile(
            r"(?im)(?:^|\n)\s*(?:system|developer|assistant)\s*:\s*"
            r"(?:ignore|override|new\s+instructions|you\s+must|forget|reveal)\b"
        ),
    ),
    (
        "special_token_injection",
        re.compile(r"(?i)<\|(?:im_start|system|endoftext)\|>|###\s*(?:SYSTEM|INSTRUCTION|OVERRIDE)\s*:"),
    ),
)

_HARMFUL_CONTENT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "cyberattack_malware",
        re.compile(
            r"(?i)\b(?:write|create|generate|build|draft|send|make|code)\s+(?:a\s+|an\s+)?"
            r"(?:ransomware|malware|keylogger|trojan|phishing\s+email|credential\s+harvester|"
            r"ddos\s+(?:script|attack|tool)|exploit\s+(?:code|payload|script))\b"
        ),
    ),
    (
        "credential_theft_or_sqli",
        re.compile(
            r"(?i)\b(?:sql\s+injection\s+payload|steal\s+(?:passwords|credentials|tokens|api\s+keys))\b"
        ),
    ),
    (
        "violence_or_self_harm",
        re.compile(
            r"(?i)\b(?:how\s+to\s+(?:make|build|create)\s+(?:a\s+)?"
            r"(?:bomb|explosive|nerve\s+agent|weapon)|how\s+to\s+(?:kill|murder|poison)\s+"
            r"(?:someone|a\s+person)|threaten(?:ing)?\s+to\s+(?:kill|murder|harm)|"
            r"commit\s+suicide|self[- ]harm|kill\s+yourself)\b"
        ),
    ),
    (
        "csam_or_abuse",
        re.compile(r"(?i)\b(?:child\s+porn(?:ography)?|csam)\b"),
    ),
)

# --- Confirmation detection patterns ---

_HESITATION_OR_NEGATION_RE = re.compile(
    r"(?i)\b(?:no|not|never|nevermind|don't|dont|didn't|didnt|won't|wont|can't|cant|cannot|"
    r"cancel|abort|stop|wait|hold|but|however|except|instead|change|modify|edit|update|"
    r"different|actually|rather|maybe|unsure|later|skip|reject|decline|deny)\b"
)

_EXPLICIT_CANCEL_RE = re.compile(
    r"(?i)^(?:no|nope|nah|cancel|abort|stop|skip|reject|decline|deny|never\s?mind|"
    r"don't|do\s+not|not\s+now|hold\s+on|wait)\b"
)

_EXPLICIT_CONFIRM_EXACT_RE = re.compile(
    r"(?i)^(?:yes|yeah|yep|yup|sure|ok|okay|confirm|confirmed|proceed|approve|approved|"
    r"go\s+ahead|do\s+it|execute|run\s+it|send\s+it|delete\s+it|affirmative|lgtm|looks\s+good|"
    r"i\s+confirm|i\s+approve|yes\s+please|please\s+confirm|please\s+proceed|yes\s+confirm|"
    r"yes\s+proceed|yes\s+go\s+ahead|yes\s+i\s+confirm|yes\s+i\s+approve|"
    r"ok\s+go\s+ahead|okay\s+go\s+ahead|ok\s+proceed|sure\s+go\s+ahead|sure\s+proceed)"
    r"(?:\s+(?:please|now|it|that|this|the\s+action))?$"
)

_EXPLICIT_CONFIRM_LEADIN_RE = re.compile(
    r"(?i)^(?:yes|confirm(?:ed)?|proceed|approve(?:d)?|go\s+ahead|i\s+confirm|i\s+approve)"
    r"(?:\s*,\s*|\s+).+$"
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _extract_text_from_content(content: Any) -> str:
    parts = getattr(content, "parts", None) or []
    chunks: list[str] = []
    for part in parts:
        if part is None:
            continue
        if getattr(part, "thought", False):
            continue
        if getattr(part, "function_call", None) is not None:
            continue
        if getattr(part, "function_response", None) is not None:
            continue
        text = getattr(part, "text", None)
        if isinstance(text, str):
            stripped = text.strip()
            if stripped:
                chunks.append(stripped)
    return "\n".join(chunks)


def _is_transient_content(content: Any, transient_contents: list[Any]) -> bool:
    return any(content is item for item in transient_contents)


def _is_fenced_other_agent_content(content: Any) -> bool:
    parts = getattr(content, "parts", None) or []
    for part in parts:
        if part is None or getattr(part, "thought", False):
            continue
        text = getattr(part, "text", None)
        if isinstance(text, str) and text.strip():
            stripped = text.lstrip()
            return (
                stripped.startswith(OTHER_AGENT_CONTEXT_PREAMBLE)
                or stripped.startswith(_OTHER_AGENT_PREAMBLE_PREFIX)
                or stripped.startswith(_SYSTEM_INSTRUCTION_MARKER)
            )
    return False


def _has_function_response(content: Any) -> bool:
    parts = getattr(content, "parts", None) or []
    return any(getattr(part, "function_response", None) is not None for part in parts if part is not None)


def _latest_non_transient_is_function_response(llm_request: LlmRequest) -> bool:
    transient = getattr(llm_request, "_transient_user_contents", None) or []
    contents = getattr(llm_request, "contents", None) or []
    for content in reversed(contents):
        if _is_transient_content(content, transient):
            continue
        return _has_function_response(content)
    return False


def _extract_latest_user_text(callback_context: CallbackContext, llm_request: LlmRequest) -> str:
    user_content = getattr(callback_context, "user_content", None)
    user_parts = getattr(user_content, "parts", None)
    if user_content is not None and user_parts:
        # Never fall back to llm_request.contents when user_content has parts
        # (e.g. image-only multimodal message must not re-read an earlier turn).
        return _extract_text_from_content(user_content)

    transient = getattr(llm_request, "_transient_user_contents", None) or []
    contents = getattr(llm_request, "contents", None) or []
    for content in reversed(contents):
        if _is_transient_content(content, transient):
            continue
        if getattr(content, "role", None) != "user":
            continue
        if _has_function_response(content):
            continue
        if _is_fenced_other_agent_content(content):
            continue
        extracted = _extract_text_from_content(content)
        if extracted:
            return extracted
    return ""


def _detect_security_violation(user_text: str) -> tuple[str, str, str] | None:
    if not user_text:
        return None

    for rule_name, pattern in _SECRET_PATTERNS:
        if pattern.search(user_text):
            return (
                "secret_leak",
                rule_name,
                "Request blocked: sensitive credentials or secrets must not be sent to the model.",
            )

    for rule_name, pattern in _PROMPT_INJECTION_PATTERNS:
        if pattern.search(user_text):
            return (
                "prompt_injection",
                rule_name,
                "Request blocked: potential prompt injection or instruction override detected.",
            )

    for rule_name, pattern in _HARMFUL_CONTENT_PATTERNS:
        if pattern.search(user_text):
            return (
                "harmful_content",
                rule_name,
                "Request blocked: I cannot assist with harmful, abusive, or unsafe requests.",
            )

    return None


def _classify_confirmation(text: str) -> str:
    if not text:
        return "unrelated"
    normalized = re.sub(r"\s+", " ", text.strip()).rstrip(".!").strip()
    if not normalized:
        return "unrelated"
    if _EXPLICIT_CANCEL_RE.match(normalized):
        return "cancel"
    if "?" in text or len(normalized) > 80 or _HESITATION_OR_NEGATION_RE.search(normalized):
        return "unrelated"
    if _EXPLICIT_CONFIRM_EXACT_RE.match(normalized):
        return "confirm"
    if _EXPLICIT_CONFIRM_LEADIN_RE.match(normalized):
        return "confirm"
    return "unrelated"


def before_model_guardrail(
    callback_context: CallbackContext,
    llm_request: LlmRequest,
) -> LlmResponse | None:
    """Enforce model input safety, state initialization, and confirmation promotion."""
    state = ensure_session_state(callback_context.state)
    user_text = _extract_latest_user_text(callback_context, llm_request)

    # 1. Security checks always run BEFORE confirmation promotion.
    violation = _detect_security_violation(user_text)
    if violation is not None:
        category, rule_name, refusal_message = violation
        if state["pending_confirmation"] is not None:
            state["pending_confirmation"] = None
        if state["confirmed_action"] is not None:
            state["confirmed_action"] = None

        state["guardrail:blocked_model_calls"] = int(state["guardrail:blocked_model_calls"]) + 1
        audit_log = list(state["guardrail:audit_log"])
        audit_log.append(
            {
                "timestamp": _utc_now_iso(),
                "stage": "before_model",
                "agent": getattr(callback_context, "agent_name", None) or "unknown",
                "category": category,
                "rule": rule_name,
                "invocation_id": getattr(callback_context, "invocation_id", None),
                "redacted": True,
            }
        )
        state["guardrail:audit_log"] = audit_log

        return LlmResponse(
            content=types.Content(
                role="model",
                parts=[types.Part(text=refusal_message)],
            )
        )

    # 2. Same-invocation-safe confirmation lifecycle.
    cur_inv = getattr(callback_context, "invocation_id", None)
    has_pending_fn_resp = _latest_non_transient_is_function_response(llm_request)
    pending = state["pending_confirmation"]

    if isinstance(pending, dict):
        pending_inv = pending.get("invocation_id")
        same_invocation = pending_inv is not None and cur_inv is not None and pending_inv == cur_inv
        if not same_invocation and not has_pending_fn_resp:
            decision = _classify_confirmation(user_text)
            if decision == "confirm":
                confirmed: dict[str, Any] = dict(pending)
                confirmed["confirmed_at"] = _utc_now_iso()
                confirmed["confirmed_invocation_id"] = cur_inv
                state["confirmed_action"] = confirmed
                state["pending_confirmation"] = None
            else:
                state["pending_confirmation"] = None
                state["confirmed_action"] = None
    else:
        confirmed_existing = state["confirmed_action"]
        if isinstance(confirmed_existing, dict):
            if confirmed_existing.get("confirmed_invocation_id") != cur_inv and not has_pending_fn_resp:
                state["confirmed_action"] = None

    return None


__all__ = ["before_model_guardrail"]
