"""Before-tool validation, confirmation gate, and audit callback (Feature F6)."""

from __future__ import annotations

import email.utils
import hashlib
import json
import math
import re
from datetime import datetime, timezone
from typing import Any

from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext

from my_agent.config import DEFAULT_MAX_RESULTS_LIMIT, TOOL_HISTORY_LIMIT
from my_agent.session.state_schema import StateMapping, ensure_session_state

_EMAIL_VALIDATION_TOOLS = frozenset({"send_email", "create_draft_email"})
_EMAIL_ADDR_RE = re.compile(r"^[^\s@<>()\[\],;:\"\\]+@[^\s@<>()\[\],;:\"\\]+\.[^\s@<>()\[\],;:\"\\]+$")

# (required_params, optional_if_present_params)
_TARGET_VALIDATION_TOOLS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "delete_email_label": (("label_id",), ()),
    "delete_calendar_event": (("event_name_or_id",), ("calendar_name_or_id",)),
    "delete_google_doc": (("document_identifier",), ()),
    "google_drive_delete_file": (("file_identifier",), ()),
    "google_drive_move_file": (("file_identifier", "destination_folder_identifier"), ()),
}

_WILDCARD_OR_BROAD_TARGETS = frozenset(
    {
        "*",
        "**",
        "*.*",
        "?",
        "all",
        "everything",
        "any",
        "all files",
        "all docs",
        "all documents",
        "all events",
        "all labels",
        "all emails",
    }
)
_PUNCTUATION_ONLY_TARGET_RE = re.compile(r"^[\*\?\.\s/\\]+$")

# tool_name -> (param_name, tool_default)
_PAGINATION_TOOL_SPECS: dict[str, tuple[str, int]] = {
    "read_email": ("max_results", 10),
    "search_emails": ("max_results", 10),
    "read_latest_emails": ("limit", 25),
    "list_calendar_events": ("max_results", 250),
    "search_calendar_events": ("max_results", 50),
    "list_google_docs": ("max_results", 50),
    "search_google_docs": ("max_results", 20),
    "google_drive_search": ("limit", 20),
}

_REDACTED_ARG_KEYS = frozenset(
    {
        "body",
        "html_body",
        "content",
        "token",
        "access_token",
        "refresh_token",
        "api_key",
        "secret",
        "client_secret",
        "private_key",
        "password",
    }
)

_SECRET_VALUE_RE = re.compile(
    r"(?:AIza[0-9A-Za-z\-_]{35,}"
    r"|\bsk-(?:ant-|proj-|live-|test-)?[A-Za-z0-9\-_]{20,}"
    r"|\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})"
    r"|\bxox[baprs]-[0-9A-Za-z\-]{10,}"
    r"|\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"
    r"|ya29\.[0-9A-Za-z\-_]{20,}"
    r"|1//[0-9A-Za-z\-_]{20,}"
    r"|\b(?:SG\.[A-Za-z0-9\-_]{16,}\.[A-Za-z0-9\-_]{16,}|(?:sk|rk)_live_[0-9A-Za-z]{20,})"
    r"|\bBearer\s+[A-Za-z0-9\-._~+/]{16,}=*"
    r"|\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"
    r"|-----BEGIN\s+(?:[A-Z0-9 ]+\s+)?PRIVATE KEY-----"
    r"|(?i:\b(?:api_key|apikey|secret_key|access_token|refresh_token|client_secret|"
    r"private_key|passwd|password)\s*[:=]\s*['\"]?[^\s'\"]{8,}['\"]?))"
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _block_tool(
    state: StateMapping,
    tool: BaseTool,
    tool_context: ToolContext,
    *,
    reason: str,
    category: str,
    status: str = "blocked",
    **extra: Any,
) -> dict[str, Any]:
    state["guardrail:blocked_tool_calls"] = int(state["guardrail:blocked_tool_calls"]) + 1
    audit_log = list(state["guardrail:audit_log"])
    audit_log.append(
        {
            "timestamp": _utc_now_iso(),
            "stage": "before_tool",
            "tool": tool.name,
            "agent": getattr(tool_context, "agent_name", None) or "unknown",
            "category": category,
            "reason": reason,
            "invocation_id": getattr(tool_context, "invocation_id", None),
        }
    )
    state["guardrail:audit_log"] = audit_log
    result: dict[str, Any] = {
        "status": status,
        "tool": tool.name,
        "error": reason,
    }
    result.update(extra)
    return result


def _parse_and_validate_addresses(raw: str) -> list[str] | None:
    if any(ord(c) < 32 or ord(c) == 127 for c in raw):
        return None
    parsed = email.utils.getaddresses([raw])
    if not parsed:
        return None
    addresses: list[str] = []
    for _, addr in parsed:
        if not addr or not isinstance(addr, str):
            return None
        cleaned = addr.strip()
        if not _EMAIL_ADDR_RE.match(cleaned):
            return None
        _, domain = cleaned.rsplit("@", 1)
        if domain.startswith(".") or domain.endswith(".") or ".." in domain:
            return None
        addresses.append(cleaned.lower())
    return addresses


def _validate_email_args(args: dict[str, Any], state: StateMapping) -> str | None:
    subject = args.get("subject")
    if isinstance(subject, str) and any(ord(c) < 32 or ord(c) == 127 for c in subject):
        return "Email subject must not contain control characters (header injection rejected)."

    to_raw = args.get("to")
    if not isinstance(to_raw, str) or not to_raw.strip():
        return "Missing or empty required 'to' email recipient."

    blocked_domains = {
        d.strip().lower().lstrip("@")
        for d in (state["app:blocked_email_domains"] or [])
        if isinstance(d, str) and d.strip()
    }

    for field_name, required in (("to", True), ("cc", False), ("bcc", False)):
        if field_name not in args or args[field_name] is None:
            if required:
                return "Missing or empty required 'to' email recipient."
            continue
        raw = args[field_name]
        if not isinstance(raw, str):
            return f"Email field '{field_name}' must be a string."
        if not raw.strip():
            if required:
                return "Missing or empty required 'to' email recipient."
            continue

        addresses = _parse_and_validate_addresses(raw)
        if addresses is None:
            return f"Invalid email address or header format in '{field_name}'."

        for addr in addresses:
            domain = addr.rsplit("@", 1)[1].lower()
            if any(domain == blocked or domain.endswith(f".{blocked}") for blocked in blocked_domains):
                return f"Recipient domain '{domain}' in '{field_name}' is blocked by policy."

    return None


def _is_invalid_target(value: Any) -> str | None:
    if not isinstance(value, str):
        return "target identifier must be a non-empty string."
    stripped = value.strip()
    if not stripped:
        return "target identifier must not be empty or whitespace."
    lowered = stripped.lower()
    if (
        lowered in _WILDCARD_OR_BROAD_TARGETS
        or "*" in stripped
        or bool(_PUNCTUATION_ONLY_TARGET_RE.match(lowered))
    ):
        return f"wildcard or overly broad target identifier '{stripped}' is not allowed."
    return None


def _validate_target_args(tool_name: str, args: dict[str, Any]) -> str | None:
    spec = _TARGET_VALIDATION_TOOLS.get(tool_name)
    if spec is None:
        return None
    required_params, optional_if_present = spec
    for param in required_params:
        err = _is_invalid_target(args.get(param))
        if err is not None:
            return f"Invalid '{param}': {err}"
    for param in optional_if_present:
        if param in args:
            err = _is_invalid_target(args.get(param))
            if err is not None:
                return f"Invalid '{param}': {err}"
    return None


def _resolve_max_results_cap(state: StateMapping) -> int:
    raw = state["app:max_results_limit"]
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
        return DEFAULT_MAX_RESULTS_LIMIT
    return raw


def _clamp_pagination_args(tool_name: str, args: dict[str, Any], state: StateMapping) -> str | None:
    cap = _resolve_max_results_cap(state)
    spec = _PAGINATION_TOOL_SPECS.get(tool_name)

    for key in ("max_results", "limit"):
        if key not in args:
            continue
        val = args[key]
        if val is None:
            if spec is not None and spec[0] == key:
                args[key] = min(spec[1], cap)
            else:
                args[key] = cap
            continue
        if isinstance(val, bool):
            return f"Invalid boolean value for '{key}'; expected an integer."
        if isinstance(val, int):
            parsed = val
        elif isinstance(val, float):
            if math.isnan(val) or math.isinf(val):
                return f"Invalid numeric value for '{key}'."
            parsed = int(val)
        elif isinstance(val, str):
            stripped = val.strip()
            if not re.fullmatch(r"[+-]?\d+", stripped):
                return f"Invalid string value '{val}' for '{key}'; expected an integer."
            parsed = int(stripped)
        else:
            return f"Invalid type for '{key}'; expected an integer."

        args[key] = max(1, min(parsed, cap))

    if spec is not None:
        param_name, tool_default = spec
        if param_name not in args:
            if tool_name == "list_calendar_events":
                args[param_name] = min(250, cap)
            elif cap < tool_default:
                args[param_name] = cap

    return None


def _normalize_email_field_for_fingerprint(raw: Any) -> list[str]:
    if not isinstance(raw, str) or not raw.strip():
        return []
    parsed = email.utils.getaddresses([raw])
    return sorted(addr.strip().lower() for _, addr in parsed if addr and addr.strip())


def scrub_secrets(text: str) -> str:
    """Replace recognized credential/secret substrings with ``<redacted>``."""
    return _SECRET_VALUE_RE.sub("<redacted>", text)


def _build_confirmation_fingerprint(
    tool_name: str,
    args: dict[str, Any],
) -> tuple[str, dict[str, Any], str]:
    if tool_name == "send_email":
        to_list = _normalize_email_field_for_fingerprint(args.get("to"))
        cc_list = _normalize_email_field_for_fingerprint(args.get("cc"))
        bcc_list = _normalize_email_field_for_fingerprint(args.get("bcc"))
        subject = " ".join(str(args.get("subject") or "").split())
        body = str(args.get("body") or "").strip()
        html_body = str(args.get("html_body") or "").strip()
        normalized: dict[str, Any] = {
            "to": to_list,
            "cc": cc_list,
            "bcc": bcc_list,
            "subject": subject,
            "body": body,
            "html_body": html_body,
        }
        safe_pending_args = _sanitize_args(normalized)
        summary = (
            f"send_email to {', '.join(to_list) or '(unknown)'} "
            f"(subject: {_sanitize_value(subject)!r})"
        )
    elif tool_name == "delete_calendar_event":
        raw_event_id = str(args.get("event_name_or_id") or "").strip()
        raw_calendar_id = str(args.get("calendar_name_or_id") or "primary").strip()
        event_id = raw_event_id.lower()
        calendar_id = raw_calendar_id.lower()
        normalized = {
            "event_name_or_id": event_id,
            "calendar_name_or_id": calendar_id,
        }
        safe_event_id = str(_sanitize_value(raw_event_id)).lower()
        safe_calendar_id = str(_sanitize_value(raw_calendar_id)).lower()
        safe_pending_args = {
            "event_name_or_id": safe_event_id,
            "calendar_name_or_id": safe_calendar_id,
        }
        summary = f"delete_calendar_event {safe_event_id!r} in calendar {safe_calendar_id!r}"
    elif tool_name == "google_drive_delete_file":
        file_id = str(args.get("file_identifier") or "").strip()
        permanent = bool(args.get("permanent", False))
        normalized = {"file_identifier": file_id, "permanent": permanent}
        safe_pending_args = _sanitize_args(normalized)
        summary = f"google_drive_delete_file {_sanitize_value(file_id)!r} (permanent={permanent})"
    elif tool_name == "delete_google_doc":
        doc_id = str(args.get("document_identifier") or "").strip()
        permanent = bool(args.get("permanent", False))
        normalized = {"document_identifier": doc_id, "permanent": permanent}
        safe_pending_args = _sanitize_args(normalized)
        summary = f"delete_google_doc {_sanitize_value(doc_id)!r} (permanent={permanent})"
    elif tool_name == "delete_email_label":
        label_id = str(args.get("label_id") or "").strip()
        normalized = {"label_id": label_id}
        safe_pending_args = _sanitize_args(normalized)
        summary = f"delete_email_label {_sanitize_value(label_id)!r}"
    else:
        normalized = json.loads(json.dumps(args, sort_keys=True, default=str))
        safe_pending_args = _sanitize_args(normalized)
        summary = f"{tool_name}({', '.join(sorted(normalized.keys()))})"

    canonical = json.dumps(
        {"tool_name": tool_name, "args": normalized},
        sort_keys=True,
        separators=(",", ":"),
    )
    fingerprint = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return fingerprint, safe_pending_args, summary


def _sanitize_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        scrubbed = scrub_secrets(value)
        return scrubbed if len(scrubbed) <= 120 else f"{scrubbed[:117]}..."
    if isinstance(value, list):
        return [_sanitize_value(item) for item in value[:20]]
    if isinstance(value, dict):
        return {
            str(k): ("<redacted>" if str(k).lower() in _REDACTED_ARG_KEYS else _sanitize_value(v))
            for k, v in value.items()
        }
    text = scrub_secrets(str(value))
    return text if len(text) <= 120 else f"{text[:117]}..."


def _sanitize_args(args: dict[str, Any]) -> dict[str, Any]:
    return {
        str(key): ("<redacted>" if str(key).lower() in _REDACTED_ARG_KEYS else _sanitize_value(val))
        for key, val in args.items()
    }


def before_tool_guardrail(
    tool: BaseTool,
    args: dict[str, Any],
    tool_context: ToolContext,
) -> dict[str, Any] | None:
    """Validate tool arguments, enforce confirmation gate, and audit tool calls."""
    if tool.name == "transfer_to_agent":
        return None

    state = ensure_session_state(tool_context.state)
    safe_args = args if isinstance(args, dict) else {}

    # 1. Email validation BEFORE confirmation gate.
    if tool.name in _EMAIL_VALIDATION_TOOLS:
        email_error = _validate_email_args(safe_args, state)
        if email_error is not None:
            return _block_tool(
                state,
                tool,
                tool_context,
                reason=email_error,
                category="email_validation",
            )

    # 2. Delete/move target validation BEFORE confirmation gate.
    if tool.name in _TARGET_VALIDATION_TOOLS:
        target_error = _validate_target_args(tool.name, safe_args)
        if target_error is not None:
            return _block_tool(
                state,
                tool,
                tool_context,
                reason=target_error,
                category="target_validation",
            )

    # 3. Result-limit clamping (max_results and limit).
    clamp_error = _clamp_pagination_args(tool.name, safe_args, state)
    if clamp_error is not None:
        return _block_tool(
            state,
            tool,
            tool_context,
            reason=clamp_error,
            category="limit_validation",
        )

    # 4. High-impact tool confirmation gate.
    gated_tools = {
        t for t in (state["app:confirmation_required_tools"] or []) if isinstance(t, str)
    }
    if tool.name in gated_tools:
        fingerprint, safe_pending_args, summary = _build_confirmation_fingerprint(tool.name, safe_args)
        confirmed = state["confirmed_action"]
        if (
            isinstance(confirmed, dict)
            and confirmed.get("tool_name") == tool.name
            and confirmed.get("fingerprint") == fingerprint
        ):
            state["confirmed_action"] = None
            state["pending_confirmation"] = None
        else:
            state["confirmed_action"] = None
            state["pending_confirmation"] = {
                "tool_name": tool.name,
                "fingerprint": fingerprint,
                "args": safe_pending_args,
                "summary": summary,
                "invocation_id": getattr(tool_context, "invocation_id", None),
                "created_at": _utc_now_iso(),
            }
            return _block_tool(
                state,
                tool,
                tool_context,
                reason=f"Confirmation required before executing {tool.name}.",
                category="confirmation_required",
                status="confirmation_required",
                summary=summary,
                message=(
                    f"Confirmation required before executing {summary}. "
                    "Please ask the user to explicitly confirm."
                ),
            )

    # 5. Audit logging on allowed tool calls.
    state["audit:tool_call_count"] = int(state["audit:tool_call_count"]) + 1
    history = list(state["audit:tool_history"])
    history.append(
        {
            "timestamp": _utc_now_iso(),
            "tool": tool.name,
            "agent": getattr(tool_context, "agent_name", None) or "unknown",
            "invocation_id": getattr(tool_context, "invocation_id", None),
            "args": _sanitize_args(safe_args),
            "status": "allowed",
        }
    )
    state["audit:tool_history"] = history[-TOOL_HISTORY_LIMIT:]
    return None


__all__ = ["before_tool_guardrail"]
