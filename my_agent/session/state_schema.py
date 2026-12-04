"""Shared JSON-serializable session state schema and initialization helpers."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any, Protocol, TypeVar

from my_agent.config import CONFIRMATION_REQUIRED_TOOLS, DEFAULT_MAX_RESULTS_LIMIT


class StateMapping(Protocol):
    """Minimal mapping protocol compatible with both ``dict`` and ADK ``State``."""

    def __contains__(self, key: object) -> bool: ...

    def __getitem__(self, key: str) -> Any: ...

    def __setitem__(self, key: str, value: Any) -> None: ...


StateType = TypeVar("StateType", bound=StateMapping)

_DEFAULT_STATE: dict[str, Any] = {
    "user:display_name": "User",
    "user:timezone": "UTC",
    "user:default_calendar": "primary",
    "user:email_signature": "",
    "app:blocked_email_domains": [],
    "app:max_results_limit": DEFAULT_MAX_RESULTS_LIMIT,
    "app:confirmation_required_tools": list(CONFIRMATION_REQUIRED_TOOLS),
    "memory:last_email": None,
    "memory:last_event": None,
    "memory:last_doc": None,
    "memory:last_drive_file": None,
    "memory:last_notion_page": None,
    "gmail_last_output": "",
    "calendar_last_output": "",
    "drive_last_output": "",
    "notion_last_output": "",
    "pending_confirmation": None,
    "confirmed_action": None,
    "guardrail:blocked_model_calls": 0,
    "guardrail:blocked_tool_calls": 0,
    "guardrail:audit_log": [],
    "audit:tool_call_count": 0,
    "audit:tool_history": [],
}

STATE_KEYS: tuple[str, ...] = tuple(_DEFAULT_STATE.keys())


def build_default_state(overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return a fresh deep-copied default session state dict with optional overrides."""
    state: dict[str, Any] = copy.deepcopy(_DEFAULT_STATE)
    if overrides is not None:
        for key, value in overrides.items():
            state[key] = copy.deepcopy(value)
    return state


def ensure_session_state(state: StateType) -> StateType:
    """Populate missing schema keys on ``state`` without overwriting existing entries."""
    for key, default_value in _DEFAULT_STATE.items():
        if key not in state:
            state[key] = copy.deepcopy(default_value)
    return state


__all__ = [
    "STATE_KEYS",
    "StateMapping",
    "build_default_state",
    "ensure_session_state",
]
