"""Unit tests for M1 configuration, shared session state schema, and SessionManager."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from google.adk.errors.already_exists_error import AlreadyExistsError
from google.adk.sessions import InMemorySessionService
from google.adk.sessions.state import State

from my_agent import config
from my_agent.session import (
    STATE_KEYS,
    SessionManager,
    build_default_state,
    ensure_session_state,
)

EXPECTED_STATE_DEFAULTS: dict[str, Any] = {
    "user:display_name": "User",
    "user:timezone": "UTC",
    "user:default_calendar": "primary",
    "user:email_signature": "",
    "app:blocked_email_domains": [],
    "app:max_results_limit": 50,
    "app:confirmation_required_tools": [
        "send_email",
        "delete_calendar_event",
        "google_drive_delete_file",
        "delete_google_doc",
        "delete_email_label",
    ],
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


class TestConfig:
    """Contract tests for my_agent.config."""

    def test_paths_and_directories(self) -> None:
        assert isinstance(config.PACKAGE_DIR, Path)
        assert isinstance(config.PROJECT_ROOT, Path)
        assert isinstance(config.GOOGLE_MCP_DIR, Path)
        assert config.PACKAGE_DIR.name == "my_agent"
        assert config.PROJECT_ROOT == config.PACKAGE_DIR.parent
        assert config.GOOGLE_MCP_DIR == config.PROJECT_ROOT / "google_mcp"
        assert config.PACKAGE_DIR.is_dir()
        assert config.PROJECT_ROOT.is_dir()
        assert (config.GOOGLE_MCP_DIR / "connectors").is_dir()

    def test_constants_and_exports(self) -> None:
        assert config.MODEL_NAME == "gemini-2.5-flash"
        assert config.APP_NAME == "google_workspace_assistant"
        assert config.DEFAULT_MAX_RESULTS_LIMIT == 50
        assert config.TOOL_HISTORY_LIMIT == 50
        assert isinstance(config.CONFIRMATION_REQUIRED_TOOLS, tuple)
        assert config.CONFIRMATION_REQUIRED_TOOLS == (
            "send_email",
            "delete_calendar_event",
            "google_drive_delete_file",
            "delete_google_doc",
            "delete_email_label",
        )
        assert set(config.__all__) == {
            "APP_NAME",
            "CONFIRMATION_REQUIRED_TOOLS",
            "DEFAULT_MAX_RESULTS_LIMIT",
            "GOOGLE_MCP_DIR",
            "MODEL_NAME",
            "PACKAGE_DIR",
            "PROJECT_ROOT",
            "TOOL_HISTORY_LIMIT",
        }


class TestStateSchema:
    """Contract tests for my_agent.session.state_schema."""

    def test_build_default_state_has_all_23_keys_and_defaults(self) -> None:
        state = build_default_state()
        assert len(STATE_KEYS) == 23
        assert len(state) == 23
        assert tuple(state.keys()) == STATE_KEYS
        assert state == EXPECTED_STATE_DEFAULTS

    def test_default_state_is_json_serializable(self) -> None:
        state = build_default_state()
        serialized = json.dumps(state)
        round_tripped = json.loads(serialized)
        assert round_tripped == EXPECTED_STATE_DEFAULTS

    def test_build_default_state_deep_copy_isolation(self) -> None:
        state_a = build_default_state()
        state_b = build_default_state()

        state_a["app:blocked_email_domains"].append("evil.example")
        state_a["app:confirmation_required_tools"].append("extra_tool")
        state_a["guardrail:audit_log"].append({"event": "blocked"})
        state_a["audit:tool_history"].append({"tool": "list_emails"})

        assert state_b == EXPECTED_STATE_DEFAULTS
        assert build_default_state() == EXPECTED_STATE_DEFAULTS

    def test_build_default_state_applies_and_isolates_overrides(self) -> None:
        custom_domains = ["blocked.example"]
        overrides = {
            "user:display_name": "Alice",
            "app:blocked_email_domains": custom_domains,
            "app:max_results_limit": 25,
        }
        state = build_default_state(overrides=overrides)
        custom_domains.append("mutated-after-call.example")

        assert state["user:display_name"] == "Alice"
        assert state["app:blocked_email_domains"] == ["blocked.example"]
        assert state["app:max_results_limit"] == 25
        assert len(state) == 23

    def test_ensure_session_state_on_dict_preserves_falsy_values(self) -> None:
        existing: dict[str, Any] = {
            "user:display_name": "",
            "pending_confirmation": None,
            "guardrail:blocked_model_calls": 0,
            "app:blocked_email_domains": [],
            "custom_extra_key": "keep-me",
        }
        returned = ensure_session_state(existing)
        assert returned is existing
        assert existing["user:display_name"] == ""
        assert existing["pending_confirmation"] is None
        assert existing["guardrail:blocked_model_calls"] == 0
        assert existing["app:blocked_email_domains"] == []
        assert existing["custom_extra_key"] == "keep-me"
        for key, value in EXPECTED_STATE_DEFAULTS.items():
            assert key in existing
            if key not in {
                "user:display_name",
                "pending_confirmation",
                "guardrail:blocked_model_calls",
                "app:blocked_email_domains",
            }:
                assert existing[key] == value

    def test_ensure_session_state_on_adk_state_empty_and_isolated(self) -> None:
        adk_state_1 = State(value={}, delta={})
        adk_state_2 = State(value={}, delta={})

        returned = ensure_session_state(adk_state_1)
        ensure_session_state(adk_state_2)

        assert returned is adk_state_1
        assert adk_state_1.to_dict() == EXPECTED_STATE_DEFAULTS
        assert adk_state_1.has_delta() is True

        adk_state_1["guardrail:audit_log"].append({"reason": "injection"})
        assert adk_state_1.has_delta() is True
        assert adk_state_2["guardrail:audit_log"] == []
        assert build_default_state()["guardrail:audit_log"] == []

    def test_ensure_session_state_on_partial_adk_state_preserves_existing(self) -> None:
        raw_value: dict[str, Any] = {
            "pending_confirmation": None,
            "user:timezone": "America/New_York",
            "guardrail:blocked_model_calls": 0,
            "gmail_last_output": "",
            "app:blocked_email_domains": [],
        }
        preserved_keys = tuple(raw_value.keys())
        raw_delta: dict[str, Any] = {}
        adk_state = State(value=raw_value, delta=raw_delta)

        ensure_session_state(adk_state)

        assert adk_state["pending_confirmation"] is None
        assert adk_state["user:timezone"] == "America/New_York"
        assert adk_state["guardrail:blocked_model_calls"] == 0
        assert adk_state["gmail_last_output"] == ""
        assert adk_state["app:blocked_email_domains"] == []

        # Pre-existing keys must NOT have been overwritten into delta.
        for preserved_key in preserved_keys:
            assert preserved_key not in raw_delta

        # Missing keys were populated into both _value and _delta.
        assert len(raw_delta) == 23 - len(preserved_keys)
        assert adk_state.to_dict()["user:display_name"] == "User"

        # Mutating an initialized list triggers ADK nested-write delta tracking.
        adk_state["audit:tool_history"].append({"tool": "list_emails"})
        assert adk_state.has_delta() is True
        assert raw_delta["audit:tool_history"] == [{"tool": "list_emails"}]


class TestSessionManager:
    """Contract tests for my_agent.session.session_manager.SessionManager."""

    def test_init_defaults_and_validation(self) -> None:
        manager = SessionManager()
        assert manager.app_name == config.APP_NAME
        assert isinstance(manager.session_service, InMemorySessionService)

        custom_manager = SessionManager(app_name="  custom_app  ")
        assert custom_manager.app_name == "custom_app"

        with pytest.raises(ValueError):
            SessionManager(app_name="   ")

    @pytest.mark.asyncio
    async def test_create_session_initializes_all_defaults_and_overrides(self) -> None:
        service = InMemorySessionService()
        manager = SessionManager(session_service=service)

        session = await manager.create_session(
            user_id="user-1",
            session_id="  sess-1  ",
            state={"user:display_name": "Bob", "app:max_results_limit": 20},
        )

        assert session.id == "sess-1"
        assert session.app_name == config.APP_NAME
        assert session.user_id == "user-1"
        assert len(session.state) == 23
        assert session.state["user:display_name"] == "Bob"
        assert session.state["app:max_results_limit"] == 20
        assert session.state["user:timezone"] == "UTC"
        assert service.user_state[config.APP_NAME]["user-1"]["display_name"] == "Bob"
        assert service.app_state[config.APP_NAME]["max_results_limit"] == 20

    @pytest.mark.asyncio
    async def test_create_session_generates_id_and_rejects_duplicates(self) -> None:
        manager = SessionManager()
        session = await manager.create_session(user_id="user-1")
        assert session.id
        assert len(session.state) == 23

        with pytest.raises(AlreadyExistsError):
            await manager.create_session(user_id="user-1", session_id=session.id)

    @pytest.mark.asyncio
    async def test_create_session_preserves_existing_app_and_user_state(self) -> None:
        service = InMemorySessionService()
        manager = SessionManager(session_service=service)

        await manager.create_session(
            user_id="user-1",
            session_id="sess-1",
            state={
                "user:timezone": "America/Los_Angeles",
                "user:display_name": "Alice",
                "app:blocked_email_domains": ["spam.example"],
            },
        )

        # Creating a second session without explicit overrides must preserve
        # existing user:* and app:* values rather than resetting them to defaults.
        sess2 = await manager.create_session(user_id="user-1", session_id="sess-2")
        assert sess2.state["user:timezone"] == "America/Los_Angeles"
        assert sess2.state["user:display_name"] == "Alice"
        assert sess2.state["app:blocked_email_domains"] == ["spam.example"]
        assert len(sess2.state) == 23

        # Explicit overrides on a subsequent session still take precedence.
        sess3 = await manager.create_session(
            user_id="user-1",
            session_id="sess-3",
            state={"user:timezone": "Europe/London"},
        )
        assert sess3.state["user:timezone"] == "Europe/London"
        assert sess3.state["user:display_name"] == "Alice"
        assert sess3.state["app:blocked_email_domains"] == ["spam.example"]

    @pytest.mark.asyncio
    async def test_get_or_create_session_idempotency_and_external_session_fill(self) -> None:
        service = InMemorySessionService()
        manager = SessionManager(session_service=service)

        created = await manager.get_or_create_session(
            user_id="user-1",
            session_id="sess-1",
            state={"user:display_name": "Clara"},
        )
        assert created.id == "sess-1"
        assert created.state["user:display_name"] == "Clara"

        # Mutate stored session state directly to verify retrieval returns existing session.
        service.sessions[config.APP_NAME]["user-1"]["sess-1"].state["gmail_last_output"] = (
            "Inbox checked"
        )
        fetched = await manager.get_or_create_session(
            user_id="user-1",
            session_id="  sess-1  ",
            state={"user:display_name": "ShouldNotOverwrite"},
        )
        assert fetched.id == "sess-1"
        assert fetched.state["gmail_last_output"] == "Inbox checked"
        assert fetched.state["user:display_name"] == "Clara"

        # External session created without defaults gets all 21 keys ensured on read.
        await service.create_session(
            app_name=config.APP_NAME,
            user_id="user-2",
            session_id="ext-1",
            state={"user:timezone": "Asia/Tokyo"},
        )
        ext_session = await manager.get_session(user_id="user-2", session_id="ext-1")
        assert ext_session is not None
        assert ext_session.state["user:timezone"] == "Asia/Tokyo"
        assert len(ext_session.state) == 23

    @pytest.mark.asyncio
    async def test_get_session_missing_and_validation_errors(self) -> None:
        manager = SessionManager()
        assert await manager.get_session(user_id="user-1", session_id="missing") is None
        assert await manager.get_session(user_id="user-1", session_id="   ") is None

        with pytest.raises(ValueError):
            await manager.create_session(user_id="   ")
        with pytest.raises(ValueError):
            await manager.create_session(user_id="user-1", session_id="   ")
        with pytest.raises(ValueError):
            await manager.get_session(user_id="", session_id="s1")
        with pytest.raises(ValueError):
            await manager.get_or_create_session(user_id="", session_id="s1")
        with pytest.raises(ValueError):
            await manager.get_or_create_session(user_id="user-1", session_id="   ")

    @pytest.mark.asyncio
    async def test_get_or_create_session_handles_concurrent_already_exists_race(self) -> None:
        class RacingSessionService(InMemorySessionService):
            def __init__(self) -> None:
                super().__init__()
                self.raced = False

            async def create_session(
                self,
                *,
                app_name: str,
                user_id: str,
                state: dict[str, Any] | None = None,
                session_id: str | None = None,
            ):
                if not self.raced and session_id is not None:
                    self.raced = True
                    await super().create_session(
                        app_name=app_name,
                        user_id=user_id,
                        state={"user:display_name": "Winner"},
                        session_id=session_id,
                    )
                    raise AlreadyExistsError(f"Session with id {session_id} already exists.")
                return await super().create_session(
                    app_name=app_name,
                    user_id=user_id,
                    state=state,
                    session_id=session_id,
                )

        service = RacingSessionService()
        manager = SessionManager(session_service=service)

        session = await manager.get_or_create_session(
            user_id="user-1",
            session_id="race-1",
        )
        assert service.raced is True
        assert session.id == "race-1"
        assert session.state["user:display_name"] == "Winner"
        assert len(session.state) == 23

    @pytest.mark.asyncio
    async def test_sessions_have_isolated_mutable_containers(self) -> None:
        manager = SessionManager()
        s1 = await manager.create_session(user_id="user-1", session_id="s1")
        s2 = await manager.create_session(user_id="user-1", session_id="s2")

        s1.state["guardrail:audit_log"].append({"msg": "only in s1"})
        assert s2.state["guardrail:audit_log"] == []
