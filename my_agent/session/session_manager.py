"""Session management wrapper over Google ADK session services."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from google.adk.errors.already_exists_error import AlreadyExistsError
from google.adk.sessions import BaseSessionService, InMemorySessionService, Session
from google.adk.sessions.base_session_service import GetSessionConfig
from google.adk.sessions.state import State

from my_agent.config import APP_NAME
from my_agent.session.state_schema import build_default_state, ensure_session_state


def _validate_non_empty(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")
    return value.strip()


class SessionManager:
    """Manages ADK sessions with default schema initialization and state preservation."""

    def __init__(
        self,
        session_service: BaseSessionService | None = None,
        app_name: str = APP_NAME,
    ) -> None:
        self.app_name: str = _validate_non_empty(app_name, "app_name")
        self.session_service: BaseSessionService = (
            session_service if session_service is not None else InMemorySessionService()
        )

    async def create_session(
        self,
        user_id: str,
        session_id: str | None = None,
        state: Mapping[str, Any] | None = None,
    ) -> Session:
        """Create a new ADK session populated with default state and optional overrides."""
        normalized_user_id = _validate_non_empty(user_id, "user_id")
        normalized_session_id = (
            _validate_non_empty(session_id, "session_id")
            if session_id is not None
            else None
        )

        initial_state = build_default_state(state)
        explicit_keys = set(state.keys()) if state is not None else set()

        try:
            existing_user_state = await self.session_service.get_user_state(
                app_name=self.app_name,
                user_id=normalized_user_id,
            )
        except NotImplementedError:
            existing_user_state = {}

        raw_app_states = getattr(self.session_service, "app_state", None)
        if isinstance(raw_app_states, Mapping):
            existing_app_state = raw_app_states.get(self.app_name, {})
        else:
            existing_app_state = {}

        for key in existing_user_state:
            prefixed_key = f"{State.USER_PREFIX}{key}"
            if prefixed_key not in explicit_keys:
                initial_state.pop(prefixed_key, None)

        if isinstance(existing_app_state, Mapping):
            for key in existing_app_state:
                prefixed_key = f"{State.APP_PREFIX}{key}"
                if prefixed_key not in explicit_keys:
                    initial_state.pop(prefixed_key, None)

        session = await self.session_service.create_session(
            app_name=self.app_name,
            user_id=normalized_user_id,
            state=initial_state,
            session_id=normalized_session_id,
        )
        ensure_session_state(session.state)
        return session

    async def get_session(
        self,
        user_id: str,
        session_id: str,
        config: GetSessionConfig | None = None,
    ) -> Session | None:
        """Fetch an existing session and ensure schema defaults on its state, or return None."""
        normalized_user_id = _validate_non_empty(user_id, "user_id")
        if not isinstance(session_id, str) or not session_id.strip():
            return None

        session = await self.session_service.get_session(
            app_name=self.app_name,
            user_id=normalized_user_id,
            session_id=session_id.strip(),
            config=config,
        )
        if session is not None:
            ensure_session_state(session.state)
        return session

    async def get_or_create_session(
        self,
        user_id: str,
        session_id: str,
        state: Mapping[str, Any] | None = None,
    ) -> Session:
        """Return an existing session or create one with full default state."""
        normalized_user_id = _validate_non_empty(user_id, "user_id")
        normalized_session_id = _validate_non_empty(session_id, "session_id")

        existing = await self.session_service.get_session(
            app_name=self.app_name,
            user_id=normalized_user_id,
            session_id=normalized_session_id,
        )
        if existing is not None:
            ensure_session_state(existing.state)
            return existing

        try:
            return await self.create_session(
                user_id=normalized_user_id,
                session_id=normalized_session_id,
                state=state,
            )
        except AlreadyExistsError:
            existing = await self.session_service.get_session(
                app_name=self.app_name,
                user_id=normalized_user_id,
                session_id=normalized_session_id,
            )
            if existing is not None:
                ensure_session_state(existing.state)
                return existing
            raise


__all__ = ["SessionManager"]
