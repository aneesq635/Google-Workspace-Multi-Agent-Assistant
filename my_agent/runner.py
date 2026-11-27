"""Custom Python runner for the Google Workspace assistant (InMemorySessionService).

Interactive CLI:   python -m my_agent.runner
Programmatic use:
    runner = WorkspaceAssistantRunner()
    reply = await runner.ask("What's on my calendar tomorrow?")
    await runner.close()
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncIterator, Mapping
from typing import Any

from dotenv import load_dotenv
from google.adk.agents import BaseAgent
from google.adk.events import Event
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from my_agent.config import APP_NAME, PACKAGE_DIR
from my_agent.session import SessionManager

load_dotenv(PACKAGE_DIR / ".env")

DEFAULT_USER_ID = "default_user"


class WorkspaceAssistantRunner:
    """Wraps ADK Runner + SessionManager with full default shared session state."""

    def __init__(
        self,
        agent: BaseAgent | None = None,
        user_id: str = DEFAULT_USER_ID,
        session_id: str | None = None,
        initial_state: Mapping[str, Any] | None = None,
        app_name: str = APP_NAME,
    ) -> None:
        if agent is None:
            from my_agent.agent import root_agent

            agent = root_agent
        self.agent = agent
        self.user_id = user_id
        self.session_id = session_id or uuid.uuid4().hex
        self._initial_state = initial_state
        self.session_service = InMemorySessionService()
        self.session_manager = SessionManager(self.session_service, app_name=app_name)
        self.runner = Runner(
            app_name=app_name,
            agent=self.agent,
            session_service=self.session_service,
        )
        self._session_ready = False

    async def _ensure_session(self) -> None:
        if not self._session_ready:
            await self.session_manager.get_or_create_session(
                user_id=self.user_id,
                session_id=self.session_id,
                state=self._initial_state,
            )
            self._session_ready = True

    async def stream(self, message: str) -> AsyncIterator[Event]:
        """Yield ADK events for one user message."""
        await self._ensure_session()
        content = types.Content(role="user", parts=[types.Part(text=message)])
        async for event in self.runner.run_async(
            user_id=self.user_id,
            session_id=self.session_id,
            new_message=content,
        ):
            yield event

    async def ask(self, message: str) -> str:
        """Send a message and return the final text response."""
        final_text = ""
        async for event in self.stream(message):
            if event.is_final_response() and event.content and event.content.parts:
                text = "".join(p.text for p in event.content.parts if p.text)
                if text:
                    final_text = text
        return final_text

    async def get_state(self) -> dict[str, Any]:
        """Return a snapshot of the current session state."""
        await self._ensure_session()
        session = await self.session_manager.get_session(self.user_id, self.session_id)
        return dict(session.state) if session is not None else {}

    async def close(self) -> None:
        """Shut down the runner and the MCP stdio subprocesses."""
        await self.runner.close()


async def _interactive() -> None:
    runner = WorkspaceAssistantRunner()
    print("Google Workspace Assistant (type 'exit' or 'quit' to leave, '/state' to dump state)")
    try:
        while True:
            try:
                user_input = await asyncio.to_thread(input, "\nYou: ")
            except (EOFError, KeyboardInterrupt):
                break
            user_input = user_input.strip()
            if not user_input:
                continue
            if user_input.lower() in {"exit", "quit"}:
                break
            if user_input == "/state":
                for key, value in (await runner.get_state()).items():
                    print(f"  {key}: {value}")
                continue
            async for event in runner.stream(user_input):
                if event.is_final_response() and event.content and event.content.parts:
                    text = "".join(p.text for p in event.content.parts if p.text)
                    if text:
                        print(f"\n[{event.author}] {text}")
    finally:
        await runner.close()


def main() -> None:
    asyncio.run(_interactive())


if __name__ == "__main__":
    main()

__all__ = ["DEFAULT_USER_ID", "WorkspaceAssistantRunner", "main"]
