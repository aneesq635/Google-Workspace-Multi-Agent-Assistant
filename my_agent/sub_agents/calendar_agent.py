"""Google Calendar specialist sub-agent (7 MCP tools)."""

from __future__ import annotations

from google.adk.agents import LlmAgent
from google.adk.agents.readonly_context import ReadonlyContext

from my_agent.callbacks import (
    after_tool_state_updater,
    before_model_guardrail,
    before_tool_guardrail,
)
from my_agent.config import MODEL_NAME
from my_agent.sub_agents.mcp_factory import CALENDAR_MODULE, build_mcp_toolset

CALENDAR_AGENT_NAME = "calendar_agent"


def _instruction(context: ReadonlyContext) -> str:
    state = context.state
    timezone = state.get("user:timezone") or "UTC"
    default_calendar = state.get("user:default_calendar") or "primary"
    last_event = state.get("memory:last_event")
    return f"""You are the Google Calendar specialist of a Google Workspace assistant.

Scope: ONLY Google Calendar - listing calendars, viewing, searching, creating, updating and
deleting events.
Tools available: get_calendar_list, list_calendar_events, create_calendar_event,
update_calendar_event, get_calendar_event, delete_calendar_event, search_calendar_events.

Rules:
- Use your tools to complete the request; never invent events, IDs or times.
- Interpret relative dates (today, tomorrow, next Monday) in the user's timezone and pass
  RFC3339 timestamps to tools.
- For delete_calendar_event, state exactly which event will be deleted and wait for the user's
  explicit confirmation. If a tool returns status "confirmation_required", ask the user to
  confirm using the summary provided, and do not retry until they approve.
- If the user asks for Gmail, Drive, Docs or Notion work, or for anything outside Calendar,
  transfer back to root_agent so it can route or explain what is unsupported.
- Reply concisely and report tool errors honestly.

User preferences:
- Timezone: {timezone}
- Default calendar: {default_calendar}
- Most recently handled event (shared memory): {last_event or "(none)"}
"""


def build_calendar_agent() -> LlmAgent:
    return LlmAgent(
        name=CALENDAR_AGENT_NAME,
        model=MODEL_NAME,
        description=(
            "Handles all Google Calendar tasks: list, search, create, update and delete events."
        ),
        instruction=_instruction,
        tools=[build_mcp_toolset(CALENDAR_MODULE)],
        output_key="calendar_last_output",
        disallow_transfer_to_peers=True,
        before_model_callback=[before_model_guardrail],
        before_tool_callback=[before_tool_guardrail],
        after_tool_callback=[after_tool_state_updater],
    )


calendar_agent = build_calendar_agent()

__all__ = ["CALENDAR_AGENT_NAME", "build_calendar_agent", "calendar_agent"]
