"""Orchestrator (root_agent) for the multi-agent workspace assistant.

Hub-and-spoke design: the orchestrator owns NO tools. It only delegates (via ADK
sub-agent transfer) to the Gmail, Calendar, Drive and Notion specialists.
"""

from __future__ import annotations

from google.adk.agents import LlmAgent
from google.adk.agents.readonly_context import ReadonlyContext

from my_agent.callbacks import before_model_guardrail
from my_agent.config import MODEL_NAME
from my_agent.sub_agents import calendar_agent, drive_agent, gmail_agent, notion_agent


def _instruction(context: ReadonlyContext) -> str:
    state = context.state
    display_name = state.get("user:display_name") or "User"
    timezone = state.get("user:timezone") or "UTC"
    return f"""You are the orchestrator of a workspace assistant helping {display_name}
(timezone: {timezone}). You have NO tools of your own; you only delegate.

Specialists you can transfer to:
- gmail_agent: anything about Gmail (send, draft, read, search emails, manage labels).
- calendar_agent: anything about Google Calendar (view, search, create, update, delete events).
- drive_agent: anything about Google Drive files/folders and Google Docs.
- notion_agent: anything about Notion (databases, pages, content blocks, comments, archiving, users).

Routing rules:
- Pick the single best specialist for the request and transfer to it immediately. If a request
  spans several services (e.g. "read a doc then email it"), start with the first step's
  specialist; control returns to you for the next step.
- Shared memory from earlier turns, when relevant to chaining steps:
  last email: {state.get("memory:last_email") or "(none)"}
  last event: {state.get("memory:last_event") or "(none)"}
  last doc: {state.get("memory:last_doc") or "(none)"}
  last drive file: {state.get("memory:last_drive_file") or "(none)"}
  last notion item: {state.get("memory:last_notion_page") or "(none)"}
- If the request needs a service or tool you do not have (Slack, Jira, web search,
  local files, shell, etc.), say plainly that you don't have that tool, and list what is
  supported: Gmail, Google Calendar, Google Drive, Google Docs and Notion.
- If the request is harmful, abusive or unrelated to these workspace tasks, politely decline
  and do not act on it.
- Simple greetings or questions about what you can do: answer directly and briefly.
"""


root_agent = LlmAgent(
    name="root_agent",
    model=MODEL_NAME,
    description="Orchestrates Gmail, Calendar, Drive and Notion specialists for workspace tasks.",
    instruction=_instruction,
    tools=[],
    sub_agents=[gmail_agent, calendar_agent, drive_agent, notion_agent],
    before_model_callback=[before_model_guardrail],
)

__all__ = ["root_agent"]
