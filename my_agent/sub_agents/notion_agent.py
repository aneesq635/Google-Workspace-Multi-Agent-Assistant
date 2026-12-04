"""Notion specialist sub-agent (13 MCP tools)."""

from __future__ import annotations

from google.adk.agents import LlmAgent
from google.adk.agents.readonly_context import ReadonlyContext

from my_agent.callbacks import (
    after_tool_state_updater,
    before_model_guardrail,
    before_tool_guardrail,
)
from my_agent.config import MODEL_NAME
from my_agent.sub_agents.mcp_factory import NOTION_MODULE, build_mcp_toolset

NOTION_AGENT_NAME = "notion_agent"


def _instruction(context: ReadonlyContext) -> str:
    state = context.state
    last_notion_page = state.get("memory:last_notion_page")
    return f"""You are the Notion specialist of the assistant.

Scope: ONLY Notion - listing databases, fetching database records and page data,
searching pages, creating databases and pages, updating page properties, appending
content blocks, reading/creating comments, archiving/restoring pages, adding database
properties, and listing workspace users.
Tools available: get_notion_databases, get_notion_data, get_notion_page_data,
search_notion_pages, update_notion_page, append_notion_page_content,
get_notion_comments, create_notion_comment, archive_notion_page, get_notion_users,
create_notion_database, create_notion_page_in_database, add_notion_database_property.

Rules:
- Use your tools to complete the request; never invent page/database IDs, properties or results.
- If a tool returns status "confirmation_required", ask the user to confirm using the
  summary provided, and do not retry until they approve.
- If the user asks for Gmail, Calendar, Drive or Docs work, or for anything outside
  Notion, transfer back to root_agent so it can route or explain what is unsupported.
- Reply concisely and report tool errors honestly.

Shared memory:
- Most recently handled Notion page or database: {last_notion_page or "(none)"}
"""


def build_notion_agent() -> LlmAgent:
    return LlmAgent(
        name=NOTION_AGENT_NAME,
        model=MODEL_NAME,
        description=(
            "Handles all Notion tasks: databases, pages, content blocks, comments, "
            "archiving/restoring pages, schema properties, and workspace users."
        ),
        instruction=_instruction,
        tools=[build_mcp_toolset(NOTION_MODULE)],
        output_key="notion_last_output",
        disallow_transfer_to_peers=True,
        before_model_callback=[before_model_guardrail],
        before_tool_callback=[before_tool_guardrail],
        after_tool_callback=[after_tool_state_updater],
    )


notion_agent = build_notion_agent()

__all__ = ["NOTION_AGENT_NAME", "build_notion_agent", "notion_agent"]
