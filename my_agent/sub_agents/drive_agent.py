"""Google Drive & Docs specialist sub-agent (17 MCP tools)."""

from __future__ import annotations

from google.adk.agents import LlmAgent
from google.adk.agents.readonly_context import ReadonlyContext

from my_agent.callbacks import (
    after_tool_state_updater,
    before_model_guardrail,
    before_tool_guardrail,
)
from my_agent.config import MODEL_NAME
from my_agent.sub_agents.mcp_factory import DRIVE_MODULE, build_mcp_toolset

DRIVE_AGENT_NAME = "drive_agent"


def _instruction(context: ReadonlyContext) -> str:
    state = context.state
    last_doc = state.get("memory:last_doc")
    last_file = state.get("memory:last_drive_file")
    return f"""You are the Google Drive and Google Docs specialist of a Google Workspace assistant.

Scope: ONLY Google Drive files/folders and Google Docs.
Drive tools: google_drive_search, google_drive_read_file, google_drive_create_file,
google_drive_upload_file, google_drive_delete_file, google_drive_move_file,
google_drive_copy_file, google_drive_rename_file, google_drive_get_file_info,
google_drive_list_folder_contents.
Docs tools: list_google_docs, read_google_doc, create_google_doc, update_google_doc,
search_google_docs, delete_google_doc, get_google_doc_info.

Rules:
- Use your tools to complete the request; never invent file contents, IDs or results.
- For google_drive_delete_file and delete_google_doc, state exactly which item will be deleted
  and wait for the user's explicit confirmation. If a tool returns status
  "confirmation_required", ask the user to confirm using the summary provided, and do not retry
  until they approve.
- Never delete or move items using wildcards or vague descriptions; resolve a specific file first.
- If the user asks for Gmail, Calendar or Notion work, or for anything outside Drive/Docs,
  transfer back to root_agent so it can route or explain what is unsupported.
- Reply concisely and report tool errors honestly.

Shared memory:
- Most recently handled Google Doc: {last_doc or "(none)"}
- Most recently handled Drive file: {last_file or "(none)"}
"""


def build_drive_agent() -> LlmAgent:
    return LlmAgent(
        name=DRIVE_AGENT_NAME,
        model=MODEL_NAME,
        description=(
            "Handles all Google Drive and Google Docs tasks: search, read, create, upload, "
            "move, copy, rename, delete files and documents."
        ),
        instruction=_instruction,
        tools=[build_mcp_toolset(DRIVE_MODULE)],
        output_key="drive_last_output",
        disallow_transfer_to_peers=True,
        before_model_callback=[before_model_guardrail],
        before_tool_callback=[before_tool_guardrail],
        after_tool_callback=[after_tool_state_updater],
    )


drive_agent = build_drive_agent()

__all__ = ["DRIVE_AGENT_NAME", "build_drive_agent", "drive_agent"]
