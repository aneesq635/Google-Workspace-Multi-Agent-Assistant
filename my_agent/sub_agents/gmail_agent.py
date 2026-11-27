"""Gmail specialist sub-agent (11 MCP tools)."""

from __future__ import annotations

from google.adk.agents import LlmAgent
from google.adk.agents.readonly_context import ReadonlyContext

from my_agent.callbacks import (
    after_tool_state_updater,
    before_model_guardrail,
    before_tool_guardrail,
)
from my_agent.config import MODEL_NAME
from my_agent.sub_agents.mcp_factory import GMAIL_MODULE, build_mcp_toolset

GMAIL_AGENT_NAME = "gmail_agent"


def _instruction(context: ReadonlyContext) -> str:
    state = context.state
    signature = state.get("user:email_signature") or ""
    last_email = state.get("memory:last_email")
    return f"""You are the Gmail specialist of a Google Workspace assistant.

Scope: ONLY Gmail - sending emails, drafting, reading, searching, and managing labels.
Tools available: send_email, create_draft_email, read_email, search_emails,
read_latest_emails, modify_email_labels, list_email_labels, create_email_label,
update_email_label, delete_email_label, get_or_create_email_label.

Rules:
- Use your tools to complete the request; never invent email content, IDs or results.
- For send_email and delete_email_label, state exactly what will happen and wait for the
  user's explicit confirmation. If a tool returns status "confirmation_required", ask the user
  to confirm using the summary provided, and do not retry until they approve.
- If the user asks for Calendar, Drive or Docs work, or for anything outside Google Workspace,
  transfer back to root_agent so it can route or explain what is unsupported.
- Reply concisely and report tool errors honestly.

User preferences:
- Email signature to append when composing: {signature or "(none)"}
- Most recently handled email (shared memory): {last_email or "(none)"}
"""


def build_gmail_agent() -> LlmAgent:
    return LlmAgent(
        name=GMAIL_AGENT_NAME,
        model=MODEL_NAME,
        description=(
            "Handles all Gmail tasks: send, draft, read, search emails and manage labels."
        ),
        instruction=_instruction,
        tools=[build_mcp_toolset(GMAIL_MODULE)],
        output_key="gmail_last_output",
        disallow_transfer_to_peers=True,
        before_model_callback=[before_model_guardrail],
        before_tool_callback=[before_tool_guardrail],
        after_tool_callback=[after_tool_state_updater],
    )


gmail_agent = build_gmail_agent()

__all__ = ["GMAIL_AGENT_NAME", "build_gmail_agent", "gmail_agent"]
