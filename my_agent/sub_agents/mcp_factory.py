"""Factory for building McpToolset connections to the google_mcp stdio servers."""

from __future__ import annotations

import sys

from google.adk.tools.mcp_tool import McpToolset
from google.adk.tools.mcp_tool.mcp_session_manager import StdioConnectionParams
from mcp import StdioServerParameters

from my_agent.config import GOOGLE_MCP_DIR

GMAIL_MODULE = "connectors.gmail_server"
CALENDAR_MODULE = "connectors.calendar_server"
DRIVE_MODULE = "connectors.drive_server"
NOTION_MODULE = "connectors.notion_server"

MCP_TIMEOUT_SECONDS: float = 60.0


def build_mcp_toolset(module: str, tool_filter: list[str] | None = None) -> McpToolset:
    """Create a McpToolset that launches ``python -m <module>`` inside google_mcp/.

    Constructing the toolset does not start the subprocess; ADK connects lazily the
    first time the agent asks for its tools.
    """
    return McpToolset(
        connection_params=StdioConnectionParams(
            server_params=StdioServerParameters(
                command=sys.executable,
                args=["-m", module],
                cwd=str(GOOGLE_MCP_DIR),
            ),
            timeout=MCP_TIMEOUT_SECONDS,
        ),
        tool_filter=tool_filter,
    )


__all__ = [
    "CALENDAR_MODULE",
    "DRIVE_MODULE",
    "GMAIL_MODULE",
    "NOTION_MODULE",
    "build_mcp_toolset",
]
