"""Central configuration constants for the Google Workspace assistant."""

from pathlib import Path

PACKAGE_DIR: Path = Path(__file__).resolve().parent
PROJECT_ROOT: Path = PACKAGE_DIR.parent
GOOGLE_MCP_DIR: Path = PROJECT_ROOT / "google_mcp"

MODEL_NAME: str = "gemini-3.5-flash"
APP_NAME: str = "google_workspace_assistant"

DEFAULT_MAX_RESULTS_LIMIT: int = 50
TOOL_HISTORY_LIMIT: int = 50

CONFIRMATION_REQUIRED_TOOLS: tuple[str, ...] = (
    "send_email",
    "delete_calendar_event",
    "google_drive_delete_file",
    "delete_google_doc",
    "delete_email_label",
)

__all__ = [
    "APP_NAME",
    "CONFIRMATION_REQUIRED_TOOLS",
    "DEFAULT_MAX_RESULTS_LIMIT",
    "GOOGLE_MCP_DIR",
    "MODEL_NAME",
    "PACKAGE_DIR",
    "PROJECT_ROOT",
    "TOOL_HISTORY_LIMIT",
]
