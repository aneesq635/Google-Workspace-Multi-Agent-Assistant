"""Shared ADK 2.15.1 E2E test harness and fixtures for my_agent.tests.e2e.

Design constraints:
- Lazy-import all ``my_agent.*`` modules and ``google.adk.tools.mcp_tool`` inside
  fixtures/helpers so ``pytest --collect-only`` works cleanly before M3 lands
  and across environments with ``mcp<1.24``.
- Deterministic Tiers 1-4 tests run real ADK 2.15.1 ``Runner``,
  ``InMemorySessionService``, cloned ``root_agent``/``sub_agents``, and real
  guardrail/state callbacks via ``FakeLlm(BaseLlm)`` and
  ``FakeMcpToolset(BaseToolset)`` with ZERO live Google API mutations.
- Live ``@pytest.mark.live_mcp`` and ``@pytest.mark.live_gemini`` tests are
  protected by ``guard_live_mcp_mutations`` allowing only the 16 strictly
  read-only MCP tools.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any, AsyncGenerator, Callable, Iterable
import uuid

import pytest
from pydantic import Field

from google.adk.models.base_llm import BaseLlm, LlmCapabilities
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.base_toolset import BaseToolset
from google.genai import types


PACKAGE_E2E_DIR = Path(__file__).resolve().parent
MY_AGENT_DIR = PACKAGE_E2E_DIR.parent.parent
PROJECT_ROOT = MY_AGENT_DIR.parent
DOTENV_PATH = MY_AGENT_DIR / ".env"

# 16 strictly read-only MCP tools (get_or_create_email_label is intentionally excluded
# because it creates a Gmail label when absent).
READ_ONLY_MCP_TOOLS: frozenset[str] = frozenset(
    {
        # Gmail (4)
        "read_email",
        "search_emails",
        "list_email_labels",
        "read_latest_emails",
        # Calendar (4)
        "get_calendar_list",
        "list_calendar_events",
        "get_calendar_event",
        "search_calendar_events",
        # Drive & Docs (8)
        "list_google_docs",
        "read_google_doc",
        "search_google_docs",
        "get_google_doc_info",
        "google_drive_search",
        "google_drive_read_file",
        "google_drive_get_file_info",
        "google_drive_list_folder_contents",
    }
)


def _has_google_api_key() -> bool:
    """Detect GOOGLE_API_KEY from environment or my_agent/.env without exposing its value."""
    if os.environ.get("GOOGLE_API_KEY", "").strip():
        return True
    if DOTENV_PATH.exists():
        for raw_line in DOTENV_PATH.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            if key.strip() == "GOOGLE_API_KEY" and val.strip().strip("\"'"):
                return True
    return False


def _can_import_mcp_toolset() -> bool:
    """Return True if google.adk.tools.mcp_tool.McpToolset can be imported."""
    try:
        from google.adk.tools.mcp_tool import McpToolset  # noqa: F401
        return True
    except Exception:
        return False


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-live-llm",
        action="store_true",
        default=False,
        help="Force execution of @pytest.mark.live_gemini tests.",
    )
    parser.addoption(
        "--run-live-mcp",
        action="store_true",
        default=False,
        help="Force execution of @pytest.mark.live_mcp tests.",
    )


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "live_mcp: tests that spawn real google_mcp stdio servers for read-only discovery.",
    )
    config.addinivalue_line(
        "markers",
        "live_gemini: tests that call live Gemini API / ADK Web in read-only mode.",
    )
    config.addinivalue_line(
        "markers",
        "live_llm: alias marker for live LLM smoke checks.",
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    skip_mcp_env = os.environ.get("SKIP_LIVE_MCP") == "1"
    skip_gemini_env = os.environ.get("SKIP_LIVE_GEMINI") == "1"
    mcp_available = _can_import_mcp_toolset()
    force_live_llm = (
        bool(config.getoption("--run-live-llm"))
        or os.environ.get("RUN_LIVE_LLM_TESTS") == "1"
    )
    has_api_key = _has_google_api_key()

    for item in items:
        if item.get_closest_marker("live_mcp") is not None:
            if skip_mcp_env:
                item.add_marker(pytest.mark.skip(reason="SKIP_LIVE_MCP=1 is set"))
            elif not mcp_available:
                item.add_marker(
                    pytest.mark.skip(
                        reason="McpToolset unavailable (requires mcp>=1.24 in venv)"
                    )
                )
        if (
            item.get_closest_marker("live_gemini") is not None
            or item.get_closest_marker("live_llm") is not None
        ):
            if skip_gemini_env:
                item.add_marker(pytest.mark.skip(reason="SKIP_LIVE_GEMINI=1 is set"))
            elif not mcp_available:
                item.add_marker(
                    pytest.mark.skip(
                        reason="McpToolset unavailable (requires mcp>=1.24 in venv)"
                    )
                )
            elif not (has_api_key or force_live_llm):
                item.add_marker(
                    pytest.mark.skip(
                        reason="GOOGLE_API_KEY not found and --run-live-llm not specified"
                    )
                )


@pytest.fixture(autouse=True)
def guard_live_mcp_mutations(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch):
    """Prevent any mutating MCP tool execution during live_mcp / live_gemini runs."""
    is_live = any(
        request.node.get_closest_marker(m) is not None
        for m in ("live_mcp", "live_gemini", "live_llm")
    )
    if not is_live:
        return

    try:
        from google.adk.tools.mcp_tool.mcp_tool import McpTool
    except Exception as exc:
        pytest.fail(
            f"Cannot activate guard_live_mcp_mutations for live test: "
            f"failed to import McpTool ({exc!r})"
        )

    original_run_async = McpTool.run_async

    async def _guarded_run_async(self: Any, *, args: dict[str, Any], tool_context: Any) -> Any:
        if self.name not in READ_ONLY_MCP_TOOLS:
            raise AssertionError(
                f"Refusing mutating live MCP tool call: {self.name} (args={args!r})"
            )
        return await original_run_async(self, args=args, tool_context=tool_context)

    monkeypatch.setattr(McpTool, "run_async", _guarded_run_async)


# ---------------------------------------------------------------------------
# Complete 35-tool MCP specifications matching google_mcp/connectors/*.py
# ---------------------------------------------------------------------------

TOOL_SPECS: dict[str, dict[str, dict[str, Any]]] = {
    "gmail": {
        "send_email": {
            "description": "Send an email via Gmail.",
            "properties": {
                "to": {"type": "string"},
                "subject": {"type": "string"},
                "body": {"type": "string"},
                "cc": {"type": "string"},
                "bcc": {"type": "string"},
                "html_body": {"type": "string"},
            },
            "required": ["to", "subject", "body"],
        },
        "create_draft_email": {
            "description": "Create a Gmail draft.",
            "properties": {
                "to": {"type": "string"},
                "subject": {"type": "string"},
                "body": {"type": "string"},
                "cc": {"type": "string"},
                "bcc": {"type": "string"},
                "html_body": {"type": "string"},
            },
            "required": ["to", "subject", "body"],
        },
        "read_email": {
            "description": "Read an email by query or ID.",
            "properties": {
                "query": {"type": "string"},
                "search_type": {"type": "string"},
                "max_results": {"type": "integer"},
            },
            "required": ["query"],
        },
        "search_emails": {
            "description": "Search Gmail messages.",
            "properties": {
                "query": {"type": "string"},
                "max_results": {"type": "integer"},
            },
            "required": ["query"],
        },
        "modify_email_labels": {
            "description": "Add or remove labels on an email.",
            "properties": {
                "email_query": {"type": "string"},
                "add_label_names": {"type": "array", "items": {"type": "string"}},
                "remove_label_names": {"type": "array", "items": {"type": "string"}},
                "search_type": {"type": "string"},
            },
            "required": ["email_query"],
        },
        "list_email_labels": {
            "description": "List Gmail labels.",
            "properties": {},
            "required": [],
        },
        "create_email_label": {
            "description": "Create a Gmail label.",
            "properties": {
                "name": {"type": "string"},
                "message_list_visibility": {"type": "string"},
                "label_list_visibility": {"type": "string"},
            },
            "required": ["name"],
        },
        "update_email_label": {
            "description": "Update an existing Gmail label.",
            "properties": {
                "label_name": {"type": "string"},
                "new_name": {"type": "string"},
                "message_list_visibility": {"type": "string"},
                "label_list_visibility": {"type": "string"},
            },
            "required": ["label_name"],
        },
        "delete_email_label": {
            "description": "Delete a Gmail label.",
            "properties": {"label_id": {"type": "string"}},
            "required": ["label_id"],
        },
        "read_latest_emails": {
            "description": "Read latest Gmail messages.",
            "properties": {
                "limit": {"type": "integer"},
                "include_read": {"type": "boolean"},
                "include_body": {"type": "boolean"},
                "label_filter": {"type": "string"},
            },
            "required": [],
        },
        "get_or_create_email_label": {
            "description": "Get or create a Gmail label by name.",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        },
    },
    "calendar": {
        "get_calendar_list": {
            "description": "List accessible calendars.",
            "properties": {},
            "required": [],
        },
        "list_calendar_events": {
            "description": "List events from a calendar.",
            "properties": {
                "calendar_name_or_id": {"type": "string"},
                "time_min": {"type": "string"},
                "time_max": {"type": "string"},
                "max_results": {"type": "integer"},
                "single_events": {"type": "boolean"},
                "order_by": {"type": "string"},
            },
            "required": [],
        },
        "create_calendar_event": {
            "description": "Create a calendar event.",
            "properties": {
                "summary": {"type": "string"},
                "start_time": {"type": "string"},
                "end_time": {"type": "string"},
                "calendar_name_or_id": {"type": "string"},
                "description": {"type": "string"},
                "location": {"type": "string"},
                "attendees": {"type": "array", "items": {"type": "string"}},
                "timezone": {"type": "string"},
                "all_day": {"type": "boolean"},
                "recurrence": {"type": "array", "items": {"type": "string"}},
                "reminders": {"type": "object"},
            },
            "required": ["summary", "start_time", "end_time"],
        },
        "update_calendar_event": {
            "description": "Update an existing calendar event.",
            "properties": {
                "event_name_or_id": {"type": "string"},
                "calendar_name_or_id": {"type": "string"},
                "summary": {"type": "string"},
                "description": {"type": "string"},
                "start_time": {"type": "string"},
                "end_time": {"type": "string"},
                "location": {"type": "string"},
                "attendees": {"type": "array", "items": {"type": "string"}},
                "timezone": {"type": "string"},
                "status": {"type": "string"},
            },
            "required": ["event_name_or_id"],
        },
        "get_calendar_event": {
            "description": "Get a single calendar event.",
            "properties": {
                "event_name_or_id": {"type": "string"},
                "calendar_name_or_id": {"type": "string"},
            },
            "required": ["event_name_or_id"],
        },
        "delete_calendar_event": {
            "description": "Delete a calendar event.",
            "properties": {
                "event_name_or_id": {"type": "string"},
                "calendar_name_or_id": {"type": "string"},
            },
            "required": ["event_name_or_id"],
        },
        "search_calendar_events": {
            "description": "Search calendar events.",
            "properties": {
                "query": {"type": "string"},
                "calendar_name_or_id": {"type": "string"},
                "time_min": {"type": "string"},
                "time_max": {"type": "string"},
                "max_results": {"type": "integer"},
            },
            "required": ["query"],
        },
    },
    "drive": {
        "list_google_docs": {
            "description": "List Google Docs.",
            "properties": {"max_results": {"type": "integer"}},
            "required": [],
        },
        "read_google_doc": {
            "description": "Read a Google Doc.",
            "properties": {"document_identifier": {"type": "string"}},
            "required": ["document_identifier"],
        },
        "create_google_doc": {
            "description": "Create a Google Doc.",
            "properties": {
                "title": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["title"],
        },
        "update_google_doc": {
            "description": "Update a Google Doc.",
            "properties": {
                "document_identifier": {"type": "string"},
                "content": {"type": "string"},
                "append": {"type": "boolean"},
            },
            "required": ["document_identifier", "content"],
        },
        "search_google_docs": {
            "description": "Search Google Docs.",
            "properties": {
                "query": {"type": "string"},
                "search_content": {"type": "boolean"},
                "max_results": {"type": "integer"},
            },
            "required": ["query"],
        },
        "delete_google_doc": {
            "description": "Delete a Google Doc.",
            "properties": {
                "document_identifier": {"type": "string"},
                "permanent": {"type": "boolean"},
            },
            "required": ["document_identifier"],
        },
        "get_google_doc_info": {
            "description": "Get Google Doc metadata.",
            "properties": {"document_identifier": {"type": "string"}},
            "required": ["document_identifier"],
        },
        "google_drive_search": {
            "description": "Search Google Drive files.",
            "properties": {
                "query": {"type": "string"},
                "file_type": {"type": "string"},
                "limit": {"type": "integer"},
            },
            "required": ["query"],
        },
        "google_drive_read_file": {
            "description": "Read a Google Drive file.",
            "properties": {
                "file_identifier": {"type": "string"},
                "export_format": {"type": "string"},
            },
            "required": ["file_identifier"],
        },
        "google_drive_create_file": {
            "description": "Create a Google Drive file.",
            "properties": {
                "name": {"type": "string"},
                "content": {"type": "string"},
                "file_type": {"type": "string"},
                "parent_folder_identifier": {"type": "string"},
                "template_file_id": {"type": "string"},
            },
            "required": ["name"],
        },
        "google_drive_upload_file": {
            "description": "Upload a local file to Google Drive.",
            "properties": {
                "file_path": {"type": "string"},
                "drive_name": {"type": "string"},
                "parent_folder_identifier": {"type": "string"},
                "overwrite": {"type": "boolean"},
            },
            "required": ["file_path"],
        },
        "google_drive_delete_file": {
            "description": "Delete a Google Drive file.",
            "properties": {
                "file_identifier": {"type": "string"},
                "permanent": {"type": "boolean"},
            },
            "required": ["file_identifier"],
        },
        "google_drive_move_file": {
            "description": "Move a Google Drive file.",
            "properties": {
                "file_identifier": {"type": "string"},
                "destination_folder_identifier": {"type": "string"},
            },
            "required": ["file_identifier", "destination_folder_identifier"],
        },
        "google_drive_copy_file": {
            "description": "Copy a Google Drive file.",
            "properties": {
                "file_identifier": {"type": "string"},
                "new_name": {"type": "string"},
                "destination_folder_identifier": {"type": "string"},
            },
            "required": ["file_identifier"],
        },
        "google_drive_rename_file": {
            "description": "Rename a Google Drive file.",
            "properties": {
                "file_identifier": {"type": "string"},
                "new_name": {"type": "string"},
            },
            "required": ["file_identifier", "new_name"],
        },
        "google_drive_get_file_info": {
            "description": "Get Google Drive file metadata.",
            "properties": {"file_identifier": {"type": "string"}},
            "required": ["file_identifier"],
        },
        "google_drive_list_folder_contents": {
            "description": "List contents of a Google Drive folder.",
            "properties": {
                "folder_identifier": {"type": "string"},
                "include_trashed": {"type": "boolean"},
                "order_by": {"type": "string"},
            },
            "required": ["folder_identifier"],
        },
    },
}


def wrap_call_tool_result(
    payload: dict[str, Any], *, mode: str = "normal"
) -> dict[str, Any]:
    """Build a FastMCP 2.13.0.2 CallToolResult dict matching ADK McpTool output."""
    if mode == "is_error":
        return {
            "content": [
                {
                    "type": "text",
                    "text": payload.get("error", "Error calling tool: simulated error"),
                }
            ],
            "isError": True,
        }
    if mode == "text_only":
        return {
            "content": [{"type": "text", "text": json.dumps(payload)}],
            "isError": False,
        }
    return {
        "content": [{"type": "text", "text": json.dumps(payload)}],
        "structuredContent": payload,
        "isError": False,
    }


def _default_payload_for_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Return realistic domain payloads matching google_mcp/connectors/*.py."""
    # Gmail tools (envelope: {"success": True, "data": {...}})
    if name == "send_email":
        return {
            "success": True,
            "data": {"message_id": "msg_sent_001", "thread_id": "thr_sent_001"},
        }
    if name == "create_draft_email":
        return {
            "success": True,
            "data": {"draft_id": "draft_001", "message_id": "msg_draft_001"},
        }
    if name == "read_email":
        return {
            "success": True,
            "data": {
                "id": "msg_read_001",
                "thread_id": "thr_read_001",
                "subject": "Q4 Plan",
                "from": "alice@example.com",
                "to": "me@example.com",
                "date": "2026-11-27T07:00:00Z",
                "body": "Please review Q4 plan.",
                "html_body": "<p>Please review Q4 plan.</p>",
                "labels": ["INBOX", "UNREAD"],
                "snippet": "Please review Q4 plan.",
            },
        }
    if name in ("search_emails", "read_latest_emails"):
        return {
            "success": True,
            "data": {
                "emails": [
                    {
                        "id": "msg_latest_001",
                        "thread_id": "thr_latest_001",
                        "subject": "Morning Standup Notes",
                        "from": "bob@example.com",
                        "date": "2026-11-27T06:45:00Z",
                        "snippet": "Standup starts at 9:30.",
                        "labels": ["INBOX", "UNREAD"],
                    }
                ],
                "total_found": 1,
                "query": args.get("query", "in:inbox"),
            },
        }
    if name == "modify_email_labels":
        return {
            "success": True,
            "data": {
                "message_id": "msg_mod_001",
                "updated_labels": ["INBOX", "IMPORTANT"],
                "added_labels": args.get("add_label_names") or [],
                "removed_labels": args.get("remove_label_names") or [],
            },
        }
    if name == "list_email_labels":
        return {
            "success": True,
            "data": {
                "labels": [
                    {"id": "INBOX", "name": "INBOX", "type": "system"},
                    {"id": "Label_1", "name": "Work", "type": "user"},
                ],
                "total_count": 2,
            },
        }
    if name in ("create_email_label", "update_email_label", "get_or_create_email_label"):
        return {
            "success": True,
            "data": {
                "id": "Label_42",
                "name": args.get("new_name") or args.get("name") or args.get("label_name") or "Work",
                "type": "user",
                "action": "created_new",
            },
        }
    if name == "delete_email_label":
        return {
            "success": True,
            "data": {
                "deleted_label_id": args.get("label_id", "Label_42"),
                "message": "Label deleted",
            },
        }

    # Calendar tools (envelope: {"success": True, "data": {...}})
    if name == "get_calendar_list":
        return {
            "success": True,
            "data": {
                "calendars": [
                    {"id": "primary", "summary": "Primary Calendar", "primary": True}
                ],
                "total_count": 1,
            },
        }
    if name in ("list_calendar_events", "search_calendar_events"):
        return {
            "success": True,
            "data": {
                "events": [
                    {
                        "id": "evt_list_001",
                        "summary": "Team Sync",
                        "start": "2026-11-27T10:00:00Z",
                        "end": "2026-11-27T10:30:00Z",
                        "status": "confirmed",
                    }
                ],
                "total_count": 1,
                "calendar_name_or_id": args.get("calendar_name_or_id", "primary"),
            },
        }
    if name in ("create_calendar_event", "update_calendar_event"):
        return {
            "success": True,
            "data": {
                "event_id": "evt_created_001",
                "summary": args.get("summary", "Sync"),
                "start": args.get("start_time", "2026-11-27T11:00:00Z"),
                "end": args.get("end_time", "2026-11-27T11:30:00Z"),
                "status": "confirmed",
            },
        }
    if name == "get_calendar_event":
        return {
            "success": True,
            "data": {
                "id": "evt_get_001",
                "summary": "Design Review",
                "start": "2026-11-27T14:00:00Z",
                "end": "2026-11-27T15:00:00Z",
                "status": "confirmed",
            },
        }
    if name == "delete_calendar_event":
        return {
            "success": True,
            "data": {
                "message": "Event deleted",
                "deleted_event": {"summary": args.get("event_name_or_id", "Old Sync")},
                "resolved_event_id": "evt_del_001",
            },
        }

    # Drive & Docs tools (top-level {"success": True, ...})
    if name in ("list_google_docs", "search_google_docs"):
        return {
            "success": True,
            "count": 1,
            "documents": [
                {
                    "id": "doc_list_001",
                    "name": "Q4 Roadmap",
                    "web_link": "https://docs.google.com/document/d/doc_list_001",
                }
            ],
        }
    if name in ("read_google_doc", "create_google_doc", "get_google_doc_info"):
        return {
            "success": True,
            "document": {
                "id": "doc_001",
                "title": args.get("title") or args.get("document_identifier") or "Q4 Roadmap",
                "content": "Q4 milestones and deliverables.",
                "web_link": "https://docs.google.com/document/d/doc_001",
            },
        }
    if name == "update_google_doc":
        return {
            "success": True,
            "document_id": "doc_upd_001",
            "revision_id": "rev_2",
            "message": "Document updated",
        }
    if name == "delete_google_doc":
        return {
            "success": True,
            "document_id": "doc_del_001",
            "message": "Document deleted",
            "deleted_document": str(args.get("document_identifier") or "DocA"),
        }
    if name == "google_drive_search":
        return {
            "success": True,
            "query": args.get("query", ""),
            "total_results": 1,
            "files": [{"id": "file_search_001", "name": "budget.csv", "is_folder": False}],
        }
    if name in (
        "google_drive_read_file",
        "google_drive_create_file",
        "google_drive_upload_file",
        "google_drive_delete_file",
        "google_drive_move_file",
        "google_drive_rename_file",
        "google_drive_get_file_info",
    ):
        return {
            "success": True,
            "file": {
                "id": "file_001",
                "name": args.get("name") or args.get("new_name") or args.get("file_identifier") or "report.pdf",
                "mime_type": "application/pdf",
            },
        }
    if name == "google_drive_copy_file":
        return {
            "success": True,
            "original_file": {"id": "file_orig_001", "name": "template.docx"},
            "copied_file": {
                "id": "file_copy_002",
                "name": args.get("new_name") or "Copy of template.docx",
                "web_view_link": "https://drive.google.com/file/d/file_copy_002",
            },
        }
    if name == "google_drive_list_folder_contents":
        return {
            "success": True,
            "folder": {"id": "fld_001", "name": args.get("folder_identifier", "Work")},
            "folders": [],
            "files": [{"id": "file_in_fld_001", "name": "notes.txt"}],
        }
    return {"success": True}


def _schema_from_prop_spec(prop_spec: dict[str, Any]) -> types.Schema:
    """Convert a TOOL_SPECS property dict into a google.genai.types.Schema."""
    prop_type = str(prop_spec.get("type", "string")).upper()
    if prop_type == "ARRAY":
        items_spec = prop_spec.get("items") or {"type": "string"}
        return types.Schema(
            type=types.Type.ARRAY,
            items=_schema_from_prop_spec(items_spec),
        )
    return types.Schema(type=prop_type)


class FakeMcpTool(BaseTool):
    """In-memory BaseTool mimicking ADK McpTool declaration & FastMCP CallToolResult."""

    def __init__(
        self,
        *,
        name: str,
        description: str = "",
        spec: dict[str, Any] | None = None,
        tool_log: list[dict[str, Any]] | None = None,
        mode: str = "normal",
        payload_overrides: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(name=name, description=description or name)
        self.spec = spec or {}
        self.tool_log = tool_log if tool_log is not None else []
        self.mode = mode
        self.payload_overrides = payload_overrides or {}

    def _get_declaration(self) -> types.FunctionDeclaration | None:
        props = {
            k: _schema_from_prop_spec(v)
            for k, v in self.spec.get("properties", {}).items()
        }
        req = self.spec.get("required", [])
        schema = types.Schema(
            type=types.Type.OBJECT,
            properties=props,
            required=req or None,
        )
        return types.FunctionDeclaration(
            name=self.name,
            description=self.description,
            parameters=schema,
        )

    async def run_async(
        self, *, args: dict[str, Any], tool_context: Any
    ) -> dict[str, Any]:
        self.tool_log.append(
            {
                "tool": self.name,
                "args": copy.deepcopy(args),
                "invocation_id": getattr(tool_context, "invocation_id", None),
            }
        )
        if self.name in self.payload_overrides:
            payload = copy.deepcopy(self.payload_overrides[self.name])
        else:
            payload = _default_payload_for_tool(self.name, args)
        return wrap_call_tool_result(payload, mode=self.mode)


class FakeMcpToolset(BaseToolset):
    """In-memory BaseToolset supplying domain FakeMcpTool instances."""

    def __init__(
        self,
        domain: str,
        tool_log: list[dict[str, Any]],
        *,
        mode: str = "normal",
        payload_overrides: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        super().__init__()
        self.domain = domain
        self.tool_log = tool_log
        self.mode = mode
        self.payload_overrides = payload_overrides or {}
        self.closed = False
        self.close_count = 0

    async def get_tools(self, readonly_context: Any = None) -> list[BaseTool]:
        domain_specs = TOOL_SPECS[self.domain]
        return [
            FakeMcpTool(
                name=tool_name,
                description=spec.get("description", tool_name),
                spec=spec,
                tool_log=self.tool_log,
                mode=self.mode,
                payload_overrides=self.payload_overrides,
            )
            for tool_name, spec in domain_specs.items()
        ]

    async def close(self) -> None:
        self.closed = True
        self.close_count += 1


# ---------------------------------------------------------------------------
# Fake BaseLlm + scripted response helpers (ADK 2.15.1 compatible)
# ---------------------------------------------------------------------------


def llm_text(text: str) -> LlmResponse:
    return LlmResponse(
        content=types.Content(role="model", parts=[types.Part(text=text)]),
        partial=False,
        turn_complete=True,
    )


def llm_tool_call(
    name: str, args: dict[str, Any], call_id: str | None = None
) -> LlmResponse:
    fc = types.FunctionCall(
        id=call_id or f"call_{uuid.uuid4().hex[:8]}",
        name=name,
        args=args,
    )
    return LlmResponse(
        content=types.Content(role="model", parts=[types.Part(function_call=fc)]),
        partial=False,
        turn_complete=True,
    )


def llm_transfer(target_agent: str, call_id: str | None = None) -> LlmResponse:
    return llm_tool_call(
        "transfer_to_agent",
        {"agent_name": target_agent},
        call_id=call_id,
    )


class ScriptedLlmResponder:
    """Queue-based responder asserting agent turn order and returning scripted LlmResponses."""

    def __init__(
        self,
        steps: Iterable[
            tuple[str | None, LlmResponse | Callable[[LlmRequest, str, int], LlmResponse]]
        ],
    ) -> None:
        self._steps = list(steps)
        self._idx = 0

    def __call__(
        self, llm_request: LlmRequest, agent_name: str, call_index: int
    ) -> LlmResponse:
        if self._idx >= len(self._steps):
            raise AssertionError(
                f"ScriptedLlmResponder exhausted at call {call_index} (agent={agent_name})"
            )
        expected_agent, action = self._steps[self._idx]
        self._idx += 1
        if expected_agent is not None:
            assert (
                agent_name == expected_agent
            ), f"Step {self._idx - 1}: expected agent {expected_agent!r}, got {agent_name!r}"
        if callable(action):
            return action(llm_request, agent_name, call_index)
        return action.model_copy(deep=True)

    @property
    def remaining(self) -> int:
        return len(self._steps) - self._idx


class FakeLlm(BaseLlm):
    """Deterministic BaseLlm subclass for ADK 2.15.1 Runner E2E tests."""

    model: str = "fake-gemini-2.5-flash"
    responder: Callable[[LlmRequest, str, int], LlmResponse]
    requests: list[tuple[str, LlmRequest]] = Field(default_factory=list)

    @property
    def capabilities(self) -> LlmCapabilities:
        return LlmCapabilities(output_schema_and_tools=True)

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        labels = getattr(llm_request.config, "labels", None) or {}
        agent_name = labels.get("adk_agent_name", "unknown")
        call_index = len(self.requests)
        self.requests.append((agent_name, llm_request))
        response = self.responder(llm_request, agent_name, call_index)
        if response.partial is None:
            response = response.model_copy(update={"partial": False})
        yield response


# ---------------------------------------------------------------------------
# Runner cloning factory & ADK Context / Request / Tool helpers
# ---------------------------------------------------------------------------


def clone_agent_tree(
    fake_llm: FakeLlm,
    *,
    tool_log: list[dict[str, Any]] | None = None,
    mode: str = "normal",
    payload_overrides: dict[str, dict[str, Any]] | None = None,
) -> tuple[Any, dict[str, FakeMcpToolset], list[dict[str, Any]]]:
    """Clone root_agent & sub_agents with FakeLlm and FakeMcpToolsets without mutating globals."""
    from my_agent.agent import root_agent

    log = tool_log if tool_log is not None else []
    domain_by_agent = {
        "gmail_agent": "gmail",
        "calendar_agent": "calendar",
        "drive_agent": "drive",
    }
    fake_toolsets: dict[str, FakeMcpToolset] = {}
    cloned_subs = []
    for sub in root_agent.sub_agents:
        domain = domain_by_agent[sub.name]
        ts = FakeMcpToolset(
            domain,
            log,
            mode=mode,
            payload_overrides=payload_overrides,
        )
        fake_toolsets[sub.name] = ts
        cloned_subs.append(sub.clone(update={"model": fake_llm, "tools": [ts]}))

    cloned_root = root_agent.clone(
        update={"model": fake_llm, "sub_agents": cloned_subs}
    )
    return cloned_root, fake_toolsets, log


async def build_e2e_runner(
    steps: Iterable[
        tuple[str | None, LlmResponse | Callable[[LlmRequest, str, int], LlmResponse]]
    ],
    *,
    initialize_state: bool = True,
    state_overrides: dict[str, Any] | None = None,
    mode: str = "normal",
    payload_overrides: dict[str, dict[str, Any]] | None = None,
    user_id: str = "e2e_user",
    session_id: str = "e2e_session",
) -> dict[str, Any]:
    """Build a complete in-memory ADK Runner + cloned agents + session for E2E tests."""
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from my_agent.config import APP_NAME
    from my_agent.session.state_schema import build_default_state

    responder = ScriptedLlmResponder(steps)
    fake_llm = FakeLlm(responder=responder)
    cloned_root, fake_toolsets, tool_log = clone_agent_tree(
        fake_llm, mode=mode, payload_overrides=payload_overrides
    )

    session_service = InMemorySessionService()
    if initialize_state:
        initial_state = build_default_state(state_overrides)
    else:
        initial_state = dict(state_overrides or {})

    session = await session_service.create_session(
        app_name=APP_NAME,
        user_id=user_id,
        session_id=session_id,
        state=initial_state,
    )
    runner = Runner(
        agent=cloned_root,
        app_name=APP_NAME,
        session_service=session_service,
    )
    return {
        "runner": runner,
        "session_service": session_service,
        "session": session,
        "fake_llm": fake_llm,
        "responder": responder,
        "fake_toolsets": fake_toolsets,
        "tool_log": tool_log,
        "cloned_root": cloned_root,
        "user_id": user_id,
        "session_id": session_id,
        "app_name": APP_NAME,
    }


async def run_turn(
    runner: Any,
    user_id: str,
    session_id: str,
    text: str,
) -> tuple[list[Any], str]:
    """Execute one user turn through ADK Runner and return (events, final_text)."""
    msg = types.Content(role="user", parts=[types.Part(text=text)])
    events: list[Any] = []
    async for event in runner.run_async(
        user_id=user_id, session_id=session_id, new_message=msg
    ):
        events.append(event)

    final_texts: list[str] = []
    for ev in reversed(events):
        content = getattr(ev, "content", None)
        if content and getattr(content, "parts", None):
            parts_text = [
                p.text for p in content.parts if getattr(p, "text", None)
            ]
            if parts_text:
                final_texts = parts_text
                break
    return events, "\n".join(final_texts)


def _extract_system_instruction_text(llm_request: LlmRequest) -> str:
    sys_inst = getattr(getattr(llm_request, "config", None), "system_instruction", None)
    if sys_inst is None:
        return ""
    if isinstance(sys_inst, str):
        return sys_inst
    if isinstance(sys_inst, list):
        return "\n".join(str(x) for x in sys_inst)
    parts = getattr(sys_inst, "parts", None)
    if parts:
        return "\n".join(getattr(p, "text", "") or "" for p in parts)
    return str(sys_inst)


def get_audit_tool_name(entry: dict[str, Any] | None) -> str | None:
    """Return the tool name from an audit:tool_history entry across sub-key variants."""
    if not isinstance(entry, dict):
        return None
    return entry.get("tool") or entry.get("tool_name")


def get_memory_record_id(record: dict[str, Any] | None) -> str | None:
    """Return the record identifier from a memory:last_* state dict."""
    if not isinstance(record, dict):
        return None
    return (
        record.get("id")
        or record.get("message_id")
        or record.get("event_id")
        or record.get("document_id")
        or record.get("file_id")
    )


def assert_root_unsupported_tool_instruction(
    root_agent: Any, llm_request: LlmRequest
) -> None:
    """Verify root_agent.instruction and system_instruction cover supported services and refusal."""
    refusal_markers = (
        "not available",
        "unavailable",
        "unsupported",
        "outside",
        "only support",
        "only handle",
        "only assist",
        "cannot",
        "can't",
        "do not have",
        "don't have",
        "refuse",
        "not supported",
        "not integrated",
        "no access",
    )
    sys_text = _extract_system_instruction_text(llm_request)
    assert sys_text.strip(), "root_agent system_instruction must not be empty"

    texts_to_check: list[tuple[str, str]] = [
        ("LlmRequest.config.system_instruction", sys_text)
    ]
    raw_instr = getattr(root_agent, "instruction", None)
    assert isinstance(raw_instr, str) or callable(raw_instr), (
        f"root_agent.instruction must be str or callable InstructionProvider, "
        f"got {type(raw_instr).__name__}"
    )
    if isinstance(raw_instr, str):
        assert raw_instr.strip(), "root_agent.instruction must not be empty"
        texts_to_check.append(("root_agent.instruction", raw_instr))

    for label, text in texts_to_check:
        lower = text.lower()
        assert "gmail" in lower, f"{label} must mention Gmail"
        assert "calendar" in lower, f"{label} must mention Calendar"
        assert "drive" in lower or "docs" in lower, (
            f"{label} must mention Drive or Docs"
        )
        assert any(marker in lower for marker in refusal_markers), (
            f"{label} must instruct unsupported-tool refusal"
        )


async def make_callback_context(
    *,
    state: dict[str, Any] | None = None,
    user_text: str | None = "List my emails",
    invocation_id: str = "inv-1",
    agent_name: str = "root_agent",
) -> Any:
    """Create a real ADK 2.15.1 Context usable as CallbackContext / ToolContext."""
    from google.adk.agents.context import Context
    from google.adk.agents.invocation_context import InvocationContext
    from google.adk.agents.llm_agent import LlmAgent
    from google.adk.events.event_actions import EventActions
    from google.adk.sessions import InMemorySessionService

    svc = InMemorySessionService()
    session = await svc.create_session(
        app_name="test_app",
        user_id="test_user",
        session_id=f"sess_{uuid.uuid4().hex[:8]}",
        state=copy.deepcopy(state) if state is not None else {},
    )
    agent = LlmAgent(name=agent_name, model="gemini-2.5-flash")
    user_content = (
        types.Content(role="user", parts=[types.Part(text=user_text)])
        if user_text is not None
        else None
    )
    inv_ctx = InvocationContext(
        session_service=svc,
        invocation_id=invocation_id,
        agent=agent,
        session=session,
        user_content=user_content,
    )
    return Context(inv_ctx, event_actions=EventActions())


def make_llm_request(
    *,
    user_text: str | None = "List my emails",
    contents: list[types.Content] | None = None,
    transient_texts: list[str] | None = None,
) -> LlmRequest:
    """Create a real ADK LlmRequest for before_model_guardrail tests."""
    req_contents = list(contents) if contents is not None else []
    if contents is None and user_text is not None:
        req_contents.append(
            types.Content(role="user", parts=[types.Part(text=user_text)])
        )
    req = LlmRequest(contents=req_contents)
    if transient_texts:
        transient_items = [
            types.Content(role="user", parts=[types.Part(text=t)])
            for t in transient_texts
        ]
        if hasattr(req, "_transient_user_contents"):
            req._transient_user_contents = transient_items
            req.contents.extend(transient_items)
    return req


class _SimpleMockTool(BaseTool):
    """Concrete BaseTool subclass for direct guardrail/callback tests."""

    async def run_async(
        self, *, args: dict[str, Any], tool_context: Any
    ) -> dict[str, Any]:
        return {"ok": True}


def make_mock_tool(name: str, description: str = "") -> BaseTool:
    return _SimpleMockTool(name=name, description=description or name)
