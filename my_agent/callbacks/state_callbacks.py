"""After-tool state extraction callback for workspace resource memory (Feature F7)."""

from __future__ import annotations

import json
from typing import Any

from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext

from my_agent.callbacks.tool_guardrails import scrub_secrets
from my_agent.session.state_schema import ensure_session_state

_IGNORED_GMAIL_LABEL_TOOLS = frozenset(
    {
        "list_email_labels",
        "create_email_label",
        "update_email_label",
        "delete_email_label",
        "get_or_create_email_label",
    }
)
_EMAIL_LIST_TOOLS = frozenset({"read_email", "search_emails", "read_latest_emails"})
_CALENDAR_EVENT_TOOLS = frozenset(
    {"create_calendar_event", "update_calendar_event", "get_calendar_event"}
)
_CALENDAR_LIST_TOOLS = frozenset({"list_calendar_events", "search_calendar_events"})
_DOC_SINGLE_TOOLS = frozenset({"read_google_doc", "create_google_doc", "get_google_doc_info"})
_DOC_LIST_TOOLS = frozenset({"list_google_docs", "search_google_docs"})
_DRIVE_FILE_TOOLS = frozenset(
    {
        "google_drive_read_file",
        "google_drive_create_file",
        "google_drive_upload_file",
        "google_drive_move_file",
        "google_drive_rename_file",
        "google_drive_get_file_info",
        "google_drive_delete_file",
    }
)


def _to_json_primitive(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return scrub_secrets(value)
    if isinstance(value, list):
        return [_to_json_primitive(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _to_json_primitive(v) for k, v in value.items()}
    return scrub_secrets(str(value))


def _compact_record(fields: dict[str, Any]) -> dict[str, Any]:
    return {
        str(k): _to_json_primitive(v)
        for k, v in fields.items()
        if v is not None
    }


def _unwrap_tool_response(tool_response: Any) -> dict[str, Any] | None:
    if not isinstance(tool_response, dict):
        return None
    if tool_response.get("isError") is True:
        return None
    if tool_response.get("status") in {"confirmation_required", "blocked", "error"}:
        return None

    payload: dict[str, Any] | None = None
    structured = tool_response.get("structuredContent")
    if isinstance(structured, dict):
        payload = structured
    elif isinstance(tool_response.get("content"), list):
        for item in tool_response["content"]:
            if not isinstance(item, dict):
                continue
            text = item.get("text")
            if not isinstance(text, str) or not text.strip():
                continue
            try:
                parsed = json.loads(text)
            except (ValueError, TypeError):
                continue
            if isinstance(parsed, dict):
                payload = parsed
                break
        if payload is None:
            return None
    else:
        payload = tool_response

    if not isinstance(payload, dict):
        return None
    if payload.get("status") in {"confirmation_required", "blocked", "error"}:
        return None
    if payload.get("success") is False:
        return None
    if "error" in payload and not payload.get("success"):
        return None
    return payload


def _extract_email_memory(
    tool_name: str,
    args: dict[str, Any],
    payload: dict[str, Any],
) -> dict[str, Any] | None:
    if tool_name in _IGNORED_GMAIL_LABEL_TOOLS:
        return None

    data = payload.get("data") if isinstance(payload.get("data"), dict) else payload

    if tool_name == "send_email":
        return _compact_record(
            {
                "tool": tool_name,
                "message_id": data.get("message_id"),
                "thread_id": data.get("thread_id"),
                "to": args.get("to"),
                "subject": args.get("subject"),
            }
        )

    if tool_name == "create_draft_email":
        return _compact_record(
            {
                "tool": tool_name,
                "draft_id": data.get("draft_id"),
                "message_id": data.get("message_id"),
                "to": args.get("to"),
                "subject": args.get("subject"),
            }
        )

    if tool_name == "modify_email_labels":
        return _compact_record(
            {
                "tool": tool_name,
                "message_id": data.get("message_id"),
                "updated_labels": data.get("updated_labels"),
            }
        )

    if tool_name in _EMAIL_LIST_TOOLS:
        emails = data.get("emails")
        if isinstance(emails, list):
            if not emails or not isinstance(emails[0], dict):
                return None
            first = emails[0]
            return _compact_record(
                {
                    "tool": tool_name,
                    "id": first.get("id") or first.get("message_id"),
                    "thread_id": first.get("thread_id"),
                    "subject": first.get("subject"),
                    "from": first.get("from"),
                    "to": first.get("to"),
                    "date": first.get("date"),
                    "snippet": first.get("snippet"),
                }
            )
        if any(k in data for k in ("id", "message_id", "thread_id", "subject")):
            return _compact_record(
                {
                    "tool": tool_name,
                    "id": data.get("id") or data.get("message_id"),
                    "thread_id": data.get("thread_id"),
                    "subject": data.get("subject"),
                    "from": data.get("from"),
                    "to": data.get("to"),
                    "date": data.get("date"),
                    "snippet": data.get("snippet"),
                }
            )

    return None


def _extract_event_memory(tool_name: str, payload: dict[str, Any]) -> dict[str, Any] | None:
    if tool_name == "get_calendar_list":
        return None

    data = payload.get("data") if isinstance(payload.get("data"), dict) else payload

    if tool_name in _CALENDAR_EVENT_TOOLS:
        return _compact_record(
            {
                "tool": tool_name,
                "event_id": data.get("event_id") or data.get("id") or data.get("resolved_event_id"),
                "summary": data.get("summary"),
                "start": data.get("start"),
                "end": data.get("end"),
                "status": data.get("status"),
                "html_link": data.get("html_link"),
                "calendar_id": data.get("resolved_calendar_id") or data.get("calendar_name_or_id"),
            }
        )

    if tool_name in _CALENDAR_LIST_TOOLS:
        events = data.get("events")
        if not isinstance(events, list) or not events or not isinstance(events[0], dict):
            return None
        ev = events[0]
        return _compact_record(
            {
                "tool": tool_name,
                "event_id": ev.get("id") or ev.get("event_id"),
                "summary": ev.get("summary"),
                "start": ev.get("start"),
                "end": ev.get("end"),
                "location": ev.get("location"),
                "status": ev.get("status"),
                "html_link": ev.get("html_link"),
                "calendar_id": data.get("resolved_calendar_id"),
            }
        )

    if tool_name == "delete_calendar_event":
        deleted_event = data.get("deleted_event")
        deleted_summary = deleted_event.get("summary") if isinstance(deleted_event, dict) else None
        return _compact_record(
            {
                "tool": tool_name,
                "event_id": data.get("resolved_event_id") or data.get("event_id"),
                "summary": deleted_summary,
                "calendar_id": data.get("resolved_calendar_id"),
                "deleted": True,
            }
        )

    return None


def _extract_doc_memory(tool_name: str, payload: dict[str, Any]) -> dict[str, Any] | None:
    if tool_name in _DOC_SINGLE_TOOLS:
        doc = payload.get("document")
        if not isinstance(doc, dict):
            return None
        return _compact_record(
            {
                "tool": tool_name,
                "document_id": doc.get("id") or doc.get("document_id"),
                "title": doc.get("title") or doc.get("name"),
                "web_link": doc.get("web_link") or doc.get("web_view_link"),
                "revision_id": doc.get("revision_id"),
            }
        )

    if tool_name == "update_google_doc":
        return _compact_record(
            {
                "tool": tool_name,
                "document_id": payload.get("document_id"),
                "title": payload.get("matched_name"),
                "revision_id": payload.get("revision_id"),
            }
        )

    if tool_name == "delete_google_doc":
        return _compact_record(
            {
                "tool": tool_name,
                "document_id": payload.get("document_id"),
                "title": payload.get("deleted_document"),
                "deleted": True,
            }
        )

    if tool_name in _DOC_LIST_TOOLS:
        docs = payload.get("documents")
        if not isinstance(docs, list) or not docs or not isinstance(docs[0], dict):
            return None
        doc = docs[0]
        return _compact_record(
            {
                "tool": tool_name,
                "document_id": doc.get("id") or doc.get("document_id"),
                "title": doc.get("title") or doc.get("name"),
                "web_link": doc.get("web_link") or doc.get("web_view_link"),
                "modified_time": doc.get("modified_time"),
            }
        )

    return None


def _extract_drive_memory(tool_name: str, payload: dict[str, Any]) -> dict[str, Any] | None:
    if tool_name in _DRIVE_FILE_TOOLS:
        file_obj = payload.get("file")
        if not isinstance(file_obj, dict):
            return None
        record: dict[str, Any] = {
            "tool": tool_name,
            "file_id": file_obj.get("id"),
            "name": file_obj.get("name") or file_obj.get("new_name"),
            "mime_type": file_obj.get("mime_type") or file_obj.get("original_mime_type"),
            "web_view_link": file_obj.get("web_view_link") or file_obj.get("web_link"),
        }
        if tool_name == "google_drive_delete_file":
            record["deleted"] = True
        return _compact_record(record)

    if tool_name == "google_drive_copy_file":
        copied = payload.get("copied_file")
        if not isinstance(copied, dict):
            return None
        return _compact_record(
            {
                "tool": tool_name,
                "file_id": copied.get("id"),
                "name": copied.get("name"),
                "web_view_link": copied.get("web_view_link"),
                "created_time": copied.get("created_time"),
            }
        )

    if tool_name == "google_drive_search":
        files = payload.get("files")
        if not isinstance(files, list) or not files or not isinstance(files[0], dict):
            return None
        file_obj = files[0]
        return _compact_record(
            {
                "tool": tool_name,
                "file_id": file_obj.get("id"),
                "name": file_obj.get("name"),
                "mime_type": file_obj.get("mime_type"),
                "web_view_link": file_obj.get("web_view_link"),
            }
        )

    if tool_name == "google_drive_list_folder_contents":
        files = payload.get("files")
        if isinstance(files, list) and files and isinstance(files[0], dict):
            file_obj = files[0]
            return _compact_record(
                {
                    "tool": tool_name,
                    "file_id": file_obj.get("id"),
                    "name": file_obj.get("name"),
                    "mime_type": file_obj.get("mime_type"),
                    "web_view_link": file_obj.get("web_view_link"),
                }
            )
        folders = payload.get("folders")
        if isinstance(folders, list) and folders and isinstance(folders[0], dict):
            folder_obj = folders[0]
            return _compact_record(
                {
                    "tool": tool_name,
                    "file_id": folder_obj.get("id"),
                    "name": folder_obj.get("name"),
                    "is_folder": True,
                }
            )
        folder = payload.get("folder")
        if isinstance(folder, dict):
            return _compact_record(
                {
                    "tool": tool_name,
                    "file_id": folder.get("id"),
                    "name": folder.get("name"),
                    "is_folder": True,
                }
            )

    return None


def _extract_notion_memory(tool_name: str, payload: dict[str, Any]) -> dict[str, Any] | None:
    if tool_name == "get_notion_page_data":
        data = payload.get("data")
        if isinstance(data, dict) and isinstance(data.get("page"), dict):
            page = data["page"]
            return _compact_record(
                {
                    "tool": tool_name,
                    "id": page.get("id"),
                    "title": page.get("title"),
                    "url": page.get("url"),
                    "archived": page.get("archived"),
                }
            )
        return None

    if tool_name in {"update_notion_page", "archive_notion_page", "create_notion_page_in_database"}:
        page = payload.get("page")
        if not isinstance(page, dict):
            return None
        record: dict[str, Any] = {
            "tool": tool_name,
            "id": page.get("id"),
            "title": page.get("title"),
            "url": page.get("url"),
            "archived": page.get("archived"),
        }
        return _compact_record(record)

    if tool_name == "create_notion_database":
        db = payload.get("database")
        if not isinstance(db, dict):
            return None
        return _compact_record(
            {
                "tool": tool_name,
                "id": db.get("id"),
                "title": db.get("title"),
                "url": db.get("url"),
                "type": "database",
            }
        )

    if tool_name == "search_notion_pages":
        results = payload.get("results")
        if isinstance(results, list) and results and isinstance(results[0], dict):
            first = results[0]
            return _compact_record(
                {
                    "tool": tool_name,
                    "id": first.get("id"),
                    "title": first.get("title"),
                    "url": first.get("url"),
                    "type": first.get("type"),
                }
            )
        return None

    if tool_name == "get_notion_data":
        if payload.get("database_id"):
            return _compact_record(
                {
                    "tool": tool_name,
                    "database_id": payload.get("database_id"),
                    "database_identifier": payload.get("database_identifier"),
                    "type": "database",
                }
            )
        return None

    return None


def after_tool_state_updater(
    tool: BaseTool,
    args: dict[str, Any],
    tool_context: ToolContext,
    tool_response: dict[str, Any],
) -> dict[str, Any] | None:
    """Update workspace resource memory keys from successful MCP tool responses."""
    if tool.name == "transfer_to_agent":
        return None

    state = ensure_session_state(tool_context.state)
    payload = _unwrap_tool_response(tool_response)
    if payload is None:
        return None

    safe_args = args if isinstance(args, dict) else {}

    email_mem = _extract_email_memory(tool.name, safe_args, payload)
    if email_mem:
        state["memory:last_email"] = email_mem
        return None

    event_mem = _extract_event_memory(tool.name, payload)
    if event_mem:
        state["memory:last_event"] = event_mem
        return None

    doc_mem = _extract_doc_memory(tool.name, payload)
    if doc_mem:
        state["memory:last_doc"] = doc_mem
        return None

    drive_mem = _extract_drive_memory(tool.name, payload)
    if drive_mem:
        state["memory:last_drive_file"] = drive_mem
        return None

    notion_mem = _extract_notion_memory(tool.name, payload)
    if notion_mem:
        state["memory:last_notion_page"] = notion_mem
        return None

    return None


__all__ = ["after_tool_state_updater"]
