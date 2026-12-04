# Modular MCP Servers (`google_mcp`)

This package provides **four dedicated, standalone Model Context Protocol (MCP) servers** for Google Workspace and Notion:
1. **Gmail Server** (`connectors/gmail_server.py`) - 11 tools for sending, reading, searching emails, and managing drafts and labels.
2. **Google Calendar Server** (`connectors/calendar_server.py`) - 7 tools for reading calendars, managing events, and searching schedules.
3. **Google Drive & Docs Server** (`connectors/drive_server.py`) - 17 tools for searching, reading, creating, uploading, moving, copying, and renaming files on Drive, plus full Google Docs CRUD support.
4. **Notion Server** (`connectors/notion_server.py`) - 13 tools for managing Notion databases, pages, content blocks, comments, archiving/restoring pages, schema properties, and workspace users.

All servers are decoupled, share helper utilities in `shared/`, have zero hardcoded paths, and contain no Slack or Jira dependencies (Notion communicates via Notion REST API using `requests`).

---

## Folder Structure

```
google_mcp/
├── .env                      # Local environment variables
├── .env.example              # Sample environment template
├── credentials.json          # Google OAuth2 client secrets
├── google_token.json         # Authorized user tokens with auto-refresh
├── requirements.txt          # Python dependencies
├── google_auth.py            # Browser OAuth2 login flow script
├── README.md                 # This documentation
├── shared/
│   ├── __init__.py
│   ├── google_client.py      # Reusable client with lazy service loading & token refresh
│   └── utility_functions.py  # Standalone Google and Notion helper functions
├── connectors/
│   ├── __init__.py
│   ├── gmail_server.py       # Gmail MCP Server
│   ├── calendar_server.py    # Calendar MCP Server
│   ├── drive_server.py       # Google Drive & Docs MCP Server
│   └── notion_server.py      # Notion MCP Server
└── tests/
    ├── __init__.py
    └── test_connectors.py    # Comprehensive test suite
```

---

## Installation & Setup

1. Copy the entire `google_mcp` folder into your destination project.
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Ensure `.env`, `credentials.json`, and `google_token.json` are present in `google_mcp/` (see `.env.example`; set `NOTION_API_KEY` and optionally `NOTION_DATABASE_ID` in `.env` for Notion).

### If Credentials Expire or Need Re-Authorization:
If your token expires or you need to grant new permissions, run:
```bash
python google_auth.py
```
This opens a browser window for Google login, authorizes the required scopes, and automatically saves a fresh `google_token.json`.

---

## How to Assign Connectors to Individual Agents

In a multi-agent framework (such as Hermes, Claude Code, LangGraph, CrewAI, AutoGen, or Custom Agent Orchestrators), configure each agent to launch its designated connector using `stdio` transport.

### 1. Gmail Agent
- **Connector File**: `connectors/gmail_server.py`
- **Command**: `python -m connectors.gmail_server` (or `python connectors/gmail_server.py stdio`)
- **Tools Provided**:
  - `send_email`
  - `create_draft_email`
  - `read_email`
  - `search_emails`
  - `modify_email_labels`
  - `list_email_labels`
  - `create_email_label`
  - `update_email_label`
  - `delete_email_label`
  - `read_latest_emails`
  - `get_or_create_email_label`

### 2. Google Calendar Agent
- **Connector File**: `connectors/calendar_server.py`
- **Command**: `python -m connectors.calendar_server` (or `python connectors/calendar_server.py stdio`)
- **Tools Provided**:
  - `get_calendar_list`
  - `list_calendar_events`
  - `create_calendar_event`
  - `update_calendar_event`
  - `get_calendar_event`
  - `delete_calendar_event`
  - `search_calendar_events`

### 3. Google Drive Agent
- **Connector File**: `connectors/drive_server.py`
- **Command**: `python -m connectors.drive_server` (or `python connectors/drive_server.py stdio`)
- **Tools Provided**:
  - *Drive*: `google_drive_search`, `google_drive_read_file`, `google_drive_create_file`, `google_drive_upload_file`, `google_drive_delete_file`, `google_drive_move_file`, `google_drive_copy_file`, `google_drive_rename_file`, `google_drive_get_file_info`, `google_drive_list_folder_contents`
  - *Docs*: `list_google_docs`, `read_google_doc`, `create_google_doc`, `update_google_doc`, `search_google_docs`, `delete_google_doc`, `get_google_doc_info`

### 4. Notion Agent
- **Connector File**: `connectors/notion_server.py`
- **Command**: `python -m connectors.notion_server` (or `python connectors/notion_server.py stdio`)
- **Tools Provided**:
  - `get_notion_databases`, `get_notion_data`, `get_notion_page_data`, `search_notion_pages`, `update_notion_page`, `append_notion_page_content`, `get_notion_comments`, `create_notion_comment`, `archive_notion_page`, `get_notion_users`, `create_notion_database`, `create_notion_page_in_database`, `add_notion_database_property`

---

## Standard MCP JSON Configuration Example

If your agent orchestrator uses an `mcp_servers.json` configuration file, configure them separately as follows:

```json
{
  "mcpServers": {
    "gmail": {
      "command": "python",
      "args": ["-m", "connectors.gmail_server"],
      "cwd": "/path/to/google_mcp"
    },
    "calendar": {
      "command": "python",
      "args": ["-m", "connectors.calendar_server"],
      "cwd": "/path/to/google_mcp"
    },
    "google_drive": {
      "command": "python",
      "args": ["-m", "connectors.drive_server"],
      "cwd": "/path/to/google_mcp"
    },
    "notion": {
      "command": "python",
      "args": ["-m", "connectors.notion_server"],
      "cwd": "/path/to/google_mcp"
    }
  }
}
```

---

## Running Verification Tests

Run the unit tests anytime to verify that all tools are registered and configuration is intact:
```bash
python -m unittest tests/test_connectors.py
```
