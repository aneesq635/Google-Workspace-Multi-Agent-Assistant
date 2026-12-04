# Workspace Multi-Agent Assistant

A multi-agent assistant built with **Google ADK** that manages Gmail, Google Calendar, Google Drive/Docs, and Notion through four standalone FastMCP servers (`google_mcp/`).

## Architecture

```
User ──► root_agent (orchestrator, NO tools)
            ├── gmail_agent     ──► google_mcp/connectors/gmail_server.py     (11 tools)
            ├── calendar_agent  ──► google_mcp/connectors/calendar_server.py  (7 tools)
            ├── drive_agent     ──► google_mcp/connectors/drive_server.py     (17 tools)
            └── notion_agent    ──► google_mcp/connectors/notion_server.py    (13 tools)
```

- **Hub-and-spoke delegation**: `root_agent` has no tools; it transfers to a specialist via ADK `sub_agents`. Specialists set `disallow_transfer_to_peers=True` and hand control back to `root_agent` for other domains.
- **Model**: `gemini-3.5-flash` for all agents (`my_agent/config.py`).
- **Unsupported requests** (Slack, Jira, web search, etc.): the orchestrator says it doesn't have that tool and lists what is supported. Harmful or off-topic requests are declined.
- **MCP connection**: each specialist uses `McpToolset` with stdio, launching `python -m connectors.<server>` from `google_mcp/`.

## Safety guardrails (`my_agent/callbacks/`)

| Callback | Attached to | Behavior |
| :--- | :--- | :--- |
| `before_model_guardrail` | root + all sub-agents | Initializes missing session state, handles confirmation replies (yes/cancel), blocks prompt injection, leaked secrets, and harmful content before the LLM call |
| `before_tool_guardrail` | all sub-agents | Lets `transfer_to_agent` through, validates arguments (emails, blocked domains, empty/wildcard delete targets, `max_results` clamp), requires explicit user confirmation for destructive/external tools, logs every call |
| `after_tool_state_updater` | all sub-agents | Records last email/event/doc/file/Notion item into shared memory |

Tools gated behind confirmation: `send_email`, `delete_calendar_event`, `google_drive_delete_file`, `delete_google_doc`, `delete_email_label`.

## Session service & shared state

`InMemorySessionService` (no persistence across restarts). Full shared state schema (`my_agent/session/state_schema.py`):

- `user:` display_name, timezone, default_calendar, email_signature
- `app:` blocked_email_domains, max_results_limit, confirmation_required_tools
- `memory:` last_email, last_event, last_doc, last_drive_file, last_notion_page
- `gmail_last_output`, `calendar_last_output`, `drive_last_output`, `notion_last_output`
- `pending_confirmation`, `confirmed_action`
- `guardrail:` blocked_model_calls, blocked_tool_calls, audit_log
- `audit:` tool_call_count, tool_history

## Project structure

```
smallBuild/
├── google_mcp/                 # Standalone FastMCP servers (see google_mcp/README.md)
├── my_agent/
│   ├── __init__.py
│   ├── .env                    # GOOGLE_API_KEY
│   ├── config.py               # Paths, model name, limits
│   ├── agent.py                # root_agent (orchestrator)
│   ├── runner.py               # WorkspaceAssistantRunner + CLI
│   ├── session/                # state_schema.py, session_manager.py
│   ├── callbacks/              # model_guardrails.py, tool_guardrails.py, state_callbacks.py
│   ├── sub_agents/             # mcp_factory.py, gmail_agent.py, calendar_agent.py, drive_agent.py, notion_agent.py
│   └── tests/                  # test_guardrails.py, test_session_state.py, test_agent_wiring.py, e2e/
└── venv/
```

## Setup

1. Create/activate the virtual environment (from `d:\Projects\smallBuild`):
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```
2. Install dependencies (ADK needs `mcp>=1.24,<3`):
   ```powershell
   pip install "google-adk[mcp]"
   pip install -r google_mcp\requirements.txt
   ```
3. Set your Gemini key in `my_agent/.env`:
   ```
   GOOGLE_API_KEY=your_key_here
   ```
4. Provide Google OAuth files and Notion credentials in `google_mcp/`: `.env` (including `NOTION_API_KEY` and optional `NOTION_DATABASE_ID`), `credentials.json`, and `google_token.json`. To (re)authorize Google:
   ```powershell
   cd google_mcp
   python google_auth.py
   ```

## Running

Run from `d:\Projects\smallBuild`.

**ADK Web UI** (in-memory sessions):
```powershell
adk web --session_service_uri=memory://
```
Select `my_agent` in the UI.

**Custom Python runner** (interactive CLI; `/state` dumps session state, `exit` quits):
```powershell
python -m my_agent.runner
```

**Programmatic use**:
```python
import asyncio
from my_agent.runner import WorkspaceAssistantRunner

async def main():
    runner = WorkspaceAssistantRunner()
    print(await runner.ask("What's on my calendar tomorrow?"))
    print((await runner.get_state())["memory:last_event"])
    await runner.close()   # shuts down the MCP subprocesses

asyncio.run(main())
```

## Example prompts

- "Show my latest 5 emails" → `gmail_agent`
- "Schedule a meeting tomorrow at 3pm called Design Review" → `calendar_agent`
- "Find the Q3 report doc in Drive" → `drive_agent`
- "List my Notion databases" → `notion_agent`
- "Delete that event" → asks for confirmation before deleting
- "Post this to Slack" → told the tool is not available

## Tests

```powershell
python -m pytest my_agent/tests
python -m unittest my_agent/tests/test_agent_wiring.py   # includes live MCP discovery of 48 tools
```

## Notes

- State is lost on restart (`InMemorySessionService`).
- Each MCP server runs as its own subprocess; call `await runner.close()` to stop them.
- Destructive actions always require explicit user confirmation.
