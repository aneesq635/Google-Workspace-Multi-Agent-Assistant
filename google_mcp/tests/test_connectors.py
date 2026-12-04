import unittest
import os
import sys
import asyncio

# Ensure google_mcp root is in path
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from shared.google_client import _get_google_client, TOKEN_FILE, CREDS_FILE
from connectors.gmail_server import mcp as gmail_mcp
from connectors.calendar_server import mcp as calendar_mcp
from connectors.drive_server import mcp as drive_mcp
from connectors.notion_server import mcp as notion_mcp


class TestToolRegistrations(unittest.TestCase):
    """Verify all expected tools are properly registered on each FastMCP server instance"""

    def setUp(self):
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            gmail_res = loop.run_until_complete(gmail_mcp._tool_manager.get_tools())
            self.gmail_tools = list(gmail_res.keys()) if isinstance(gmail_res, dict) else [getattr(t, 'name', str(t)) for t in gmail_res]

            cal_res = loop.run_until_complete(calendar_mcp._tool_manager.get_tools())
            self.calendar_tools = list(cal_res.keys()) if isinstance(cal_res, dict) else [getattr(t, 'name', str(t)) for t in cal_res]

            drive_res = loop.run_until_complete(drive_mcp._tool_manager.get_tools())
            self.drive_tools = list(drive_res.keys()) if isinstance(drive_res, dict) else [getattr(t, 'name', str(t)) for t in drive_res]

            notion_res = loop.run_until_complete(notion_mcp._tool_manager.get_tools())
            self.notion_tools = list(notion_res.keys()) if isinstance(notion_res, dict) else [getattr(t, 'name', str(t)) for t in notion_res]
        finally:
            loop.close()

    def test_gmail_tools_count_and_names(self):
        expected_gmail = {
            "send_email",
            "create_draft_email",
            "read_email",
            "search_emails",
            "modify_email_labels",
            "list_email_labels",
            "create_email_label",
            "update_email_label",
            "delete_email_label",
            "read_latest_emails",
            "get_or_create_email_label"
        }
        for tool_name in expected_gmail:
            self.assertIn(tool_name, self.gmail_tools, f"Missing Gmail tool: {tool_name}")
        self.assertEqual(len(self.gmail_tools), 11, f"Expected 11 Gmail tools, found {len(self.gmail_tools)}")

    def test_calendar_tools_count_and_names(self):
        expected_calendar = {
            "get_calendar_list",
            "list_calendar_events",
            "create_calendar_event",
            "update_calendar_event",
            "get_calendar_event",
            "delete_calendar_event",
            "search_calendar_events"
        }
        for tool_name in expected_calendar:
            self.assertIn(tool_name, self.calendar_tools, f"Missing Calendar tool: {tool_name}")
        self.assertEqual(len(self.calendar_tools), 7, f"Expected 7 Calendar tools, found {len(self.calendar_tools)}")

    def test_drive_tools_count_and_names(self):
        expected_drive = {
            # Drive tools
            "google_drive_search",
            "google_drive_read_file",
            "google_drive_create_file",
            "google_drive_upload_file",
            "google_drive_delete_file",
            "google_drive_move_file",
            "google_drive_copy_file",
            "google_drive_rename_file",
            "google_drive_get_file_info",
            "google_drive_list_folder_contents",
            # Docs tools
            "list_google_docs",
            "read_google_doc",
            "create_google_doc",
            "update_google_doc",
            "search_google_docs",
            "delete_google_doc",
            "get_google_doc_info"
        }
        for tool_name in expected_drive:
            self.assertIn(tool_name, self.drive_tools, f"Missing Drive/Docs tool: {tool_name}")
        self.assertEqual(len(self.drive_tools), 17, f"Expected 17 Drive tools, found {len(self.drive_tools)}")

    def test_notion_tools_count_and_names(self):
        expected_notion = {
            "get_notion_databases",
            "get_notion_data",
            "get_notion_page_data",
            "search_notion_pages",
            "update_notion_page",
            "append_notion_page_content",
            "get_notion_comments",
            "create_notion_comment",
            "archive_notion_page",
            "get_notion_users",
            "create_notion_database",
            "create_notion_page_in_database",
            "add_notion_database_property",
        }
        for tool_name in expected_notion:
            self.assertIn(tool_name, self.notion_tools, f"Missing Notion tool: {tool_name}")
        self.assertEqual(len(self.notion_tools), 13, f"Expected 13 Notion tools, found {len(self.notion_tools)}")


class TestCodebasePortability(unittest.TestCase):
    """Verify no hardcoded paths exist in functional code and dependencies are clean"""

    def test_no_hardcoded_paths_in_connectors_and_shared(self):
        forbidden_strings = ["D:/PersonalWorker/python_Files", "D:\\PersonalWorker\\python_Files"]
        for sub in ["connectors", "shared"]:
            target_dir = os.path.join(BASE_DIR, sub)
            for root, dirs, files in os.walk(target_dir):
                for file in files:
                    if file.endswith(".py"):
                        full_path = os.path.join(root, file)
                        with open(full_path, "r", encoding="utf-8") as f:
                            content = f.read()
                            for forbidden in forbidden_strings:
                                self.assertNotIn(
                                    forbidden, 
                                    content, 
                                    f"Found hardcoded path '{forbidden}' in {full_path}"
                                )

    def test_no_slack_imports(self):
        forbidden_imports = ["slack_sdk"]
        for sub in ["connectors", "shared"]:
            target_dir = os.path.join(BASE_DIR, sub)
            for root, dirs, files in os.walk(target_dir):
                for file in files:
                    if file.endswith(".py"):
                        full_path = os.path.join(root, file)
                        with open(full_path, "r", encoding="utf-8") as f:
                            content = f.read()
                            for bad_imp in forbidden_imports:
                                self.assertNotIn(
                                    f"import {bad_imp}", 
                                    content, 
                                    f"Forbidden import '{bad_imp}' found in {full_path}"
                                )


class TestGoogleClientAuthentication(unittest.TestCase):
    """Test loading GoogleClient, credential verification, and live API smoke calls"""

    def test_credentials_files_exist(self):
        self.assertTrue(os.path.exists(CREDS_FILE), f"credentials.json should exist at {CREDS_FILE}")
        self.assertTrue(os.path.exists(TOKEN_FILE), f"google_token.json should exist at {TOKEN_FILE}")

    def test_google_client_and_live_smoke_calls(self):
        client = _get_google_client()
        self.assertIsNotNone(client, "GoogleClient failed to initialize from token or environment")
        
        # Auto-refresh if needed
        client.refresh_token_if_needed()
        self.assertTrue(client.credentials.valid, "Credentials must be valid (or successfully refreshed)")

        # Live Smoke Test: Gmail
        try:
            gmail_labels = client.gmail.users().labels().list(userId="me").execute()
            labels_count = len(gmail_labels.get("labels", []))
            self.assertGreaterEqual(labels_count, 0)
            print(f"Gmail Live Test Passed: {labels_count} labels accessible.")
        except Exception as e:
            self.fail(f"Gmail live test failed: {e}")

        # Live Smoke Test: Calendar
        try:
            cals = client.calendar.calendarList().list().execute()
            cals_count = len(cals.get("items", []))
            self.assertGreaterEqual(cals_count, 0)
            print(f"Calendar Live Test Passed: {cals_count} calendars accessible.")
        except Exception as e:
            self.fail(f"Calendar live test failed: {e}")

        # Live Smoke Test: Drive
        try:
            drive_files = client.drive.files().list(pageSize=5).execute()
            files_count = len(drive_files.get("files", []))
            self.assertGreaterEqual(files_count, 0)
            print(f"Drive Live Test Passed: {files_count} files retrieved.")
        except Exception as e:
            self.fail(f"Drive live test failed: {e}")


if __name__ == "__main__":
    unittest.main()
