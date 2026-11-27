import os
import sys
import json
from typing import Optional
from dotenv import load_dotenv
from googleapiclient.discovery import build
from google.oauth2.credentials import Credentials as GoogleCredentials
from google.auth.transport.requests import Request

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
load_dotenv(os.path.join(BASE_DIR, ".env"))

TOKEN_FILE = os.getenv("GOOGLE_TOKEN_FILE", os.path.join(BASE_DIR, "google_token.json"))
CREDS_FILE = os.getenv("GOOGLE_CREDS_FILE", os.path.join(BASE_DIR, "credentials.json"))

GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID")
GOOGLE_CLIENT_SECRET = os.getenv("GOOGLE_CLIENT_SECRET")

GLOBAL_CONFIG = {
    "GOOGLE_ACCESS_TOKEN": os.getenv("GOOGLE_ACCESS_TOKEN"),
    "GOOGLE_REFRESH_TOKEN": os.getenv("GOOGLE_REFRESH_TOKEN")
}

SCOPES = [
    'https://www.googleapis.com/auth/gmail.readonly',
    'https://www.googleapis.com/auth/gmail.send',
    'https://www.googleapis.com/auth/gmail.modify',
    'https://www.googleapis.com/auth/gmail.labels',
    'https://www.googleapis.com/auth/calendar.readonly',
    'https://www.googleapis.com/auth/calendar.events',
    'https://www.googleapis.com/auth/calendar',
    'https://www.googleapis.com/auth/documents',
    'https://www.googleapis.com/auth/drive',
    'https://www.googleapis.com/auth/drive.file'
]

class GoogleClient:
    def __init__(self, credentials: Optional[GoogleCredentials] = None, access_token: Optional[str] = None, refresh_token: Optional[str] = None):
        """Initialize GoogleClient with OAuth2 credentials for Gmail, Calendar, Docs, and Drive"""
        if credentials:
            self.credentials = credentials
        else:
            self.credentials = GoogleCredentials(
                token=access_token,
                refresh_token=refresh_token,
                token_uri="https://oauth2.googleapis.com/token",
                client_id=GOOGLE_CLIENT_ID,
                client_secret=GOOGLE_CLIENT_SECRET,
                scopes=SCOPES
            )
        
        self._gmail_service = None
        self._calendar_service = None
        self._docs_service = None
        self._drive_service = None

    def refresh_token_if_needed(self) -> Optional[str]:
        """Refresh the access token if expired and save updated token to TOKEN_FILE"""
        if self.credentials and self.credentials.expired and self.credentials.refresh_token:
            try:
                self.credentials.refresh(Request())
                if os.path.exists(TOKEN_FILE):
                    try:
                        with open(TOKEN_FILE, "w", encoding="utf-8") as f:
                            f.write(self.credentials.to_json())
                    except Exception as err:
                        print(f"Warning: Could not save refreshed token to {TOKEN_FILE}: {err}")
            except Exception as e:
                print(f"Token refresh failed: {e}")
        return getattr(self.credentials, "token", None)

    @property
    def gmail(self):
        """Get or lazily build Gmail service"""
        if self._gmail_service is None:
            self.refresh_token_if_needed()
            self._gmail_service = build('gmail', 'v1', credentials=self.credentials)
        return self._gmail_service

    @property
    def calendar(self):
        """Get or lazily build Calendar service"""
        if self._calendar_service is None:
            self.refresh_token_if_needed()
            self._calendar_service = build('calendar', 'v3', credentials=self.credentials)
        return self._calendar_service

    @property
    def docs(self):
        """Get or lazily build Google Docs service"""
        if self._docs_service is None:
            self.refresh_token_if_needed()
            self._docs_service = build('docs', 'v1', credentials=self.credentials)
        return self._docs_service

    @property
    def drive(self):
        """Get or lazily build Google Drive service"""
        if self._drive_service is None:
            self.refresh_token_if_needed()
            self._drive_service = build('drive', 'v3', credentials=self.credentials)
        return self._drive_service


def _get_google_client() -> Optional[GoogleClient]:
    """Load token from TOKEN_FILE (with auto-refresh) or fallback to env vars"""
    if os.path.exists(TOKEN_FILE):
        try:
            creds = GoogleCredentials.from_authorized_user_file(TOKEN_FILE)
            if creds.expired and creds.refresh_token:
                try:
                    creds.refresh(Request())
                    with open(TOKEN_FILE, "w", encoding="utf-8") as f:
                        f.write(creds.to_json())
                except Exception as ref_err:
                    print(f"Token refresh error in _get_google_client: {ref_err}")
            return GoogleClient(credentials=creds)
        except Exception as e:
            print(f"Failed to load credentials from {TOKEN_FILE}: {e}")

    # Fallback to env vars
    access_token = GLOBAL_CONFIG.get("GOOGLE_ACCESS_TOKEN") or os.getenv("GOOGLE_ACCESS_TOKEN")
    refresh_token = GLOBAL_CONFIG.get("GOOGLE_REFRESH_TOKEN") or os.getenv("GOOGLE_REFRESH_TOKEN")

    if not access_token:
        return None

    try:
        return GoogleClient(access_token=access_token, refresh_token=refresh_token)
    except Exception as e:
        print(f"Failed to initialize Google client from env vars: {e}")
        return None
