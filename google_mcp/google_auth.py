import os
import json
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials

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

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
CREDS_FILE = os.getenv("GOOGLE_CREDS_FILE", os.path.join(BASE_DIR, "credentials.json"))
TOKEN_FILE = os.getenv("GOOGLE_TOKEN_FILE", os.path.join(BASE_DIR, "google_token.json"))

def authenticate(port: int = 53336):
    """Run OAuth flow via local server and save refreshed token."""
    if not os.path.exists(CREDS_FILE):
        raise FileNotFoundError(f"credentials.json not found at: {CREDS_FILE}")

    flow = InstalledAppFlow.from_client_secrets_file(CREDS_FILE, SCOPES)
    creds = flow.run_local_server(port=port)

    with open(TOKEN_FILE, "w", encoding="utf-8") as f:
        f.write(creds.to_json())

    print("Token saved successfully to:", TOKEN_FILE)
    print("Access Token:", creds.token[:15] + "..." if creds.token else "None")
    print("Refresh Token present:", bool(creds.refresh_token))
    return creds

if __name__ == "__main__":
    authenticate()
