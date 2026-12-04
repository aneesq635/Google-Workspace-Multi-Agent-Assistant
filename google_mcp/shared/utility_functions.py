import os
import sys
import base64
import email
import requests
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional
from io import BytesIO, StringIO
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.base import MIMEBase
from email import encoders
import json


def _read_email_by_id(gmail_client, message_id: str) -> Dict[str, Any]:
    """Helper function to read a specific email by ID"""
    try:
        message = gmail_client.gmail.users().messages().get(
            userId='me',
            id=message_id,
            format='full'
        ).execute()
        
        payload = message['payload']
        headers = payload.get('headers', [])
        
        subject = next((h['value'] for h in headers if h['name'] == 'Subject'), 'No Subject')
        from_email = next((h['value'] for h in headers if h['name'] == 'From'), 'Unknown')
        to_email = next((h['value'] for h in headers if h['name'] == 'To'), 'Unknown')
        date = next((h['value'] for h in headers if h['name'] == 'Date'), 'Unknown')
        
        body = ""
        html_body = ""
        
        def extract_body(payload_part):
            nonlocal body, html_body
            
            if payload_part.get('body', {}).get('data'):
                data = payload_part['body']['data']
                decoded = base64.urlsafe_b64decode(data).decode('utf-8', errors='replace')
                
                mime_type = payload_part.get('mimeType', '')
                if mime_type == 'text/plain':
                    body = decoded
                elif mime_type == 'text/html':
                    html_body = decoded
            
            if payload_part.get('parts'):
                for part in payload_part['parts']:
                    extract_body(part)
        
        extract_body(payload)
        
        return {
            "success": True,
            "data": {
                "id": message_id,
                "thread_id": message.get('threadId'),
                "subject": subject,
                "from": from_email,
                "to": to_email,
                "date": date,
                "body": body,
                "html_body": html_body,
                "labels": message.get('labelIds', []),
                "snippet": message.get('snippet', '')
            }
        }
    except Exception as e:
        return {"success": False, "error": str(e)}


def _find_calendar_by_name(calendar_client, calendar_name_or_id: str) -> str:
    """Find calendar ID by name or return the ID if already provided"""
    try:
        if calendar_name_or_id.lower() == 'primary':
            return 'primary'
        
        try:
            calendar_client.calendar.calendars().get(calendarId=calendar_name_or_id).execute()
            return calendar_name_or_id
        except:
            pass
        
        calendar_list = calendar_client.calendar.calendarList().list().execute()
        calendars = calendar_list.get('items', [])
        
        for calendar in calendars:
            calendar_summary = calendar.get('summary', '').lower()
            if calendar_summary == calendar_name_or_id.lower():
                return calendar['id']
        
        for calendar in calendars:
            calendar_summary = calendar.get('summary', '').lower()
            if calendar_name_or_id.lower() in calendar_summary:
                return calendar['id']
        
        return calendar_name_or_id
    except Exception:
        return calendar_name_or_id


def _find_event_by_name(calendar_client, calendar_id: str, event_name_or_id: str) -> str:
    """Find event ID by name/summary or return the ID if already provided"""
    try:
        try:
            calendar_client.calendar.events().get(
                calendarId=calendar_id,
                eventId=event_name_or_id
            ).execute()
            return event_name_or_id
        except:
            pass
        
        time_min = (datetime.utcnow() - timedelta(days=30)).isoformat() + 'Z'
        time_max = (datetime.utcnow() + timedelta(days=30)).isoformat() + 'Z'
        
        events_result = calendar_client.calendar.events().list(
            calendarId=calendar_id,
            timeMin=time_min,
            timeMax=time_max,
            maxResults=2500,
            singleEvents=True,
            orderBy='startTime'
        ).execute()
        
        events = events_result.get('items', [])
        
        for event in events:
            event_summary = event.get('summary', '').lower()
            if event_summary == event_name_or_id.lower():
                return event['id']
        
        for event in events:
            event_summary = event.get('summary', '').lower()
            if event_name_or_id.lower() in event_summary:
                return event['id']
        
        return event_name_or_id
    except Exception:
        return event_name_or_id


def _resolve_document_id(google_client, document_identifier: str) -> Dict[str, Any]:
    """Resolve a document identifier (name or ID) to get actual document ID and metadata."""
    try:
        if document_identifier.replace('-', '').replace('_', '').isalnum() and len(document_identifier) >= 20:
            try:
                file_metadata = google_client.drive.files().get(
                    fileId=document_identifier,
                    fields="id, name, mimeType, trashed"
                ).execute()
                
                if (file_metadata.get('mimeType') == 'application/vnd.google-apps.document' and 
                    not file_metadata.get('trashed', False)):
                    return {
                        "success": True,
                        "document_id": document_identifier,
                        "found_name": file_metadata.get('name'),
                        "found_by": "id"
                    }
                else:
                    return {
                        "success": False,
                        "error": f"Document with ID '{document_identifier}' is not a valid Google Doc or is trashed"
                    }
            except Exception:
                pass
        
        search_query = f"mimeType='application/vnd.google-apps.document' and trashed=false and name='{document_identifier}'"
        results = google_client.drive.files().list(
            q=search_query,
            pageSize=10,
            fields="files(id, name)"
        ).execute()
        files = results.get('files', [])
        
        if not files:
            search_query = f"mimeType='application/vnd.google-apps.document' and trashed=false and name contains '{document_identifier}'"
            results = google_client.drive.files().list(
                q=search_query,
                pageSize=10,
                fields="files(id, name)"
            ).execute()
            files = results.get('files', [])
        
        if not files:
            return {
                "success": False,
                "error": f"No document found with name: '{document_identifier}'"
            }
        
        if len(files) > 1:
            doc_options = [{"id": doc["id"], "name": doc["name"]} for doc in files]
            return {
                "success": False, 
                "error": f"Multiple documents found with name '{document_identifier}'. Please use document ID instead.",
                "options": doc_options
            }
        
        return {
            "success": True,
            "document_id": files[0]['id'],
            "found_name": files[0]['name'],
            "found_by": "name"
        }
    except Exception as e:
        return {
            "success": False,
            "error": f"Error resolving document identifier: {str(e)}"
        }


def _resolve_file_id(google_client, file_identifier: str) -> Dict[str, Any]:
    """Resolve file identifier (name or ID) to actual file ID."""
    try:
        if len(file_identifier) > 20 and '/' not in file_identifier and ' ' not in file_identifier:
            try:
                file_metadata = google_client.drive.files().get(
                    fileId=file_identifier,
                    fields="id, name"
                ).execute()
                return {
                    "success": True,
                    "file_id": file_identifier,
                    "found_name": file_metadata.get("name"),
                    "found_by": "id"
                }
            except:
                pass
        
        search_query = f"name='{file_identifier}' and trashed=false"
        results = google_client.drive.files().list(
            q=search_query,
            fields="files(id, name)",
            pageSize=10
        ).execute()
        files = results.get('files', [])
        
        if not files:
            search_query = f"name contains '{file_identifier}' and trashed=false"
            results = google_client.drive.files().list(
                q=search_query,
                fields="files(id, name)",
                pageSize=10
            ).execute()
            files = results.get('files', [])
        
        if not files:
            return {
                "success": False,
                "error": f"No file found with identifier: {file_identifier}"
            }
        
        file = files[0]
        found_by = "exact_name" if file['name'] == file_identifier else "partial_name"
        return {
            "success": True,
            "file_id": file['id'],
            "found_name": file['name'],
            "found_by": found_by
        }
    except Exception as e:
        return {
            "success": False,
            "error": f"Error resolving file identifier: {str(e)}"
        }


def _detect_best_export_format(mime_type: str, file_extension: str) -> str:
    """Detect the best export format based on file type."""
    if mime_type == "application/vnd.google-apps.document":
        return "text"
    elif mime_type == "application/vnd.google-apps.spreadsheet":
        return "csv"
    elif mime_type == "application/vnd.google-apps.presentation":
        return "text"
    elif mime_type.startswith('text/') or mime_type in ['application/json', 'application/xml']:
        return "text"
    elif mime_type in [
        'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
        'application/msword',
        'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
        'application/vnd.ms-excel',
        'application/pdf'
    ]:
        return "text"
    elif mime_type.startswith('image/') or mime_type.startswith('audio/') or mime_type.startswith('video/'):
        return "base64"
    else:
        return "base64"


def _process_file_content(google_client, file_id: str, mime_type: str, file_name: str, export_format: str, file_extension: str) -> Dict[str, Any]:
    """Process file content based on type and requested format."""
    google_apps_exports = {
        "application/vnd.google-apps.document": {
            "text": "text/plain",
            "html": "text/html",
            "pdf": "application/pdf",
            "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "odt": "application/vnd.oasis.opendocument.text"
        },
        "application/vnd.google-apps.spreadsheet": {
            "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            "csv": "text/csv",
            "pdf": "application/pdf",
            "text": "text/csv"
        },
        "application/vnd.google-apps.presentation": {
            "pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
            "pdf": "application/pdf",
            "text": "text/plain",
            "txt": "text/plain"
        }
    }
    
    if mime_type in google_apps_exports:
        return _export_google_apps_file(google_client, file_id, mime_type, export_format, google_apps_exports)
    else:
        return _process_regular_file(google_client, file_id, mime_type, file_name, export_format, file_extension)


def _export_google_apps_file(google_client, file_id: str, mime_type: str, export_format: str, google_apps_exports: dict) -> Dict[str, Any]:
    """Export Google Apps files (Docs, Sheets, Slides)."""
    export_formats = google_apps_exports[mime_type]
    if export_format not in export_formats:
        export_format = list(export_formats.keys())[0]
    
    exported_mime_type = export_formats[export_format]
    
    export_request = google_client.drive.files().export_media(
        fileId=file_id,
        mimeType=exported_mime_type
    )
    content_bytes = export_request.execute()
    
    if exported_mime_type.startswith('text/') or export_format == "text":
        return {
            "content": content_bytes.decode('utf-8', errors='replace'),
            "exported_mime_type": exported_mime_type,
            "is_base64": False,
            "processing_info": f"Exported as {export_format}"
        }
    else:
        return {
            "content": base64.b64encode(content_bytes).decode('utf-8'),
            "exported_mime_type": exported_mime_type,
            "is_base64": True,
            "processing_info": f"Exported as {export_format} (base64 encoded)"
        }


def _process_regular_file(google_client, file_id: str, mime_type: str, file_name: str, export_format: str, file_extension: str) -> Dict[str, Any]:
    """Process regular files (non-Google Apps files)."""
    download_request = google_client.drive.files().get_media(fileId=file_id)
    content_bytes = download_request.execute()
    
    if export_format == "base64":
        return {
            "content": base64.b64encode(content_bytes).decode('utf-8'),
            "exported_mime_type": mime_type,
            "is_base64": True,
            "processing_info": "Raw file content (base64 encoded)"
        }
    
    if export_format == "text":
        return _extract_text_content(content_bytes, mime_type, file_extension, file_name)
    
    if mime_type.startswith('text/') or mime_type in ['application/json', 'application/xml']:
        try:
            return {
                "content": content_bytes.decode('utf-8'),
                "exported_mime_type": mime_type,
                "is_base64": False,
                "processing_info": "Direct text content"
            }
        except UnicodeDecodeError:
            pass
    
    return {
        "content": base64.b64encode(content_bytes).decode('utf-8'),
        "exported_mime_type": mime_type,
        "is_base64": True,
        "processing_info": "Unable to extract text, returning as base64"
    }


def _extract_text_content(content_bytes: bytes, mime_type: str, file_extension: str, file_name: str) -> Dict[str, Any]:
    """Extract text content from various file types."""
    processing_info = ""
    try:
        # PDF
        if mime_type == 'application/pdf' or file_extension == 'pdf':
            try:
                import PyPDF2
                pdf_reader = PyPDF2.PdfReader(BytesIO(content_bytes))
                text_content = "".join(page.extract_text() or "" for page in pdf_reader.pages)
                return {
                    "content": text_content.strip(),
                    "exported_mime_type": "text/plain",
                    "is_base64": False,
                    "processing_info": f"Text extracted from PDF ({len(pdf_reader.pages)} pages)"
                }
            except Exception as e:
                processing_info = f"PDF text extraction failed: {str(e)}"
        
        # Word (.docx)
        elif mime_type == 'application/vnd.openxmlformats-officedocument.wordprocessingml.document' or file_extension == 'docx':
            try:
                import docx
                doc = docx.Document(BytesIO(content_bytes))
                text_content = "\n".join(paragraph.text for paragraph in doc.paragraphs)
                return {
                    "content": text_content.strip(),
                    "exported_mime_type": "text/plain",
                    "is_base64": False,
                    "processing_info": f"Text extracted from DOCX ({len(doc.paragraphs)} paragraphs)"
                }
            except Exception as e:
                processing_info = f"DOCX text extraction failed: {str(e)}"
        
        # Excel (.xlsx)
        elif mime_type == 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet' or file_extension == 'xlsx':
            try:
                import openpyxl
                workbook = openpyxl.load_workbook(BytesIO(content_bytes))
                text_content = ""
                for sheet_name in workbook.sheetnames:
                    sheet = workbook[sheet_name]
                    text_content += f"=== Sheet: {sheet_name} ===\n"
                    for row in sheet.iter_rows(values_only=True):
                        row_text = "\t".join([str(cell) if cell is not None else "" for cell in row])
                        if row_text.strip():
                            text_content += row_text + "\n"
                    text_content += "\n"
                return {
                    "content": text_content.strip(),
                    "exported_mime_type": "text/plain",
                    "is_base64": False,
                    "processing_info": f"Text extracted from XLSX ({len(workbook.sheetnames)} sheets)"
                }
            except Exception as e:
                processing_info = f"XLSX text extraction failed: {str(e)}"
        
        # CSV
        elif mime_type == 'text/csv' or file_extension == 'csv':
            try:
                import csv
                content_text = content_bytes.decode('utf-8', errors='replace')
                csv_reader = csv.reader(StringIO(content_text))
                text_content = "\n".join("\t".join(row) for row in csv_reader)
                return {
                    "content": text_content.strip(),
                    "exported_mime_type": "text/plain",
                    "is_base64": False,
                    "processing_info": "CSV content converted to text"
                }
            except Exception as e:
                processing_info = f"CSV processing failed: {str(e)}"
        
        # Plain text / JSON / XML
        elif mime_type.startswith('text/') or mime_type in ['application/json', 'application/xml']:
            try:
                return {
                    "content": content_bytes.decode('utf-8'),
                    "exported_mime_type": mime_type,
                    "is_base64": False,
                    "processing_info": "Direct text content"
                }
            except UnicodeDecodeError as e:
                processing_info = f"Text decoding failed: {str(e)}"
    except Exception as e:
        processing_info = f"Text extraction error: {str(e)}"
    
    return {
        "content": base64.b64encode(content_bytes).decode('utf-8'),
        "exported_mime_type": mime_type,
        "is_base64": True,
        "processing_info": f"Text extraction failed ({processing_info}), returning base64"
    }


def _create_from_template(google_client, template_file_id: str, name: str, parent_id: str = None, content: str = "") -> Dict[str, Any]:
    """Create a file by copying from a template."""
    try:
        copy_metadata = {"name": name}
        if parent_id:
            copy_metadata["parents"] = [parent_id]
        
        copied_file = google_client.drive.files().copy(
            fileId=template_file_id,
            body=copy_metadata,
            fields="id, name, webViewLink, createdTime, mimeType"
        ).execute()
        
        if content and copied_file.get("mimeType") == "application/vnd.google-apps.document":
            _add_content_to_google_doc(google_client, copied_file.get("id"), content)
        
        return {
            "success": True,
            "file": {
                "id": copied_file.get("id"),
                "name": copied_file.get("name"),
                "type": "template_copy",
                "mime_type": copied_file.get("mimeType"),
                "web_view_link": copied_file.get("webViewLink"),
                "created_time": copied_file.get("createdTime"),
                "parent_folder": "Specified folder" if parent_id else "Root",
                "creation_method": "Copied from template",
                "template_id": template_file_id,
                "has_initial_content": bool(content)
            }
        }
    except Exception as e:
        return {"success": False, "error": f"Template copy failed: {str(e)}"}


def _add_content_to_google_doc(google_client, document_id: str, content: str):
    """Add content to a Google Doc."""
    try:
        requests_body = [{
            'insertText': {
                'location': {'index': 1},
                'text': content
            }
        }]
        google_client.docs.documents().batchUpdate(
            documentId=document_id,
            body={'requests': requests_body}
        ).execute()
    except Exception as e:
        print(f"Warning: Could not add content to Google Doc: {e}")


def _get_default_content(file_type: str, name: str) -> str:
    """Get default content for different file types."""
    default_contents = {
        "html": f"<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n  <meta charset=\"UTF-8\">\n  <title>{name}</title>\n</head>\n<body>\n  <h1>Welcome to {name}</h1>\n</body>\n</html>",
        "css": f"/* {name} */\nbody {{\n  font-family: Arial, sans-serif;\n  margin: 0;\n  padding: 20px;\n}}",
        "javascript": f"// {name}\nconsole.log('Hello from {name}');",
        "python": f"#!/usr/bin/env python3\n# {name}\n\ndef main():\n    print(\"Hello from {name}\")\n\nif __name__ == \"__main__\":\n    main()",
        "json": "{\"name\": \"example\", \"version\": \"1.0.0\"}",
        "csv": "Name,Value,Description\nExample,100,Sample data",
        "markdown": f"# {name}\n\nThis is a new Markdown file.\n"
    }
    return default_contents.get(file_type, f"# {name}\n\nThis is a new {file_type} file.")


def extract_title_from_properties(properties: Dict) -> str:
    """Extract title from page properties"""
    for prop_name, prop_data in properties.items():
        if prop_data.get("type") == "title":
            title_array = prop_data.get("title", [])
            if title_array:
                return title_array[0].get("plain_text", "Untitled")
    return "Untitled"


def extract_text_from_blocks(blocks: List) -> str:
    """Extract plain text from Notion blocks"""
    formatted_lines = []

    for block in blocks:
        block_type = block.get("type")
        block_data = block.get(block_type, {})

        text_elements = block_data.get("rich_text") or block_data.get("text") or []
        text = "".join([t.get("plain_text", "") for t in text_elements])

        if block_type == "heading_1":
            line = f"# {text}"
        elif block_type == "heading_2":
            line = f"## {text}"
        elif block_type == "heading_3":
            line = f"### {text}"
        elif block_type == "paragraph":
            line = text
        elif block_type == "bulleted_list_item":
            line = f"- {text}"
        elif block_type == "numbered_list_item":
            line = f"1. {text}"
        elif block_type == "quote":
            line = f"> {text}"
        elif block_type == "to_do":
            checked = "☑" if block_data.get("checked", False) else "☐"
            line = f"{checked} {text}"
        elif block_type == "code":
            language = block_data.get("language", "")
            line = f"```{language}\n{text}\n```"
        elif block_type == "divider":
            line = "---"
        else:
            continue

        if line:
            formatted_lines.append(line)

    return "\n\n".join(formatted_lines)


def format_properties(properties: Dict) -> Dict:
    """Format properties for better readability"""
    formatted = {}

    for prop_name, prop_data in properties.items():
        prop_type = prop_data.get("type")

        if prop_type == "title":
            formatted[prop_name] = extract_title_from_properties({prop_name: prop_data})
        elif prop_type == "rich_text":
            rich_text = prop_data.get("rich_text", [])
            formatted[prop_name] = "".join([t.get("plain_text", "") for t in rich_text])
        elif prop_type == "select":
            select_data = prop_data.get("select")
            formatted[prop_name] = select_data.get("name") if select_data else None
        elif prop_type == "multi_select":
            multi_select = prop_data.get("multi_select", [])
            formatted[prop_name] = [item.get("name") for item in multi_select]
        elif prop_type == "date":
            date_data = prop_data.get("date")
            formatted[prop_name] = date_data.get("start") if date_data else None
        elif prop_type == "checkbox":
            formatted[prop_name] = prop_data.get("checkbox", False)
        elif prop_type == "number":
            formatted[prop_name] = prop_data.get("number")
        elif prop_type == "url":
            formatted[prop_name] = prop_data.get("url")
        elif prop_type == "email":
            formatted[prop_name] = prop_data.get("email")
        elif prop_type == "phone_number":
            formatted[prop_name] = prop_data.get("phone_number")
        else:
            formatted[prop_name] = prop_data

    return formatted


def is_notion_id(identifier: str) -> bool:
    """Check if string looks like a Notion ID (UUID format)"""
    if not identifier:
        return False
    clean_id = identifier.replace("-", "")
    return len(clean_id) == 32 and all(c in "0123456789abcdefABCDEF" for c in clean_id)


def resolve_page_id(page_identifier: str, headers: dict) -> Dict[str, Any]:
    """Resolve page name to ID, or validate existing ID"""
    if is_notion_id(page_identifier):
        try:
            url = f"https://api.notion.com/v1/pages/{page_identifier}"
            response = requests.get(url, headers=headers)
            if response.status_code == 200:
                return {"success": True, "id": page_identifier, "data": response.json()}
            return {"success": False, "error": f"Page with ID '{page_identifier}' not found"}
        except Exception as e:
            return {"success": False, "error": f"Error validating page ID: {str(e)}"}
    else:
        try:
            search_url = "https://api.notion.com/v1/search"
            payload = {
                "query": page_identifier,
                "filter": {"value": "page", "property": "object"},
            }
            response = requests.post(search_url, headers=headers, json=payload)
            response.raise_for_status()
            results = response.json().get("results", [])

            for page in results:
                page_title = extract_title_from_properties(page.get("properties", {}))
                if page_title.lower() == page_identifier.lower():
                    return {"success": True, "id": page["id"], "data": page}

            suggestions = [extract_title_from_properties(p.get("properties", {})) for p in results[:5]]
            return {
                "success": False,
                "error": f"No page found with name '{page_identifier}'. Similar pages: {', '.join(suggestions)}",
            }
        except Exception as e:
            return {"success": False, "error": f"Error searching for page: {str(e)}"}


def resolve_database_id(db_identifier: str, headers: dict) -> Dict[str, Any]:
    """Resolve database name to ID, or validate existing ID"""
    if is_notion_id(db_identifier):
        try:
            url = f"https://api.notion.com/v1/databases/{db_identifier}"
            response = requests.get(url, headers=headers)
            if response.status_code == 200:
                return {"success": True, "id": db_identifier, "data": response.json()}
            return {"success": False, "error": f"Database with ID '{db_identifier}' not found"}
        except Exception as e:
            return {"success": False, "error": f"Error validating database ID: {str(e)}"}
    else:
        try:
            search_url = "https://api.notion.com/v1/search"
            payload = {
                "query": db_identifier,
                "filter": {"value": "database", "property": "object"},
            }
            response = requests.post(search_url, headers=headers, json=payload)
            response.raise_for_status()
            results = response.json().get("results", [])

            for db in results:
                db_title = db.get("title", [{}])[0].get("plain_text", "Untitled") if db.get("title") else "Untitled"
                if db_title.lower() == db_identifier.lower():
                    return {"success": True, "id": db["id"], "data": db}

            suggestions = []
            for db in results[:5]:
                title = db.get("title", [{}])[0].get("plain_text", "Untitled") if db.get("title") else "Untitled"
                suggestions.append(title)
            return {
                "success": False,
                "error": f"No database found with name '{db_identifier}'. Similar databases: {', '.join(suggestions)}",
            }
        except Exception as e:
            return {"success": False, "error": f"Error searching for database: {str(e)}"}


def format_property_for_update(prop_name: str, prop_value: Any, db_properties: Dict) -> Optional[Dict]:
    """Format a property value based on its type in the database"""
    if prop_name not in db_properties:
        print(f"Property '{prop_name}' not found in database schema", file=sys.stderr)
        return None

    prop_type = db_properties[prop_name].get("type")
    print(f"Formatting {prop_name} ({prop_type}) with value: {prop_value}", file=sys.stderr)

    if prop_type == "status":
        if isinstance(prop_value, dict) and "name" in prop_value:
            return {"status": prop_value}
        return {"status": {"name": str(prop_value)}}
    elif prop_type == "select":
        return {"select": {"name": str(prop_value)} if prop_value else None}
    elif prop_type == "multi_select":
        if isinstance(prop_value, list):
            return {"multi_select": [{"name": str(val)} for val in prop_value]}
        return {"multi_select": [{"name": str(prop_value)}]}
    elif prop_type == "checkbox":
        return {"checkbox": bool(prop_value)}
    elif prop_type == "number":
        return {"number": float(prop_value) if prop_value is not None else None}
    elif prop_type == "rich_text":
        return {"rich_text": [{"text": {"content": str(prop_value)}}]}
    elif prop_type == "date":
        if isinstance(prop_value, dict):
            return {"date": prop_value}
        return {"date": {"start": prop_value} if prop_value else None}
    elif prop_type == "url":
        return {"url": str(prop_value) if prop_value else None}
    elif prop_type == "email":
        return {"email": str(prop_value) if prop_value else None}
    elif prop_type == "phone_number":
        return {"phone_number": str(prop_value) if prop_value else None}
    else:
        return None


def guess_property_format(prop_value: Any) -> Dict:
    """Guess the property format when we can't determine the type"""
    if isinstance(prop_value, bool):
        return {"checkbox": prop_value}
    elif isinstance(prop_value, (int, float)):
        return {"number": prop_value}
    elif isinstance(prop_value, str):
        return {"rich_text": [{"text": {"content": prop_value}}]}
    elif isinstance(prop_value, list):
        return {"multi_select": [{"name": str(val)} for val in prop_value]}
    else:
        return {"rich_text": [{"text": {"content": str(prop_value)}}]}


def transform_openai_to_notion_blocks(openai_content: str) -> List[Dict[str, Any]]:
    """Transform OpenAI realtime API content format to Notion blocks format"""
    try:
        content_data = json.loads(openai_content)
        notion_blocks = []

        for block in content_data:
            if block.get("type") == "paragraph":
                rich_text = []

                for text_item in block.get("text", []):
                    if text_item.get("type") == "text":
                        rich_text.append({
                            "type": "text",
                            "text": {
                                "content": text_item.get("content", "")
                            }
                        })

                notion_block = {
                    "type": "paragraph",
                    "paragraph": {
                        "rich_text": rich_text
                    }
                }
                notion_blocks.append(notion_block)

        return notion_blocks

    except json.JSONDecodeError as e:
        print(f"Error parsing OpenAI content: {e}", file=sys.stderr)
        return []
    except Exception as e:
        print(f"Error transforming content: {e}", file=sys.stderr)
        return []
