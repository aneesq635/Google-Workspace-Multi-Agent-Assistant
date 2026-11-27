import os
import sys
import json
import base64
from io import BytesIO
from typing import Any, Dict, List, Optional
from fastmcp import FastMCP
from googleapiclient.http import MediaIoBaseUpload

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from shared.google_client import _get_google_client
from shared.utility_functions import (
    _create_from_template,
    _get_default_content,
    _add_content_to_google_doc,
    _resolve_document_id,
    _resolve_file_id,
    _detect_best_export_format,
    _process_file_content
)

mcp = FastMCP('Google Drive Server')

@mcp.tool(name="list_google_docs", description="List all Google Docs in your Drive")
def list_google_docs(max_results: int = 50) -> Dict[str, Any]:
    """List all Google Docs accessible to the user"""
    try:
        google_client = _get_google_client()
        if not google_client:
            return {"success": False, "error": "Google client not available"}
        
        # Query for Google Docs specifically
        query = "mimeType='application/vnd.google-apps.document' and trashed=false"
        
        results = google_client.drive.files().list(
            q=query,
            pageSize=max_results,
            fields="nextPageToken, files(id, name, createdTime, modifiedTime, webViewLink, owners)"
        ).execute()
        
        docs = results.get('files', [])
        
        # Format the response
        doc_list = []
        for doc in docs:
            doc_info = {
                "id": doc.get("id"),
                "name": doc.get("name"),
                "created_time": doc.get("createdTime"),
                "modified_time": doc.get("modifiedTime"),
                "web_link": doc.get("webViewLink"),
                "owners": [owner.get("displayName", "Unknown") for owner in doc.get("owners", [])]
            }
            doc_list.append(doc_info)
        
        return {
            "success": True,
            "count": len(doc_list),
            "documents": doc_list
        }
        
    except Exception as e:
        return {"success": False, "error": str(e)}


@mcp.tool(name="read_google_doc", description="Read the content of a specific Google Doc by name or ID")
def read_google_doc(document_identifier: str) -> Dict[str, Any]:
    """Read the full content of a Google Doc by its ID or name"""
    try:
        google_client = _get_google_client()
        if not google_client:
            return {"success": False, "error": "Google client not available"}
        
        # Resolve document identifier to ID
        resolution = _resolve_document_id(google_client, document_identifier)
        if not resolution["success"]:
            return resolution
        
        document_id = resolution["document_id"]
        found_name = resolution["found_name"]
        found_by = resolution["found_by"]
        
        # Get the document
        document = google_client.docs.documents().get(documentId=document_id).execute()
        
        # Extract text content
        def extract_text_from_element(element):
            """Recursively extract text from document elements"""
            text = ""
            if 'paragraph' in element:
                paragraph = element['paragraph']
                for text_run in paragraph.get('elements', []):
                    if 'textRun' in text_run:
                        text += text_run['textRun']['content']
            elif 'table' in element:
                table = element['table']
                for row in table.get('tableRows', []):
                    for cell in row.get('tableCells', []):
                        for cell_element in cell.get('content', []):
                            text += extract_text_from_element(cell_element)
            return text
        
        # Extract all text from the document
        full_text = ""
        for element in document.get('body', {}).get('content', []):
            full_text += extract_text_from_element(element)
        
        return {
            "success": True,
            "document": {
                "id": document.get("documentId"),
                "title": document.get("title"),
                "content": full_text.strip(),
                "revision_id": document.get("revisionId"),
                "created_time": document.get("createdTime"),
                "modified_time": document.get("modifiedTime"),
                "found_by": found_by,
                "matched_name": found_name
            }
        }
        
    except Exception as e:
        return {"success": False, "error": str(e)}


@mcp.tool(name="create_google_doc", description="Create a new Google Doc")
def create_google_doc(title: str, content: str = "") -> Dict[str, Any]:
    """Create a new Google Doc with the specified title and optional content"""
    try:
        google_client = _get_google_client()
        if not google_client:
            return {"success": False, "error": "Google client not available"}
        
        # Create the document
        document = {
            'title': title
        }
        
        doc = google_client.docs.documents().create(body=document).execute()
        document_id = doc.get('documentId')
        
        # If content is provided, add it to the document
        if content:
            requests_body = [
                {
                    'insertText': {
                        'location': {
                            'index': 1  # Insert at the beginning of the document
                        },
                        'text': content
                    }
                }
            ]
            
            google_client.docs.documents().batchUpdate(
                documentId=document_id,
                body={'requests': requests_body}
            ).execute()
        
        return {
            "success": True,
            "document": {
                "id": document_id,
                "title": doc.get('title'),
                "web_link": f"https://docs.google.com/document/d/{document_id}/edit"
            }
        }
        
    except Exception as e:
        return {"success": False, "error": str(e)}


@mcp.tool(name="update_google_doc", description="Update the content of an existing Google Doc by name or ID")
def update_google_doc(document_identifier: str, content: str, append: bool = False) -> Dict[str, Any]:
    """Update a Google Doc with new content. If append=True, adds to end; otherwise replaces all content"""
    try:
        google_client = _get_google_client()
        if not google_client:
            return {"success": False, "error": "Google client not available"}
        
        # Resolve document identifier to ID
        resolution = _resolve_document_id(google_client, document_identifier)
        if not resolution["success"]:
            return resolution
        
        document_id = resolution["document_id"]
        found_name = resolution["found_name"]
        found_by = resolution["found_by"]
        
        requests_body = []
        
        if not append:
            # First, get the document to find the end index
            document = google_client.docs.documents().get(documentId=document_id).execute()
            doc_content = document.get('body', {}).get('content', [])
            
            # Find the end index (last element's end index)
            end_index = 1  # Start with 1 (beginning of document)
            for element in doc_content:
                if 'endIndex' in element:
                    end_index = element['endIndex']
            
            # Delete all existing content (except the first character which is protected)
            if end_index > 1:
                requests_body.append({
                    'deleteContentRange': {
                        'range': {
                            'startIndex': 1,
                            'endIndex': end_index - 1
                        }
                    }
                })
            
            # Insert new content at the beginning
            requests_body.append({
                'insertText': {
                    'location': {
                        'index': 1
                    },
                    'text': content
                }
            })
        else:
            # Just append to the end
            requests_body.append({
                'insertText': {
                    'location': {
                        'index': 1  # This will be adjusted by the API to the end
                    },
                    'text': content
                }
            })
        
        # Execute the update
        result = google_client.docs.documents().batchUpdate(
            documentId=document_id,
            body={'requests': requests_body}
        ).execute()
        
        return {
            "success": True,
            "document_id": document_id,
            "revision_id": result.get('replies', [{}])[0].get('revisionId'),
            "message": "Document updated successfully",
            "found_by": found_by,
            "matched_name": found_name
        }
        
    except Exception as e:
        return {"success": False, "error": str(e)}


@mcp.tool(name="search_google_docs", description="Search for Google Docs by name or content")
def search_google_docs(query: str, search_content: bool = False, max_results: int = 20) -> Dict[str, Any]:
    """Search for Google Docs by title or optionally by content"""
    try:
        google_client = _get_google_client()
        if not google_client:
            return {"success": False, "error": "Google client not available"}
        
        if search_content:
            # Search within document content using Drive API's fullText search
            search_query = f"mimeType='application/vnd.google-apps.document' and trashed=false and fullText contains '{query}'"
        else:
            # Search by document name/title
            search_query = f"mimeType='application/vnd.google-apps.document' and trashed=false and name contains '{query}'"
        
        results = google_client.drive.files().list(
            q=search_query,
            pageSize=max_results,
            fields="nextPageToken, files(id, name, createdTime, modifiedTime, webViewLink, owners)"
        ).execute()
        
        docs = results.get('files', [])
        
        # Format the response
        doc_list = []
        for doc in docs:
            doc_info = {
                "id": doc.get("id"),
                "name": doc.get("name"),
                "created_time": doc.get("createdTime"),
                "modified_time": doc.get("modifiedTime"),
                "web_link": doc.get("webViewLink"),
                "owners": [owner.get("displayName", "Unknown") for owner in doc.get("owners", [])]
            }
            doc_list.append(doc_info)
        
        return {
            "success": True,
            "query": query,
            "search_type": "content" if search_content else "title",
            "count": len(doc_list),
            "documents": doc_list
        }
        
    except Exception as e:
        return {"success": False, "error": str(e)}


@mcp.tool(name="delete_google_doc", description="Delete a Google Doc (move to trash) by name or ID")
def delete_google_doc(document_identifier: str, permanent: bool = False) -> Dict[str, Any]:
    """Delete a Google Doc by moving it to trash or permanently deleting it"""
    try:
        google_client = _get_google_client()
        if not google_client:
            return {"success": False, "error": "Google client not available"}
        
        # Resolve document identifier to ID
        resolution = _resolve_document_id(google_client, document_identifier)
        if not resolution["success"]:
            return resolution
        
        document_id = resolution["document_id"]
        found_name = resolution["found_name"]
        found_by = resolution["found_by"]
        
        if permanent:
            # Permanently delete the file
            google_client.drive.files().delete(fileId=document_id).execute()
            message = "Document permanently deleted"
        else:
            # Move to trash
            google_client.drive.files().update(
                fileId=document_id,
                body={'trashed': True}
            ).execute()
            message = "Document moved to trash"
        
        return {
            "success": True,
            "document_id": document_id,
            "message": message,
            "found_by": found_by,
            "deleted_document": found_name
        }
        
    except Exception as e:
        return {"success": False, "error": str(e)}


@mcp.tool(name="get_google_doc_info", description="Get detailed information about a specific Google Doc by name or ID")
def get_google_doc_info(document_identifier: str) -> Dict[str, Any]:
    """Get detailed metadata and information about a Google Doc"""
    try:
        google_client = _get_google_client()
        if not google_client:
            return {"success": False, "error": "Google client not available"}
        
        # Resolve document identifier to ID
        resolution = _resolve_document_id(google_client, document_identifier)
        if not resolution["success"]:
            return resolution
        
        document_id = resolution["document_id"]
        found_name = resolution["found_name"]
        found_by = resolution["found_by"]
        
        # Get file metadata from Drive API
        file_metadata = google_client.drive.files().get(
            fileId=document_id,
            fields="id, name, createdTime, modifiedTime, size, webViewLink, webContentLink, owners, lastModifyingUser, shared, permissions"
        ).execute()
        
        # Get document structure from Docs API
        document = google_client.docs.documents().get(documentId=document_id).execute()
        
        # Count words and characters
        def count_content(element):
            text = ""
            if 'paragraph' in element:
                paragraph = element['paragraph']
                for text_run in paragraph.get('elements', []):
                    if 'textRun' in text_run:
                        text += text_run['textRun']['content']
            elif 'table' in element:
                table = element['table']
                for row in table.get('tableRows', []):
                    for cell in row.get('tableCells', []):
                        for cell_element in cell.get('content', []):
                            text += count_content(cell_element)
            return text
        
        full_text = ""
        for element in document.get('body', {}).get('content', []):
            full_text += count_content(element)
        
        word_count = len(full_text.split()) if full_text.strip() else 0
        char_count = len(full_text)
        
        return {
            "success": True,
            "document": {
                "id": document_id,
                "title": file_metadata.get("name"),
                "created_time": file_metadata.get("createdTime"),
                "modified_time": file_metadata.get("modifiedTime"),
                "web_view_link": file_metadata.get("webViewLink"),
                "owners": [owner.get("displayName", "Unknown") for owner in file_metadata.get("owners", [])],
                "last_modifying_user": file_metadata.get("lastModifyingUser", {}).get("displayName", "Unknown"),
                "shared": file_metadata.get("shared", False),
                "word_count": word_count,
                "character_count": char_count,
                "revision_id": document.get("revisionId"),
                "found_by": found_by,
                "matched_name": found_name
            }
        }
        
    except Exception as e:
        return {"success": False, "error": str(e)}



@mcp.tool(name="google_drive_search", description="Search for files and folders in Google Drive")
def google_drive_search(query: str, file_type: str = "all", limit: int = 20) -> Dict[str, Any]:
    """
    Search for files and folders in Google Drive
    
    Args:
        query: Search query (file name, content, etc.)
        file_type: Filter by type - "all", "folder", "document", "spreadsheet", "presentation", "pdf", "image", "video"
        limit: Maximum number of results to return (default: 20)
    """
    try:
        google_client = _get_google_client()
        if not google_client:
            return {"success": False, "error": "Google client not available"}
        
        # Build search query
        search_query = f"name contains '{query}'"
        
        # Add file type filters
        mime_type_filters = {
            "folder": "mimeType='application/vnd.google-apps.folder'",
            "document": "mimeType='application/vnd.google-apps.document'",
            "spreadsheet": "mimeType='application/vnd.google-apps.spreadsheet'",
            "presentation": "mimeType='application/vnd.google-apps.presentation'",
            "pdf": "mimeType='application/pdf'",
            "image": "mimeType contains 'image/'",
            "video": "mimeType contains 'video/'"
        }
        
        if file_type != "all" and file_type in mime_type_filters:
            search_query += f" and {mime_type_filters[file_type]}"
        
        # Add trashed filter
        search_query += " and trashed=false"
        
        # Execute search
        results = google_client.drive.files().list(
            q=search_query,
            pageSize=limit,
            fields="nextPageToken, files(id, name, mimeType, size, createdTime, modifiedTime, webViewLink, parents, owners, shared)"
        ).execute()
        
        files = results.get('files', [])
        
        # Format results
        formatted_files = []
        for file in files:
            file_info = {
                "id": file.get("id"),
                "name": file.get("name"),
                "mime_type": file.get("mimeType"),
                "size": file.get("size", "N/A"),
                "created_time": file.get("createdTime"),
                "modified_time": file.get("modifiedTime"),
                "web_view_link": file.get("webViewLink"),
                "owners": [owner.get("displayName", "Unknown") for owner in file.get("owners", [])],
                "shared": file.get("shared", False),
                "is_folder": file.get("mimeType") == "application/vnd.google-apps.folder"
            }
            formatted_files.append(file_info)
        
        return {
            "success": True,
            "query": query,
            "file_type_filter": file_type,
            "total_results": len(formatted_files),
            "files": formatted_files
        }
        
    except Exception as e:
        return {"success": False, "error": str(e)}


@mcp.tool(name="google_drive_read_file", description="Read content from any type of Google Drive file by name or ID")
def google_drive_read_file(file_identifier: str, export_format: str = "auto") -> Dict[str, Any]:
    """
    Read content from a Google Drive file of any type
    
    Args:
        file_identifier: File name or ID to read from
        export_format: Format to export file content:
            - "auto": Automatically detect best format based on file type
            - "text": Extract text content when possible
            - "base64": Return raw file content as base64 (for any file type)
            - "html": HTML format (for Docs)
            - "pdf": PDF format (for Docs, Sheets, Slides)
            - "docx", "xlsx", "pptx": Office formats
            - "csv": CSV format (for Sheets)
            - "json": JSON format (for structured data)
    """
    try:
        google_client = _get_google_client()
        if not google_client:
            return {"success": False, "error": "Google client not available"}
        
        # Resolve file identifier to ID
        resolution = _resolve_file_id(google_client, file_identifier)
        if not resolution["success"]:
            return resolution
        
        file_id = resolution["file_id"]
        found_name = resolution["found_name"]
        found_by = resolution["found_by"]
        
        # Get file metadata
        file_metadata = google_client.drive.files().get(
            fileId=file_id,
            fields="id, name, mimeType, size, webViewLink, fileExtension"
        ).execute()
        
        mime_type = file_metadata.get("mimeType")
        file_name = file_metadata.get("name")
        file_extension = file_metadata.get("fileExtension", "").lower()
        
        # Handle auto format detection
        if export_format == "auto":
            export_format = _detect_best_export_format(mime_type, file_extension)
        
        # Process different file types
        result = _process_file_content(google_client, file_id, mime_type, file_name, export_format, file_extension)
        
        return {
            "success": True,
            "file": {
                "id": file_id,
                "name": file_name,
                "original_mime_type": mime_type,
                "file_extension": file_extension,
                "exported_format": export_format,
                "exported_mime_type": result.get("exported_mime_type"),
                "size": file_metadata.get("size", "N/A"),
                "web_view_link": file_metadata.get("webViewLink"),
                "found_by": found_by,
                "matched_name": found_name
            },
            "content": result["content"],
            "content_length": len(result["content"]),
            "is_base64": result.get("is_base64", False),
            "processing_info": result.get("processing_info", "Direct file read")
        }
        
    except Exception as e:
        return {"success": False, "error": str(e)}


@mcp.tool(name="google_drive_create_file", description="Create a new file of any format in Google Drive")
def google_drive_create_file(name: str, content: str = "", file_type: str = "document", parent_folder_identifier: str = None, template_file_id: str = None) -> Dict[str, Any]:
    """
    Create a new file in Google Drive with support for many file formats
    
    Args:
        name: Name for the new file
        content: Initial content for the file (text content or base64 for binary files)
        file_type: Type of file to create - "document", "spreadsheet", "presentation", "text", "folder", 
                  "html", "css", "javascript", "python", "json", "xml", "csv", "markdown", "yaml", 
                  "pdf", "image", "binary"
        parent_folder_identifier: Parent folder name or ID (optional)
        template_file_id: ID of existing file to use as template (optional)
    """
    try:
        google_client = _get_google_client()
        if not google_client:
            return {"success": False, "error": "Google client not available"}
        
        # Import required modules
        from io import BytesIO
        from googleapiclient.http import MediaIoBaseUpload
        import base64
        
        # Resolve parent folder if provided
        parent_id = None
        if parent_folder_identifier:
            folder_resolution = _resolve_file_id(google_client, parent_folder_identifier)
            if not folder_resolution["success"]:
                return {"success": False, "error": f"Parent folder not found: {parent_folder_identifier}"}
            parent_id = folder_resolution["file_id"]
        
        # Define MIME types and file extensions for different file types
        file_type_configs = {
            # Google Workspace files
            "document": {
                "mime_type": "application/vnd.google-apps.document",
                "needs_content": False,
                "is_google_app": True
            },
            "spreadsheet": {
                "mime_type": "application/vnd.google-apps.spreadsheet",
                "needs_content": False,
                "is_google_app": True
            },
            "presentation": {
                "mime_type": "application/vnd.google-apps.presentation",
                "needs_content": False,
                "is_google_app": True
            },
            "folder": {
                "mime_type": "application/vnd.google-apps.folder",
                "needs_content": False,
                "is_google_app": True
            },
            
            # Text-based files
            "text": {"mime_type": "text/plain", "extension": "txt"},
            "html": {"mime_type": "text/html", "extension": "html"},
            "css": {"mime_type": "text/css", "extension": "css"},
            "javascript": {"mime_type": "application/javascript", "extension": "js"},
            "python": {"mime_type": "text/x-python", "extension": "py"},
            "json": {"mime_type": "application/json", "extension": "json"},
            "xml": {"mime_type": "application/xml", "extension": "xml"},
            "csv": {"mime_type": "text/csv", "extension": "csv"},
            "markdown": {"mime_type": "text/markdown", "extension": "md"},
            "yaml": {"mime_type": "application/x-yaml", "extension": "yaml"},
            
            # Binary/Document files
            "pdf": {"mime_type": "application/pdf", "extension": "pdf", "is_binary": True},
            "docx": {"mime_type": "application/vnd.openxmlformats-officedocument.wordprocessingml.document", "extension": "docx", "is_binary": True},
            "xlsx": {"mime_type": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "extension": "xlsx", "is_binary": True},
            "pptx": {"mime_type": "application/vnd.openxmlformats-officedocument.presentationml.presentation", "extension": "pptx", "is_binary": True},
            
            # Image files
            "png": {"mime_type": "image/png", "extension": "png", "is_binary": True},
            "jpg": {"mime_type": "image/jpeg", "extension": "jpg", "is_binary": True},
            "jpeg": {"mime_type": "image/jpeg", "extension": "jpeg", "is_binary": True},
            "gif": {"mime_type": "image/gif", "extension": "gif", "is_binary": True},
            "svg": {"mime_type": "image/svg+xml", "extension": "svg"},
            
            # Generic types
            "image": {"mime_type": "image/png", "extension": "png", "is_binary": True},
            "binary": {"mime_type": "application/octet-stream", "extension": "bin", "is_binary": True}
        }
        
        if file_type not in file_type_configs:
            return {"success": False, "error": f"Unsupported file type: {file_type}. Supported types: {', '.join(file_type_configs.keys())}"}
        
        config = file_type_configs[file_type]
        
        # Handle template copying
        if template_file_id:
            return _create_from_template(google_client, template_file_id, name, parent_id, content)
        
        # Prepare file metadata
        file_metadata = {
            "name": name,
            "mimeType": config["mime_type"]
        }
        
        if parent_id:
            file_metadata["parents"] = [parent_id]
        
        # Create the file based on type
        if config.get("is_google_app", False):
            # Google Workspace files
            created_file = google_client.drive.files().create(
                body=file_metadata,
                fields="id, name, webViewLink, createdTime, mimeType"
            ).execute()
            
            creation_method = "Google Workspace app"
            
        else:
            # Regular files with content
            if config.get("is_binary", False) and content:
                # Binary file - expect base64 content
                try:
                    if content.startswith('data:'):
                        # Handle data URLs
                        content = content.split(',', 1)[1]
                    binary_content = base64.b64decode(content)
                    media = MediaIoBaseUpload(
                        BytesIO(binary_content),
                        mimetype=config["mime_type"],
                        resumable=True
                    )
                    creation_method = "Binary file from base64"
                except Exception as e:
                    return {"success": False, "error": f"Invalid base64 content for binary file: {str(e)}"}
            else:
                # Text file
                if not content:
                    content = _get_default_content(file_type, name)
                
                media = MediaIoBaseUpload(
                    BytesIO(content.encode('utf-8')),
                    mimetype=config["mime_type"],
                    resumable=True
                )
                creation_method = "Text file with content"
            
            created_file = google_client.drive.files().create(
                body=file_metadata,
                media_body=media,
                fields="id, name, webViewLink, createdTime, mimeType, size"
            ).execute()
        
        # Add content to Google Docs if content is provided
        if file_type == "document" and content:
            _add_content_to_google_doc(google_client, created_file.get("id"), content)
            creation_method += " with initial content"
        
        return {
            "success": True,
            "file": {
                "id": created_file.get("id"),
                "name": created_file.get("name"),
                "type": file_type,
                "mime_type": created_file.get("mimeType"),
                "web_view_link": created_file.get("webViewLink"),
                "created_time": created_file.get("createdTime"),
                "size": created_file.get("size", "N/A"),
                "parent_folder": parent_folder_identifier if parent_folder_identifier else "Root",
                "creation_method": creation_method,
                "has_initial_content": bool(content)
            }
        }
        
    except Exception as e:
        return {"success": False, "error": str(e)}

@mcp.tool(name="google_drive_upload_file", description="Upload a file to Google Drive")
def google_drive_upload_file(file_path: str, drive_name: str = None, parent_folder_identifier: str = None, overwrite: bool = False) -> Dict[str, Any]:
    """
    Upload a local file to Google Drive
    
    Args:
        file_path: Path to the local file to upload
        drive_name: Name to use in Drive (if different from local filename)
        parent_folder_identifier: Parent folder name or ID (optional)
        overwrite: Whether to overwrite if file with same name exists
    """
    try:
        google_client = _get_google_client()
        if not google_client:
            return {"success": False, "error": "Google client not available"}
        
        import os
        import mimetypes
        from googleapiclient.http import MediaFileUpload
        
        if not os.path.exists(file_path):
            return {"success": False, "error": f"File not found: {file_path}"}
        
        # Determine file name and MIME type
        filename = drive_name or os.path.basename(file_path)
        mime_type, _ = mimetypes.guess_type(file_path)
        if not mime_type:
            mime_type = 'application/octet-stream'
        
        # Resolve parent folder if provided
        parent_id = None
        if parent_folder_identifier:
            folder_resolution = _resolve_file_id(google_client, parent_folder_identifier)
            if not folder_resolution["success"]:
                return {"success": False, "error": f"Parent folder not found: {parent_folder_identifier}"}
            parent_id = folder_resolution["file_id"]
        
        # Check for existing file if overwrite is True
        existing_file_id = None
        if overwrite:
            search_query = f"name='{filename}' and trashed=false"
            if parent_id:
                search_query += f" and '{parent_id}' in parents"
            
            results = google_client.drive.files().list(q=search_query, fields="files(id)").execute()
            files = results.get('files', [])
            if files:
                existing_file_id = files[0]['id']
        
        # Prepare file metadata
        file_metadata = {"name": filename}
        if parent_id:
            file_metadata["parents"] = [parent_id]
        
        # Create media upload
        media = MediaFileUpload(file_path, mimetype=mime_type, resumable=True)
        
        # Upload or update file
        if existing_file_id and overwrite:
            # Update existing file
            updated_file = google_client.drive.files().update(
                fileId=existing_file_id,
                body=file_metadata,
                media_body=media,
                fields="id, name, size, webViewLink, modifiedTime"
            ).execute()
            
            return {
                "success": True,
                "action": "updated",
                "file": {
                    "id": updated_file.get("id"),
                    "name": updated_file.get("name"),
                    "size": updated_file.get("size"),
                    "web_view_link": updated_file.get("webViewLink"),
                    "modified_time": updated_file.get("modifiedTime"),
                    "parent_folder": parent_folder_identifier if parent_folder_identifier else "Root"
                }
            }
        else:
            # Create new file
            uploaded_file = google_client.drive.files().create(
                body=file_metadata,
                media_body=media,
                fields="id, name, size, webViewLink, createdTime"
            ).execute()
            
            return {
                "success": True,
                "action": "created",
                "file": {
                    "id": uploaded_file.get("id"),
                    "name": uploaded_file.get("name"),
                    "size": uploaded_file.get("size"),
                    "web_view_link": uploaded_file.get("webViewLink"),
                    "created_time": uploaded_file.get("createdTime"),
                    "parent_folder": parent_folder_identifier if parent_folder_identifier else "Root"
                }
            }
        
    except Exception as e:
        return {"success": False, "error": str(e)}


@mcp.tool(name="google_drive_delete_file", description="Delete a file or folder from Google Drive")
def google_drive_delete_file(file_identifier: str, permanent: bool = False) -> Dict[str, Any]:
    """
    Delete a file or folder from Google Drive
    
    Args:
        file_identifier: File/folder name or ID to delete
        permanent: If True, permanently delete. If False, move to trash
    """
    try:
        google_client = _get_google_client()
        if not google_client:
            return {"success": False, "error": "Google client not available"}
        
        # Resolve file identifier to ID
        resolution = _resolve_file_id(google_client, file_identifier)
        if not resolution["success"]:
            return resolution
        
        file_id = resolution["file_id"]
        found_name = resolution["found_name"]
        
        if permanent:
            # Permanently delete
            google_client.drive.files().delete(fileId=file_id).execute()
            action = "permanently deleted"
        else:
            # Move to trash
            google_client.drive.files().update(
                fileId=file_id,
                body={"trashed": True}
            ).execute()
            action = "moved to trash"
        
        return {
            "success": True,
            "action": action,
            "file": {
                "id": file_id,
                "name": found_name,
                "found_by": resolution["found_by"]
            }
        }
        
    except Exception as e:
        return {"success": False, "error": str(e)}


@mcp.tool(name="google_drive_move_file", description="Move a file or folder to a different location in Google Drive")
def google_drive_move_file(file_identifier: str, destination_folder_identifier: str) -> Dict[str, Any]:
    """
    Move a file or folder to a different folder in Google Drive
    
    Args:
        file_identifier: File/folder name or ID to move
        destination_folder_identifier: Destination folder name or ID
    """
    try:
        google_client = _get_google_client()
        if not google_client:
            return {"success": False, "error": "Google client not available"}
        
        # Resolve file identifier to ID
        file_resolution = _resolve_file_id(google_client, file_identifier)
        if not file_resolution["success"]:
            return file_resolution
        
        file_id = file_resolution["file_id"]
        file_name = file_resolution["found_name"]
        
        # Resolve destination folder identifier to ID
        folder_resolution = _resolve_file_id(google_client, destination_folder_identifier)
        if not folder_resolution["success"]:
            return {"success": False, "error": f"Destination folder not found: {destination_folder_identifier}"}
        
        destination_folder_id = folder_resolution["file_id"]
        destination_folder_name = folder_resolution["found_name"]
        
        # Get current parents
        file_metadata = google_client.drive.files().get(
            fileId=file_id,
            fields="parents"
        ).execute()
        
        current_parents = file_metadata.get("parents", [])
        
        # Move file
        google_client.drive.files().update(
            fileId=file_id,
            addParents=destination_folder_id,
            removeParents=",".join(current_parents),
            fields="id, name, parents"
        ).execute()
        
        return {
            "success": True,
            "file": {
                "id": file_id,
                "name": file_name,
                "destination_folder": {
                    "id": destination_folder_id,
                    "name": destination_folder_name
                },
                "found_by": file_resolution["found_by"]
            }
        }
        
    except Exception as e:
        return {"success": False, "error": str(e)}


@mcp.tool(name="google_drive_copy_file", description="Create a copy of a file in Google Drive")
def google_drive_copy_file(file_identifier: str, new_name: str = None, destination_folder_identifier: str = None) -> Dict[str, Any]:
    """
    Create a copy of a file in Google Drive
    
    Args:
        file_identifier: File name or ID to copy
        new_name: Name for the copied file (optional, will add "Copy of" prefix if not provided)
        destination_folder_identifier: Destination folder name or ID (optional, uses same folder as original)
    """
    try:
        google_client = _get_google_client()
        if not google_client:
            return {"success": False, "error": "Google client not available"}
        
        # Resolve file identifier to ID
        resolution = _resolve_file_id(google_client, file_identifier)
        if not resolution["success"]:
            return resolution
        
        file_id = resolution["file_id"]
        original_name = resolution["found_name"]
        
        # Determine copy name
        copy_name = new_name or f"Copy of {original_name}"
        
        # Prepare copy metadata
        copy_metadata = {"name": copy_name}
        
        # Resolve destination folder if provided
        if destination_folder_identifier:
            folder_resolution = _resolve_file_id(google_client, destination_folder_identifier)
            if not folder_resolution["success"]:
                return {"success": False, "error": f"Destination folder not found: {destination_folder_identifier}"}
            copy_metadata["parents"] = [folder_resolution["file_id"]]
        
        # Create copy
        copied_file = google_client.drive.files().copy(
            fileId=file_id,
            body=copy_metadata,
            fields="id, name, webViewLink, createdTime, parents"
        ).execute()
        
        return {
            "success": True,
            "original_file": {
                "id": file_id,
                "name": original_name
            },
            "copied_file": {
                "id": copied_file.get("id"),
                "name": copied_file.get("name"),
                "web_view_link": copied_file.get("webViewLink"),
                "created_time": copied_file.get("createdTime")
            },
            "destination_folder": destination_folder_identifier if destination_folder_identifier else "Same as original"
        }
        
    except Exception as e:
        return {"success": False, "error": str(e)}


@mcp.tool(name="google_drive_rename_file", description="Rename a file or folder in Google Drive")
def google_drive_rename_file(file_identifier: str, new_name: str) -> Dict[str, Any]:
    """
    Rename a file or folder in Google Drive
    
    Args:
        file_identifier: File/folder name or ID to rename
        new_name: New name for the file/folder
    """
    try:
        google_client = _get_google_client()
        if not google_client:
            return {"success": False, "error": "Google client not available"}
        
        # Resolve file identifier to ID
        resolution = _resolve_file_id(google_client, file_identifier)
        if not resolution["success"]:
            return resolution
        
        file_id = resolution["file_id"]
        old_name = resolution["found_name"]
        
        # Rename file
        updated_file = google_client.drive.files().update(
            fileId=file_id,
            body={"name": new_name},
            fields="id, name, modifiedTime"
        ).execute()
        
        return {
            "success": True,
            "file": {
                "id": file_id,
                "old_name": old_name,
                "new_name": updated_file.get("name"),
                "modified_time": updated_file.get("modifiedTime")
            }
        }
        
    except Exception as e:
        return {"success": False, "error": str(e)}


@mcp.tool(name="google_drive_get_file_info", description="Get detailed information about a file or folder in Google Drive")
def google_drive_get_file_info(file_identifier: str) -> Dict[str, Any]:
    """
    Get detailed metadata and information about a Drive file or folder
    
    Args:
        file_identifier: File/folder name or ID to get info about
    """
    try:
        google_client = _get_google_client()
        if not google_client:
            return {"success": False, "error": "Google client not available"}
        
        # Resolve file identifier to ID
        resolution = _resolve_file_id(google_client, file_identifier)
        if not resolution["success"]:
            return resolution
        
        file_id = resolution["file_id"]
        found_name = resolution["found_name"]
        found_by = resolution["found_by"]
        
        # Get detailed file metadata
        file_metadata = google_client.drive.files().get(
            fileId=file_id,
            fields="id, name, mimeType, size, createdTime, modifiedTime, webViewLink, webContentLink, " +
                   "owners, lastModifyingUser, shared, permissions, parents, starred, trashed, " +
                   "description, fileExtension, md5Checksum, version"
        ).execute()
        
        # Get parent folder names
        parent_names = []
        if file_metadata.get("parents"):
            for parent_id in file_metadata.get("parents", []):
                try:
                    parent_info = google_client.drive.files().get(
                        fileId=parent_id,
                        fields="name"
                    ).execute()
                    parent_names.append(parent_info.get("name", "Unknown"))
                except:
                    parent_names.append("Unknown")
        
        # Format permissions
        permissions = []
        for perm in file_metadata.get("permissions", []):
            permissions.append({
                "type": perm.get("type"),
                "role": perm.get("role"),
                "email": perm.get("emailAddress", "N/A")
            })
        
        return {
            "success": True,
            "file": {
                "id": file_id,
                "name": file_metadata.get("name"),
                "mime_type": file_metadata.get("mimeType"),
                "size": file_metadata.get("size", "N/A"),
                "file_extension": file_metadata.get("fileExtension"),
                "created_time": file_metadata.get("createdTime"),
                "modified_time": file_metadata.get("modifiedTime"),
                "web_view_link": file_metadata.get("webViewLink"),
                "web_content_link": file_metadata.get("webContentLink"),
                "description": file_metadata.get("description"),
                "owners": [owner.get("displayName", "Unknown") for owner in file_metadata.get("owners", [])],
                "last_modifying_user": file_metadata.get("lastModifyingUser", {}).get("displayName", "Unknown"),
                "shared": file_metadata.get("shared", False),
                "starred": file_metadata.get("starred", False),
                "trashed": file_metadata.get("trashed", False),
                "parent_folders": parent_names,
                "permissions": permissions,
                "md5_checksum": file_metadata.get("md5Checksum"),
                "version": file_metadata.get("version"),
                "is_folder": file_metadata.get("mimeType") == "application/vnd.google-apps.folder",
                "found_by": found_by,
                "matched_name": found_name
            }
        }
        
    except Exception as e:
        return {"success": False, "error": str(e)}


@mcp.tool(name="google_drive_list_folder_contents", description="List all files and folders within a specific folder")
def google_drive_list_folder_contents(folder_identifier: str, include_trashed: bool = False, order_by: str = "name") -> Dict[str, Any]:
    """
    List contents of a specific folder in Google Drive
    
    Args:
        folder_identifier: Folder name or ID to list contents from
        include_trashed: Whether to include trashed files
        order_by: How to order results - "name", "createdTime", "modifiedTime", "size"
    """
    try:
        google_client = _get_google_client()
        if not google_client:
            return {"success": False, "error": "Google client not available"}
        
        # Resolve folder identifier to ID
        resolution = _resolve_file_id(google_client, folder_identifier)
        if not resolution["success"]:
            return resolution
        
        folder_id = resolution["file_id"]
        folder_name = resolution["found_name"]
        
        # Verify it's actually a folder
        folder_metadata = google_client.drive.files().get(
            fileId=folder_id,
            fields="mimeType"
        ).execute()
        
        if folder_metadata.get("mimeType") != "application/vnd.google-apps.folder":
            return {"success": False, "error": f"'{folder_name}' is not a folder"}
        
        # Build query
        query = f"'{folder_id}' in parents"
        if not include_trashed:
            query += " and trashed=false"
        
        # Get folder contents
        results = google_client.drive.files().list(
            q=query,
            orderBy=order_by,
            fields="nextPageToken, files(id, name, mimeType, size, createdTime, modifiedTime, webViewLink, owners, shared, starred, trashed)",
            pageSize=1000
        ).execute()
        
        files = results.get('files', [])
        
        # Separate files and folders
        folders = []
        documents = []
        
        for file in files:
            file_info = {
                "id": file.get("id"),
                "name": file.get("name"),
                "mime_type": file.get("mimeType"),
                "size": file.get("size", "N/A"),
                "created_time": file.get("createdTime"),
                "modified_time": file.get("modifiedTime"),
                "web_view_link": file.get("webViewLink"),
                "owners": [owner.get("displayName", "Unknown") for owner in file.get("owners", [])],
                "shared": file.get("shared", False),
                "starred": file.get("starred", False),
                "trashed": file.get("trashed", False)
            }
            
            if file.get("mimeType") == "application/vnd.google-apps.folder":
                folders.append(file_info)
            else:
                documents.append(file_info)
        
        return {
            "success": True,
            "folder": {
                "id": folder_id,
                "name": folder_name,
                "found_by": resolution["found_by"]
            },
            "summary": {
                "total_items": len(files),
                "folders_count": len(folders),
                "files_count": len(documents)
            },
            "folders": folders,
            "files": documents
        }
        
    except Exception as e:
        return {"success": False, "error": str(e)}


if __name__ == '__main__':
    transport = sys.argv[1] if len(sys.argv) > 1 else 'stdio'
    mcp.run(transport=transport)
