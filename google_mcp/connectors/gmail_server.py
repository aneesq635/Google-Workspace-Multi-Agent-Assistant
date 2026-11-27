import os
import sys
import base64
from datetime import datetime, timedelta
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.base import MIMEBase
from email import encoders
from typing import Any, Dict, List, Optional
from fastmcp import FastMCP

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from shared.google_client import _get_google_client
from shared.utility_functions import _read_email_by_id

mcp = FastMCP('Gmail Server')

@mcp.tool(name="send_email", description="Send an email via Gmail")
def send_email(
    to: str,
    subject: str,
    body: str,
    cc: str = None,
    bcc: str = None,
    html_body: str = None,
) -> Dict[str, Any]:
    """Send an email through Gmail API"""
    gmail_client = _get_google_client()
    if not gmail_client:
        return {"success": False, "error": "Gmail client not initialized"}

    try:
        gmail_client.refresh_token_if_needed()
        
        # Create message
        message = MIMEMultipart('alternative') if html_body else MIMEText(body)
        
        if isinstance(message, MIMEMultipart):
            # Add plain text part
            text_part = MIMEText(body, 'plain')
            message.attach(text_part)
            
            # Add HTML part if provided
            if html_body:
                html_part = MIMEText(html_body, 'html')
                message.attach(html_part)
        
        message['to'] = to
        message['subject'] = subject
        
        if cc:
            message['cc'] = cc
        if bcc:
            message['bcc'] = bcc

        # Convert to raw format
        raw = base64.urlsafe_b64encode(message.as_bytes()).decode()
        
        # Send email
        result = gmail_client.gmail.users().messages().send(
            userId='me',
            body={'raw': raw}
        ).execute()
        
        return {
            "success": True,
            "data": {
                "message_id": result['id'],
                "thread_id": result['threadId']
            }
        }
        
    except Exception as e:
        return {"success": False, "error": str(e)}

@mcp.tool(name="create_draft_email", description="Create a draft email in Gmail")
def create_draft_email(
    to: str,
    subject: str,
    body: str,
    cc: str = None,
    bcc: str = None,
    html_body: str = None,
) -> Dict[str, Any]:
    """Create a draft email in Gmail"""
    gmail_client = _get_google_client()
    if not gmail_client:
        return {"success": False, "error": "Gmail client not initialized"}

    try:
        gmail_client.refresh_token_if_needed()
        
        # Create message (same as send_email)
        message = MIMEMultipart('alternative') if html_body else MIMEText(body)
        
        if isinstance(message, MIMEMultipart):
            text_part = MIMEText(body, 'plain')
            message.attach(text_part)
            
            if html_body:
                html_part = MIMEText(html_body, 'html')
                message.attach(html_part)
        
        message['to'] = to
        message['subject'] = subject
        
        if cc:
            message['cc'] = cc
        if bcc:
            message['bcc'] = bcc

        raw = base64.urlsafe_b64encode(message.as_bytes()).decode()
        
        # Create draft
        draft = gmail_client.gmail.users().drafts().create(
            userId='me',
            body={'message': {'raw': raw}}
        ).execute()
        
        return {
            "success": True,
            "data": {
                "draft_id": draft['id'],
                "message_id": draft['message']['id']
            }
        }
        
    except Exception as e:
        return {"success": False, "error": str(e)}

@mcp.tool(name="read_email", description="Read emails by message ID, sender name, or subject")
def read_email( query: str, search_type: str = "auto",  max_results: int = 10) -> Dict[str, Any]:
    """
    Read emails by different search criteria
    
    Args:
        access_token: Gmail API access token
        query: Search query (message ID, sender name, or subject)
        search_type: Type of search - "id", "sender", "subject", or "auto" (default)
        refresh_token: Optional refresh token
        max_results: Maximum number of results to return (for searches)
    """
    gmail_client = _get_google_client()
    if not gmail_client:
        return {"success": False, "error": "Gmail client not initialized"}

    try:
        gmail_client.refresh_token_if_needed()
        
        # Auto-detect search type if not specified
        if search_type == "auto":
            # If query looks like a message ID (long alphanumeric string)
            if len(query) > 15 and query.replace('_', '').replace('-', '').isalnum():
                search_type = "id"
            # If query contains @ symbol, likely an email address (sender)
            elif "@" in query:
                search_type = "sender"
            # Otherwise, treat as subject search
            else:
                search_type = "subject"
        
        # Handle direct message ID lookup
        if search_type == "id":
            return _read_email_by_id(gmail_client, query)
        
        # Handle search-based lookups
        else:
            # Build Gmail search query
            if search_type == "sender":
                gmail_query = f"from:{query}"
            elif search_type == "subject":
                gmail_query = f"subject:{query}"
            else:
                gmail_query = query  # Use raw query
            
            # Search for messages
            search_results = gmail_client.gmail.users().messages().list(
                userId='me',
                q=gmail_query,
                maxResults=max_results
            ).execute()
            
            messages = search_results.get('messages', [])
            
            if not messages:
                return {
                    "success": False, 
                    "error": f"No emails found matching '{query}'"
                }
            
            # If only one message found, return its details
            if len(messages) == 1:
                return _read_email_by_id(gmail_client, messages[0]['id'])
            
            # If multiple messages found, return summary and let user choose
            email_summaries = []
            for msg in messages[:max_results]:
                email_data = _read_email_by_id(gmail_client, msg['id'])
                if email_data['success']:
                    email_summaries.append({
                        'id': msg['id'],
                        'subject': email_data['data']['subject'],
                        'from': email_data['data']['from'],
                        'date': email_data['data']['date'],
                        'snippet': email_data['data']['snippet']
                    })
            
            return {
                "success": True,
                "data": {
                    "search_query": query,
                    "search_type": search_type,
                    "total_results": len(messages),
                    "emails": email_summaries
                }
            }
            
    except Exception as e:
        return {"success": False, "error": str(e)}


@mcp.tool(name="search_emails", description="Search emails using Gmail query syntax")
def search_emails(
    query: str,
    max_results: int = 10,  
) -> Dict[str, Any]:
    """Search emails using Gmail's search syntax"""
    gmail_client = _get_google_client()
    if not gmail_client:
        return {"success": False, "error": "Gmail client not initialized"}

    try:
        gmail_client.refresh_token_if_needed()
        
        # Search for messages
        results = gmail_client.gmail.users().messages().list(
            userId='me',
            q=query,
            maxResults=max_results
        ).execute()
        
        messages = results.get('messages', [])
        email_list = []
        
        for msg in messages:
            # Get basic message info
            message = gmail_client.gmail.users().messages().get(
                userId='me',
                id=msg['id'],
                format='metadata',
                metadataHeaders=['Subject', 'From', 'Date']
            ).execute()
            
            headers = message['payload'].get('headers', [])
            subject = next((h['value'] for h in headers if h['name'] == 'Subject'), 'No Subject')
            from_email = next((h['value'] for h in headers if h['name'] == 'From'), 'Unknown')
            date = next((h['value'] for h in headers if h['name'] == 'Date'), 'Unknown')
            
            email_list.append({
                "id": msg['id'],
                "thread_id": msg['threadId'],
                "subject": subject,
                "from": from_email,
                "date": date,
                "snippet": message.get('snippet', ''),
                "labels": message.get('labelIds', [])
            })
        
        return {
            "success": True,
            "data": {
                "emails": email_list,
                "total_found": len(email_list),
                "query": query,
                "estimated_total": results.get('resultSizeEstimate', 0)
            }
        }
        
    except Exception as e:
        return {"success": False, "error": str(e)}

@mcp.tool(name="modify_email_labels", description="Add or remove labels from an email by email query and label names")
def modify_email_labels(  
    email_query: str,
    add_label_names: List[str] = None,
    remove_label_names: List[str] = None,
    search_type: str = "auto",
) -> Dict[str, Any]:
    """
    Modify labels on an email using flexible email search and label names
    
    Args:
        access_token: Gmail API access token
        email_query: Email identifier (message ID, sender name, or subject)
        add_label_names: List of label names to add (e.g., ["Important", "Work"])
        remove_label_names: List of label names to remove (e.g., ["UNREAD", "INBOX"])
        search_type: "auto", "id", "sender", or "subject"
        refresh_token: Optional refresh token
    """
    gmail_client = _get_google_client()
    if not gmail_client:
        return {"success": False, "error": "Gmail client not initialized"}

    try:
        gmail_client.refresh_token_if_needed()
        
        # Step 1: Find the email
        message_id = None
        
        # Auto-detect search type
        if search_type == "auto":
            if len(email_query) > 15 and email_query.replace('_', '').replace('-', '').isalnum():
                search_type = "id"
            elif "@" in email_query:
                search_type = "sender"
            else:
                search_type = "subject"
        
        if search_type == "id":
            message_id = email_query
        else:
            # Search for emails
            if search_type == "sender":
                gmail_query = f"from:{email_query}"
            elif search_type == "subject":
                gmail_query = f"subject:{email_query}"
            else:
                gmail_query = email_query
            
            search_results = gmail_client.gmail.users().messages().list(
                userId='me',
                q=gmail_query,
                maxResults=1
            ).execute()
            
            messages = search_results.get('messages', [])
            if not messages:
                return {"success": False, "error": f"No emails found matching '{email_query}'"}
            
            message_id = messages[0]['id']
        
        # Step 2: Get label IDs from label names
        all_labels = gmail_client.gmail.users().labels().list(userId='me').execute()
        label_map = {label['name']: label['id'] for label in all_labels.get('labels', [])}
        
        # Convert label names to IDs
        add_label_ids = []
        remove_label_ids = []
        
        if add_label_names:
            for label_name in add_label_names:
                if label_name in label_map:
                    add_label_ids.append(label_map[label_name])
                else:
                    return {"success": False, "error": f"Label '{label_name}' not found"}
        
        if remove_label_names:
            for label_name in remove_label_names:
                if label_name in label_map:
                    remove_label_ids.append(label_map[label_name])
                else:
                    return {"success": False, "error": f"Label '{label_name}' not found"}
        
        # Step 3: Apply label changes
        body = {}
        if add_label_ids:
            body['addLabelIds'] = add_label_ids
        if remove_label_ids:
            body['removeLabelIds'] = remove_label_ids
        
        if not body:
            return {"success": False, "error": "No labels specified to add or remove"}
        
        result = gmail_client.gmail.users().messages().modify(
            userId='me',
            id=message_id,
            body=body
        ).execute()
        
        # Get updated label names for response
        updated_label_ids = result.get('labelIds', [])
        id_to_name_map = {label['id']: label['name'] for label in all_labels.get('labels', [])}
        updated_label_names = [id_to_name_map.get(lid, lid) for lid in updated_label_ids]
        
        return {
            "success": True,
            "data": {
                "message_id": result['id'],
                "updated_labels": updated_label_names,
                "added_labels": add_label_names or [],
                "removed_labels": remove_label_names or []
            }
        }
        
    except Exception as e:
        return {"success": False, "error": str(e)}
# Label Management Tools

@mcp.tool(name="list_email_labels", description="List all Gmail labels")
def list_email_labels() -> Dict[str, Any]:
    """List all available Gmail labels"""
    gmail_client = _get_google_client()
    if not gmail_client:
        return {"success": False, "error": "Gmail client not initialized"}

    try:
        gmail_client.refresh_token_if_needed()
        
        results = gmail_client.gmail.users().labels().list(userId='me').execute()
        labels = results.get('labels', [])
        
        formatted_labels = []
        for label in labels:
            formatted_labels.append({
                "id": label['id'],
                "name": label['name'],
                "type": label['type'],
                "messages_total": label.get('messagesTotal', 0),
                "messages_unread": label.get('messagesUnread', 0),
                "threads_total": label.get('threadsTotal', 0),
                "threads_unread": label.get('threadsUnread', 0)
            })
        
        return {
            "success": True,
            "data": {
                "labels": formatted_labels,
                "total_count": len(formatted_labels)
            }
        }
        
    except Exception as e:
        return {"success": False, "error": str(e)}

@mcp.tool(name="create_email_label", description="Create a new Gmail label")
def create_email_label(
    
    name: str,
    message_list_visibility: str = "show",
    label_list_visibility: str = "labelShow",
    
) -> Dict[str, Any]:
    """Create a new Gmail label"""
    gmail_client = _get_google_client()
    if not gmail_client:
        return {"success": False, "error": "Gmail client not initialized"}

    try:
        gmail_client.refresh_token_if_needed()
        
        label_body = {
            'name': name,
            'messageListVisibility': message_list_visibility,
            'labelListVisibility': label_list_visibility
        }
        
        result = gmail_client.gmail.users().labels().create(
            userId='me',
            body=label_body
        ).execute()
        
        return {
    "success": True,
    "data": {
        "id": result.get("id"),
        "name": result.get("name"),
        "type": result.get("type", "user")  # default if missing
    }
}

        
    except Exception as e:
        return {"success": False, "error": str(e)}


@mcp.tool(name="update_email_label", description="Update an existing Gmail label by name")
def update_email_label(
    label_name: str,
    new_name: str = None,
    message_list_visibility: str = None,
    label_list_visibility: str = None,
) -> Dict[str, Any]:
    """
    Update an existing Gmail label using label name instead of ID
    
    Args:
        access_token: Gmail API access token
        label_name: Current name of the label to update
        new_name: New name for the label
        message_list_visibility: "show" or "hide"
        label_list_visibility: "labelShow", "labelHide", or "labelShowIfUnread"
        refresh_token: Optional refresh token
    """
    gmail_client = _get_google_client()
    if not gmail_client:
        return {"success": False, "error": "Gmail client not initialized"}

    try:
        gmail_client.refresh_token_if_needed()
        
        # Step 1: Find label ID from name
        all_labels = gmail_client.gmail.users().labels().list(userId='me').execute()
        label_map = {label['name']: label['id'] for label in all_labels.get('labels', [])}
        
        if label_name not in label_map:
            available_labels = list(label_map.keys())
            return {
                "success": False, 
                "error": f"Label '{label_name}' not found. Available labels: {available_labels[:10]}..."
            }
        
        label_id = label_map[label_name]
        
        # Step 2: Get current label details
        current_label = gmail_client.gmail.users().labels().get(
            userId='me',
            id=label_id
        ).execute()
        
        # Step 3: Build update body with only changed fields
        label_body = {}
        if new_name:
            label_body['name'] = new_name
        if message_list_visibility:
            label_body['messageListVisibility'] = message_list_visibility
        if label_list_visibility:
            label_body['labelListVisibility'] = label_list_visibility
        
        if not label_body:
            return {"success": False, "error": "No updates specified"}
        
        # Step 4: Update the label
        result = gmail_client.gmail.users().labels().update(
            userId='me',
            id=label_id,
            body=label_body
        ).execute()
        
        # Fixed: Safely handle response fields
        return {
            "success": True,
            "data": {
                "id": result['id'],
                "name": result['name'],
                "type": result.get('type', 'user'),  # Safe access with default
                "message_list_visibility": result.get('messageListVisibility'),
                "label_list_visibility": result.get('labelListVisibility'),
                "messages_total": result.get('messagesTotal', 0),
                "messages_unread": result.get('messagesUnread', 0),
                "threads_total": result.get('threadsTotal', 0),
                "threads_unread": result.get('threadsUnread', 0),
                "original_name": label_name
            }
        }
        
    except Exception as e:
        return {"success": False, "error": str(e)}
    
@mcp.tool(name="delete_email_label", description="Delete a Gmail label")
def delete_email_label(label_id: str) -> Dict[str, Any]:
    """Delete a Gmail label"""
    gmail_client = _get_google_client()
    if not gmail_client:
        return {"success": False, "error": "Gmail client not initialized"}

    try:
        gmail_client.refresh_token_if_needed()
        
        gmail_client.gmail.users().labels().delete(
            userId='me',
            id=label_id
        ).execute()
        
        return {
            "success": True,
            "data": {
                "deleted_label_id": label_id,
                "message": "Label deleted successfully"
            }
        }
        
    except Exception as e:
        return {"success": False, "error": str(e)}

@mcp.tool(name="read_latest_emails", description="Get the latest emails from Gmail inbox with full content")
def read_latest_emails(
    limit: int = 25,
    include_read: bool = True,
    include_body: bool = True,
    label_filter: str = None,

) -> Dict[str, Any]:
    """Get the latest emails from Gmail inbox"""
    gmail_client = _get_google_client()
    if not gmail_client:
        return {"success": False, "error": "Gmail client not initialized"}

    try:
        gmail_client.refresh_token_if_needed()
        
        # Build query
        query_parts = []
        
        if not include_read:
            query_parts.append("is:unread")
        
        if label_filter:
            if label_filter.upper() in ['INBOX', 'UNREAD', 'IMPORTANT', 'STARRED']:
                query_parts.append(f"in:{label_filter.lower()}")
            else:
                query_parts.append(f"label:{label_filter}")
        else:
            query_parts.append("in:inbox")  # Default to inbox
        
        query = " ".join(query_parts) if query_parts else "in:inbox"
        
        # Get message list
        results = gmail_client.gmail.users().messages().list(
            userId='me',
            q=query,
            maxResults=min(limit, 100)  # Cap at 100
        ).execute()
        
        messages = results.get('messages', [])
        
        if not messages:
            return {
                "success": True,
                "data": {
                    "emails": [],
                    "total_found": 0,
                    "query_used": query,
                    "message": "No emails found matching criteria"
                }
            }
        
        emails_data = []
        
        for msg in messages:
            try:
                # Get full message details
                message = gmail_client.gmail.users().messages().get(
                    userId='me',
                    id=msg['id'],
                    format='full' if include_body else 'metadata',
                    metadataHeaders=['Subject', 'From', 'To', 'Date', 'Message-ID', 'In-Reply-To'] if not include_body else None
                ).execute()
                
                # Extract headers
                payload = message['payload']
                headers = payload.get('headers', [])
                
                def get_header(name):
                    return next((h['value'] for h in headers if h['name'].lower() == name.lower()), 'Unknown')
                
                subject = get_header('Subject') or 'No Subject'
                from_email = get_header('From')
                to_email = get_header('To')
                date_str = get_header('Date')
                message_id = get_header('Message-ID')
                in_reply_to = get_header('In-Reply-To')
                
                # Parse timestamp
                timestamp = float(message.get('internalDate', 0)) / 1000
                formatted_date = datetime.fromtimestamp(timestamp).strftime("%A, %B %d, %Y at %I:%M %p") if timestamp else date_str
                
                email_data = {
                    "id": message['id'],
                    "thread_id": message.get('threadId'),
                    "subject": subject,
                    "from": from_email,
                    "to": to_email,
                    "date": formatted_date,
                    "date_raw": date_str,
                    "message_id": message_id,
                    "in_reply_to": in_reply_to,
                    "snippet": message.get('snippet', ''),
                    "labels": message.get('labelIds', []),
                    "is_unread": 'UNREAD' in message.get('labelIds', []),
                    "is_important": 'IMPORTANT' in message.get('labelIds', []),
                    "is_starred": 'STARRED' in message.get('labelIds', []),
                    "size_estimate": message.get('sizeEstimate', 0)
                }
                
                # Extract body if requested
                if include_body:
                    body_text = ""
                    html_body = ""
                    attachments = []
                    
                    def extract_content(payload, level=0):
                        nonlocal body_text, html_body, attachments
                        
                        # Handle body data
                        if payload.get('body', {}).get('data'):
                            try:
                                data = payload['body']['data']
                                decoded = base64.urlsafe_b64decode(data + '==').decode('utf-8', errors='ignore')
                                
                                mime_type = payload.get('mimeType', '')
                                if mime_type == 'text/plain':
                                    body_text = decoded
                                elif mime_type == 'text/html':
                                    html_body = decoded
                            except Exception as e:
                                pass
                        
                        # Handle attachments
                        if payload.get('filename') and payload.get('body', {}).get('attachmentId'):
                            attachments.append({
                                "filename": payload['filename'],
                                "mime_type": payload.get('mimeType'),
                                "size": payload.get('body', {}).get('size', 0),
                                "attachment_id": payload['body']['attachmentId']
                            })
                        
                        # Recursively process parts
                        if payload.get('parts') and level < 5:  # Prevent infinite recursion
                            for part in payload['parts']:
                                extract_content(part, level + 1)
                    
                    extract_content(payload)
                    
                    email_data.update({
                        "body": body_text,
                        "html_body": html_body,
                        "attachments": attachments,
                        "has_attachments": len(attachments) > 0
                    })
                
                emails_data.append(email_data)
                
            except Exception as e:
                emails_data.append({
                    "id": msg['id'],
                    "thread_id": msg.get('threadId'),
                    "error": f"Failed to process: {str(e)}",
                    "snippet": "Error loading email content"
                })
        
        # Sort by internal date (newest first)
        emails_data.sort(key=lambda x: float(x.get('size_estimate', 0)), reverse=True)
        
        return {
            "success": True,
            "data": {
                "emails": emails_data,
                "total_found": len(emails_data),
                "query_used": query,
                "filters_applied": {
                    "include_read": include_read,
                    "include_body": include_body,
                    "label_filter": label_filter,
                    "limit": limit
                },
                "summary": {
                    "unread_count": sum(1 for email in emails_data if email.get('is_unread')),
                    "important_count": sum(1 for email in emails_data if email.get('is_important')),
                    "starred_count": sum(1 for email in emails_data if email.get('is_starred')),
                    "with_attachments": sum(1 for email in emails_data if email.get('has_attachments'))
                }
            }
        }
        
    except Exception as e:
        return {"success": False, "error": str(e)}

@mcp.tool(name="get_or_create_email_label", description="Get existing label or create if it doesn't exist")
def get_or_create_email_label(
    name: str,
) -> Dict[str, Any]:
    """Get existing label by name or create it if it doesn't exist"""
    gmail_client = _get_google_client()
    if not gmail_client:
        return {"success": False, "error": "Gmail client not initialized"}

    try:
        gmail_client.refresh_token_if_needed()
        
        # First, try to find existing label
        results = gmail_client.gmail.users().labels().list(userId='me').execute()
        labels = results.get('labels', [])
        
        for label in labels:
            if label['name'].lower() == name.lower():
                return {
                    "success": True,
                    "data": {
                        "id": label['id'],
                        "name": label['name'],
                        "type": label['type'],
                        "action": "found_existing"
                    }
                }
        
        # Label doesn't exist, create it
        create_result = create_email_label(name)
        if create_result["success"]:
            create_result["data"]["action"] = "created_new"
        
        return create_result
        
    except Exception as e:
        return {"success": False, "error": str(e)}



if __name__ == '__main__':
    transport = sys.argv[1] if len(sys.argv) > 1 else 'stdio'
    mcp.run(transport=transport)
