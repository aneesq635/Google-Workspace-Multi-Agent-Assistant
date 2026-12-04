import json
import os
import sys
import requests
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv
from fastmcp import FastMCP

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from shared.utility_functions import (
    extract_title_from_properties,
    resolve_database_id,
    resolve_page_id,
    guess_property_format,
    transform_openai_to_notion_blocks,
    format_property_for_update
)

_ENV_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".env"))
if os.path.exists(_ENV_PATH):
    load_dotenv(_ENV_PATH)
load_dotenv()

GLOBAL_CONFIG = {
    "NOTION_API_KEY": os.getenv("NOTION_API_KEY"),
    "NOTION_DATABASE_ID": os.getenv("NOTION_DATABASE_ID")
}
notion_api_key = GLOBAL_CONFIG.get("NOTION_API_KEY") or os.getenv("NOTION_API_KEY")

mcp = FastMCP("Notion Server")

@mcp.tool(name="get_notion_databases", description="List all accessible Notion databases")
def get_notion_databases() -> Dict[str, Any]:
    """Get a list of all databases accessible to the integration"""
   
    headers = {
        "Authorization": f"Bearer {notion_api_key}",
        "Content-Type": "application/json",
        "Notion-Version": "2022-06-28",
    }
    
    if not notion_api_key:
        return {"success": False, "error": "Missing Notion API key."}
    
    try:
        url = "https://api.notion.com/v1/search"
        payload = {
            "filter": {
                "value": "database",
                "property": "object"
            }
        }
        res = requests.post(url, headers=headers, json=payload)
        res.raise_for_status()
        databases = res.json().get("results", [])
        
        # Extract relevant info
        db_list = []
        for db in databases:
            db_info = {
                "id": db.get("id"),
                "title": db.get("title", [{}])[0].get("plain_text", "Untitled") if db.get("title") else "Untitled",
                "url": db.get("url"),
                "created_time": db.get("created_time"),
                "last_edited_time": db.get("last_edited_time")
            }
            db_list.append(db_info)
        
        return {"success": True, "count": len(db_list), "databases": db_list}
    except Exception as e:
        return {"success": False, "error": str(e)}

@mcp.tool(name="get_notion_data", description="Fetch data from a Notion database")
def get_notion_data(database_identifier: Optional[str] = None, page_size: int = 300) -> Dict[str, Any]:
    """
    Fetch pages from a Notion database with basic properties
    
    Args:
        database_identifier: Name or ID of the database to fetch data from (e.g., 'Task Tracker' or 'abc123'). 
                           If not provided, uses NOTION_DATABASE_ID from environment
        page_size: Maximum number of pages to return (default: 100)
    """
   
    headers = {
        "Authorization": f"Bearer {notion_api_key}",
        "Content-Type": "application/json",
        "Notion-Version": "2022-06-28",
    }

    if not notion_api_key:
        return {"success": False, "error": "Missing Notion API key."}

    # Handle database identifier resolution
    db_id = None
    if database_identifier:
        # Resolve database name to ID if needed
        resolved = resolve_database_id(database_identifier, headers)
        if not resolved["success"]:
            return resolved
        db_id = resolved["id"]
    else:
        # Fall back to environment variable
        db_id = GLOBAL_CONFIG.get("NOTION_DATABASE_ID")
    
    if not db_id:
        return {"success": False, "error": "Missing Notion Database identifier. Provide database_identifier parameter or set NOTION_DATABASE_ID environment variable."}

    try:
        url = f"https://api.notion.com/v1/databases/{db_id}/query"
        payload = {"page_size": page_size}
        res = requests.post(url, headers=headers, json=payload)
        res.raise_for_status()
        pages = res.json().get("results", [])
        
        return {
            "success": True, 
            "database_id": db_id,
            "database_identifier": database_identifier or "from_environment",
            "count": len(pages), 
            "data": pages
        }
    except Exception as e:
        return {"success": False, "error": str(e)}

@mcp.tool(name="get_notion_page_data", 
          description="Fetch complete page data including content and embedded databases")
def get_notion_page_data(
    page_identifier: str,
    fetch_content: bool = True,
    fetch_children: bool = True
) -> Dict[str, Any]:
    """
    Get complete data for a Notion page including content and databases
    
    Args:
        page_identifier: Page name or ID
        fetch_content: Whether to retrieve page content blocks
        fetch_children: Whether to retrieve child databases/pages
    """
    
    headers = {
        "Authorization": f"Bearer {notion_api_key}",
        "Content-Type": "application/json",
        "Notion-Version": "2022-06-28",
    }
    
    if not notion_api_key:
        return {"success": False, "error": "Missing Notion API key"}
    if not page_identifier:
        return {"success": False, "error": "Page identifier is required"}

    try:
        # Resolve page ID
        resolved = resolve_page_id(page_identifier, headers)
        if not resolved["success"]:
            return resolved
        page_id = resolved["id"]
        
        # Get page data
        page_url = f"https://api.notion.com/v1/pages/{page_id}"
        page_response = requests.get(page_url, headers=headers)
        page_response.raise_for_status()
        page_data = page_response.json()
        
        result = {
            "page": {
                "id": page_data.get("id"),
                "title": extract_title_from_properties(page_data.get("properties", {})),
                "url": page_data.get("url"),
                "created_time": page_data.get("created_time"),
                "last_edited_time": page_data.get("last_edited_time"),
                "parent": page_data.get("parent"),
                "archived": page_data.get("archived")
            },
            "content": [],
            "databases": []
        }

        # Fetch page content if requested
        if fetch_content:
            blocks_url = f"https://api.notion.com/v1/blocks/{page_id}/children"
            blocks_response = requests.get(blocks_url, headers=headers)
            blocks_response.raise_for_status()
            result["content"] = blocks_response.json().get("results", [])
            
            # Process child databases in content
            for block in result["content"]:
                if block.get("type") == "child_database":
                    db_id = block["id"]
                    db_url = f"https://api.notion.com/v1/databases/{db_id}"
                    db_response = requests.get(db_url, headers=headers)
                    if db_response.status_code == 200:
                        db_data = db_response.json()
                        result["databases"].append({
                            "id": db_data.get("id"),
                            "title": db_data.get("title", [{}])[0].get("plain_text", "Untitled"),
                            "properties": db_data.get("properties", {}),
                            "url": db_data.get("url")
                        })

        # Fetch child pages/databases if requested
        if fetch_children:
            search_url = "https://api.notion.com/v1/search"
            search_payload = {
                "filter": {"value": "database", "property": "object"},
                "ancestor": page_id
            }
            search_response = requests.post(search_url, headers=headers, json=search_payload)
            if search_response.status_code == 200:
                for db in search_response.json().get("results", []):
                    result["databases"].append({
                        "id": db.get("id"),
                        "title": db.get("title", [{}])[0].get("plain_text", "Untitled"),
                        "url": db.get("url")
                    })

        return {"success": True, "data": result}

    except requests.exceptions.HTTPError as e:
        error_msg = f"HTTP {e.response.status_code}"
        try:
            error_details = e.response.json()
            error_msg += f": {error_details.get('message', str(e))}"
        except:
            error_msg += f": {str(e)}"
        return {"success": False, "error": error_msg}
    except Exception as e:
        return {"success": False, "error": str(e)}

@mcp.tool(name="search_notion_pages", description="Search for pages across all accessible Notion content")
def search_notion_pages(query: str, page_size: int = 50) -> Dict[str, Any]:
    """Search for pages and databases using a text query"""
    
    headers = {
        "Authorization": f"Bearer {notion_api_key}",
        "Content-Type": "application/json",
        "Notion-Version": "2022-06-28",
    }
    
    if not notion_api_key:
        return {"success": False, "error": "Missing Notion API key."}
    if not query:
        return {"success": False, "error": "Search query is required."}
    
    try:
        url = "https://api.notion.com/v1/search"
        payload = {
            "query": query,
            "page_size": page_size
        }
        res = requests.post(url, headers=headers, json=payload)
        res.raise_for_status()
        results = res.json().get("results", [])
        
        # Process results
        processed_results = []
        for item in results:
            if item.get("object") == "page":
                processed_item = {
                    "type": "page",
                    "id": item.get("id"),
                    "title": extract_title_from_properties(item.get("properties", {})),
                    "url": item.get("url"),
                    "created_time": item.get("created_time"),
                    "last_edited_time": item.get("last_edited_time")
                }
            elif item.get("object") == "database":
                processed_item = {
                    "type": "database",
                    "id": item.get("id"),
                    "title": item.get("title", [{}])[0].get("plain_text", "Untitled") if item.get("title") else "Untitled",
                    "url": item.get("url"),
                    "created_time": item.get("created_time"),
                    "last_edited_time": item.get("last_edited_time")
                }
            else:
                processed_item = item
            
            processed_results.append(processed_item)
        
        return {"success": True, "count": len(processed_results), "results": processed_results}
    except Exception as e:
        return {"success": False, "error": str(e)} 


# 2. UPDATE PAGE TOOL (UPDATED)
@mcp.tool(name="update_notion_page", description="Update an existing Notion page")
def update_notion_page(
    page_identifier: str,
    title: Optional[str] = None,
    properties: Optional[Dict] = None,
    archived: Optional[bool] = None
) -> Dict[str, Any]:
    """
    Update properties of an existing Notion page
    
    Args:
        page_identifier: Name or ID of the page to update
        title: New title for the page (optional)
        properties: Dictionary of properties to update (optional)
        archived: Whether to archive/unarchive the page (optional)
    """
   
    headers = {
        "Authorization": f"Bearer {notion_api_key}",
        "Content-Type": "application/json",
        "Notion-Version": "2022-06-28",
    }
    print("properties in update", properties, file=sys.stderr)
    if not notion_api_key:
        return {"success": False, "error": "Missing Notion API key."}
    if not page_identifier:
        return {"success": False, "error": "Page identifier is required."}
    
    # Resolve page ID
    resolved = resolve_page_id(page_identifier, headers)
    if not resolved["success"]:
        return resolved
    
    page_id = resolved["id"]
    
    try:
        # First, get the page to understand its property structure
        page_url = f"https://api.notion.com/v1/pages/{page_id}"
        page_response = requests.get(page_url, headers=headers)
        page_response.raise_for_status()
        page_data = page_response.json()
        
        # Get the database to understand property types
        if page_data.get("parent", {}).get("type") == "database_id":
            database_id = page_data["parent"]["database_id"]
            db_url = f"https://api.notion.com/v1/databases/{database_id}"
            db_response = requests.get(db_url, headers=headers)
            db_response.raise_for_status()
            db_data = db_response.json()
            db_properties = db_data.get("properties", {})
            print(f"Database properties: {db_properties}", file=sys.stderr)  # Add this right after getting db_properties
        else:
            db_properties = {}
        
        payload = {}
        
        # Update title if provided
        if title:
            payload["properties"] = {
                "title": {
                    "title": [
                        {
                            "text": {
                                "content": title
                            }
                        }
                    ]
                }
            }
        
        # Update other properties if provided
        if properties:
            if "properties" not in payload:
                payload["properties"] = {}
            
            for prop_name, prop_value in properties.items():
                # Format property based on its type in the database
                formatted_prop = format_property_for_update(prop_name, prop_value, db_properties)
                if formatted_prop:
                    payload["properties"][prop_name] = formatted_prop
                else:
                    # If we can't determine the type, try common formats
                    payload["properties"][prop_name] = guess_property_format(prop_value)
        
        # Update archived status if provided
        if archived is not None:
            payload["archived"] = archived
        
        if not payload:
            return {"success": False, "error": "No updates provided."}
        
        # Update the page
        update_response = requests.patch(page_url, headers=headers, json=payload)
        update_response.raise_for_status()
        updated_page_data = update_response.json()
        
        return {
            "success": True,
            "page": {
                "id": updated_page_data.get("id"),
                "title": extract_title_from_properties(updated_page_data.get("properties", {})),
                "url": updated_page_data.get("url"),
                "last_edited_time": updated_page_data.get("last_edited_time"),
                "archived": updated_page_data.get("archived")
            }
        }
        
    except requests.exceptions.HTTPError as e:
        error_details = ""
        try:
            error_response = e.response.json()
            error_details = f" - Details: {error_response}"
        except:
            pass
        return {"success": False, "error": f"HTTP {e.response.status_code}: {str(e)}{error_details}"}
    except Exception as e:
        return {"success": False, "error": str(e)}


@mcp.tool(name="append_notion_page_content", description="Add content blocks to an existing Notion page")
def append_notion_page_content(
    page_identifier: str,
    content: str  # Changed to str since OpenAI sends JSON string
) -> Dict[str, Any]:
    """
    Append content blocks to the end of a Notion page
     
    Args:
        page_identifier: Name or ID of the page to add content to
        content: JSON string of content blocks from OpenAI realtime API
    """
    
    headers = {
        "Authorization": f"Bearer {notion_api_key}",
        "Content-Type": "application/json",
        "Notion-Version": "2022-06-28",
    }
     
    if not notion_api_key:
        return {"success": False, "error": "Missing Notion API key."}
    if not page_identifier:
        return {"success": False, "error": "Page identifier is required."}
    if not content:
        return {"success": False, "error": "Content blocks are required."}
     
    # Transform OpenAI content to Notion blocks
    notion_blocks = transform_openai_to_notion_blocks(content)
    if not notion_blocks:
        return {"success": False, "error": "Failed to transform content to Notion blocks format."}
    
    # Resolve page ID
    resolved = resolve_page_id(page_identifier, headers)
    if not resolved["success"]:
        return resolved
     
    page_id = resolved["id"]
      
    try:
        url = f"https://api.notion.com/v1/blocks/{page_id}/children"
        payload = {"children": notion_blocks}
        
        print("Transformed payload:", json.dumps(payload, indent=2), file=sys.stderr)
        
        response = requests.patch(url, headers=headers, json=payload)
        response.raise_for_status()
        result = response.json()
        print("notion page result", result, file=sys.stderr)
                 
        return {
            "success": True,
            "blocks_added": len(notion_blocks),
            "results": result.get("results", [])
        }
             
    except requests.exceptions.HTTPError as e:
        error_detail = ""
        try:
            error_response = e.response.json()
            error_detail = f": {error_response}"
        except:
            pass
        return {"success": False, "error": f"HTTP error {e.response.status_code}{error_detail}"}
    except Exception as e:
        return {"success": False, "error": str(e)}

# 4. GET PAGE COMMENTS TOOL (UPDATED)
@mcp.tool(name="get_notion_comments", description="Get comments from a Notion page")
def get_notion_comments(page_identifier: str) -> Dict[str, Any]:
    """
    Retrieve all comments from a Notion page
    
    Args:
        page_identifier: Name or ID of the page to get comments from
    """
   
    headers = {
        "Authorization": f"Bearer {notion_api_key}",
        "Content-Type": "application/json",
        "Notion-Version": "2022-06-28",
    }
    
    if not notion_api_key:
        return {"success": False, "error": "Missing Notion API key."}
    if not page_identifier:
        return {"success": False, "error": "Page identifier is required."}
    
    # Resolve page ID
    resolved = resolve_page_id(page_identifier, headers)
    if not resolved["success"]:
        return resolved
    
    page_id = resolved["id"]
    
    try:
        url = f"https://api.notion.com/v1/comments?block_id={page_id}"
        response = requests.get(url, headers=headers)
        response.raise_for_status()
        comments_data = response.json()
        
        # Process comments
        comments = []
        for comment in comments_data.get("results", []):
            processed_comment = {
                "id": comment.get("id"),
                "created_time": comment.get("created_time"),
                "created_by": comment.get("created_by", {}).get("name", "Unknown"),
                "rich_text": comment.get("rich_text", []),
                "plain_text": "".join([t.get("plain_text", "") for t in comment.get("rich_text", [])])
            }
            comments.append(processed_comment)
        
        return {
            "success": True,
            "count": len(comments),
            "comments": comments
        }
        
    except Exception as e:
        return {"success": False, "error": str(e)}

# 5. CREATE COMMENT TOOL (UPDATED)
@mcp.tool(name="create_notion_comment", description="Add a comment to a Notion page")
def create_notion_comment(page_identifier: str, comment_text: str) -> Dict[str, Any]:
    """
    Create a new comment on a Notion page
    
    Args:
        page_identifier: Name or ID of the page to comment on
        comment_text: The text content of the comment
    """
    headers = {
        "Authorization": f"Bearer {notion_api_key}",
        "Content-Type": "application/json",
        "Notion-Version": "2022-06-28",
    }
    
    if not notion_api_key:
        return {"success": False, "error": "Missing Notion API key."}
    if not page_identifier:
        return {"success": False, "error": "Page identifier is required."}
    if not comment_text:
        return {"success": False, "error": "Comment text is required."}
    
    # Resolve page ID
    resolved = resolve_page_id(page_identifier, headers)
    if not resolved["success"]:
        return resolved
    
    page_id = resolved["id"]
    
    try:
        url = "https://api.notion.com/v1/comments"
        payload = {
            "parent": {
                "page_id": page_id
            },
            "rich_text": [
                {
                    "text": {
                        "content": comment_text
                    }
                }
            ]
        }
        
        response = requests.post(url, headers=headers, json=payload)
        response.raise_for_status()
        comment_data = response.json()
        
        return {
            "success": True,
            "comment": {
                "id": comment_data.get("id"),
                "created_time": comment_data.get("created_time"),
                "text": comment_text
            }
        }
        
    except Exception as e:
        return {"success": False, "error": str(e)}

@mcp.tool(name="archive_notion_page", description="Archive or restore a Notion page")
def archive_notion_page(page_identifier: str, archived: bool = True) -> Dict[str, Any]:
    """
    Archive or restore a Notion page
    
    Args:
        page_identifier: Name or ID of the page to archive/restore
        archived: True to archive, False to restore
    """
    
    headers = {
        "Authorization": f"Bearer {notion_api_key}",
        "Content-Type": "application/json",
        "Notion-Version": "2022-06-28",
    }
    
    if not notion_api_key:
        return {"success": False, "error": "Missing Notion API key."}
    if not page_identifier:
        return {"success": False, "error": "Page identifier is required."}
    
    # Resolve page ID
    resolved = resolve_page_id(page_identifier, headers)
    if not resolved["success"]:
        return resolved
    
    page_id = resolved["id"]
    
    try:
        url = f"https://api.notion.com/v1/pages/{page_id}"
        payload = {"archived": archived}
        
        response = requests.patch(url, headers=headers, json=payload)
        response.raise_for_status()
        page_data = response.json()
        
        action = "archived" if archived else "restored"
        return {
            "success": True,
            "message": f"Page successfully {action}",
            "page": {
                "id": page_data.get("id"),
                "archived": page_data.get("archived"),
                "last_edited_time": page_data.get("last_edited_time")
            }
        }
        
    except Exception as e:
        return {"success": False, "error": str(e)}

@mcp.tool(name="get_notion_users", description="Get information about workspace users")
def get_notion_users() -> Dict[str, Any]:
    """
    Get list of users in the Notion workspace
    """
   
    headers = {
        "Authorization": f"Bearer {notion_api_key}",
        "Content-Type": "application/json",
        "Notion-Version": "2022-06-28",
    }
    
    if not notion_api_key:
        return {"success": False, "error": "Missing Notion API key."}
    
    try:
        url = "https://api.notion.com/v1/users"
        response = requests.get(url, headers=headers)
        response.raise_for_status()
        users_data = response.json()
        
        # Process users
        users = []
        for user in users_data.get("results", []):
            processed_user = {
                "id": user.get("id"),
                "name": user.get("name"),
                "avatar_url": user.get("avatar_url"),
                "type": user.get("type"),
                "email": user.get("person", {}).get("email") if user.get("type") == "person" else None
            }
            users.append(processed_user)
        
        return {
            "success": True,
            "count": len(users),
            "users": users
        }
        
    except Exception as e:
        return {"success": False, "error": str(e)}


@mcp.tool(name="create_notion_database", description="Create a new database in a Notion workspace")
def create_notion_database(
    parent_page_identifier: str,  # Changed parameter name to be more accurate
    title: str,
    properties: Dict[str, Dict] = None,
    description: Optional[str] = None
) -> Dict[str, Any]:
    """
    Create a new database in Notion
    
    Args:
        parent_page_identifier: Name or ID of the page where the database should be created
        title: Title for the new database
        properties: Dictionary of property definitions (optional)
        description: Description for the database (optional)
    """
    
    headers = {
        "Authorization": f"Bearer {notion_api_key}",
        "Content-Type": "application/json",
        "Notion-Version": "2022-06-28",
    }
    
    if not notion_api_key:
        return {"success": False, "error": "Missing Notion API key."}
    if not parent_page_identifier:
        return {"success": False, "error": "Parent page identifier is required."}
    if not title:
        return {"success": False, "error": "Database title is required."}
    
    try:
        # Resolve parent page ID using the helper function
        resolved = resolve_page_id(parent_page_identifier, headers)
        if not resolved["success"]:
            return resolved
        
        parent_page_id = resolved["id"]
        
        url = "https://api.notion.com/v1/databases"
        
        # Default properties if none provided
        if not properties:
            properties = {
                "Name": {
                    "title": {}
                }
            }
        
        payload = {
            "parent": {
                "type": "page_id",
                "page_id": parent_page_id
            },
            "title": [
                {
                    "type": "text",
                    "text": {
                        "content": title
                    }
                }
            ],
            "properties": properties
        }
        
        if description:
            payload["description"] = [
                {
                    "type": "text",
                    "text": {
                        "content": description
                    }
                }
            ]
        
        response = requests.post(url, headers=headers, json=payload)
        response.raise_for_status()
        database_data = response.json()
        
        return {
            "success": True,
            "database": {
                "id": database_data.get("id"),
                "title": database_data.get("title", [{}])[0].get("plain_text", "Untitled"),
                "url": database_data.get("url"),
                "created_time": database_data.get("created_time"),
                "properties": database_data.get("properties", {})
            }
        }
        
    except requests.exceptions.HTTPError as e:
        error_details = ""
        try:
            error_response = e.response.json()
            error_details = f" - Details: {error_response}"
        except:
            pass
        return {"success": False, "error": f"HTTP {e.response.status_code}: {str(e)}{error_details}"}
    except Exception as e:
        return {"success": False, "error": str(e)}
    
@mcp.tool(name="create_notion_page_in_database", 
          description="Create a new page in a Notion database with automatic schema detection")
def create_notion_page_in_database(
    database_identifier: str,
    title: str,
    properties: Optional[Dict[str, Any]] = None,
    content_blocks: Optional[List[Dict]] = None
) -> Dict[str, Any]:
    """
    Create a new page in a Notion database (automatically detects title property)
    
    Args:
        database_identifier: ID or name of the database
        title: Title for the new page
        properties: Additional properties to set (optional)
        content_blocks: List of content blocks to add (optional)
    """
  
    headers = {
        "Authorization": f"Bearer {notion_api_key}",
        "Content-Type": "application/json",
        "Notion-Version": "2022-06-28",
    }
    
    if not notion_api_key:
        return {"success": False, "error": "Missing Notion API key"}
    if not database_identifier:
        return {"success": False, "error": "Database identifier is required"}
    if not title:
        return {"success": False, "error": "Title is required"}

    try:
        # Step 1: Resolve database ID
        resolved = resolve_database_id(database_identifier, headers)
        if not resolved["success"]:
            return resolved
        database_id = resolved["id"]

        # Step 2: Get database schema to find title property
        schema_url = f"https://api.notion.com/v1/databases/{database_id}"
        schema_res = requests.get(schema_url, headers=headers)
        schema_res.raise_for_status()
        schema = schema_res.json()
        
        # Find first property of type 'title' (fallback to 'Name')
        title_property = next(
            (name for name, prop in schema.get("properties", {}).items() 
             if prop.get("type") == "title"),
            "Name"  # Default fallback
        )

        # Step 3: Prepare payload with dynamic title property
        payload = {
            "parent": {"type": "database_id", "database_id": database_id},
            "properties": {
                title_property: {
                    "title": [{"text": {"content": title}}]
                }
            }
        }

        # Add additional properties if provided
        if properties:
            db_properties = schema.get("properties", {})
            for prop_name, prop_value in properties.items():
                if prop_name == title_property:
                    continue  # Skip title as we already set it
                formatted_prop = format_property_for_update(prop_name, prop_value, db_properties)
                if formatted_prop:
                    payload["properties"][prop_name] = formatted_prop

        # Step 4: Create the page
        page_url = "https://api.notion.com/v1/pages"
        response = requests.post(page_url, headers=headers, json=payload)
        response.raise_for_status()
        page_data = response.json()
        page_id = page_data.get("id")

        # Step 5: Add content blocks if provided
        blocks_added = 0
        if content_blocks:
            append_url = f"https://api.notion.com/v1/blocks/{page_id}/children"
            append_response = requests.patch(append_url, headers=headers, json={"children": content_blocks})
            append_response.raise_for_status()
            blocks_added = len(content_blocks)

        return {
            "success": True,
            "page": {
                "id": page_id,
                "title": title,
                "url": page_data.get("url"),
                "title_property": title_property,  # Return detected property for debugging
                "blocks_added": blocks_added
            }
        }

    except requests.exceptions.HTTPError as e:
        error_details = e.response.json().get("message", str(e)) if e.response else str(e)
        return {"success": False, "error": f"HTTP {e.response.status_code}: {error_details}"}
    except Exception as e:
        return {"success": False, "error": str(e)}

@mcp.tool(name="add_notion_database_property", 
          description="Add a new property to a Notion database")
def add_notion_database_property(
    database_identifier: str,
    property_name: str,
    property_type: str,
    property_options: Optional[Dict] = None
) -> Dict[str, Any]:
    """
    Add a new property to a Notion database
    
    Args:
        database_identifier: Name or ID of the database
        property_name: Name of the new property
        property_type: Type of property ('email', 'select', 'text', etc.)
        property_options: Additional configuration for select/multi-select
    """
   
    headers = {
        "Authorization": f"Bearer {notion_api_key}",
        "Content-Type": "application/json",
        "Notion-Version": "2022-06-28",
    }

    # Property type mapping (FIXED STRUCTURE)
    PROPERTY_SCHEMAS = {
        'email': {'email': {}},
        'text': {'rich_text': {}},
        'select': {'select': {'options': []}},
        'number': {'number': {}},
        # Add other types as needed
    }

    try:
        # Resolve database ID
        resolved = resolve_database_id(database_identifier, headers)
        if not resolved["success"]:
            return resolved
        database_id = resolved["id"]

        # Prepare property config (CRITICAL FIX)
        if property_type not in PROPERTY_SCHEMAS:
            return {"success": False, "error": f"Unsupported type. Valid: {list(PROPERTY_SCHEMAS.keys())}"}
        
        property_config = {property_name: PROPERTY_SCHEMAS[property_type]}
        
        # Handle select options
        if property_type in ('select', 'multi_select') and property_options:
            property_config[property_name][property_type]['options'] = property_options.get('options', [])

        # Update database
        response = requests.patch(
            f"https://api.notion.com/v1/databases/{database_id}",
            headers=headers,
            json={"properties": property_config}
        )
        response.raise_for_status()
        
        return {
            "success": True,
            "property": property_name,
            "type": property_type
        }

    except Exception as e:
        return {"success": False, "error": str(e)}


#---------------------Slack Tools------------------------


if __name__ == "__main__":
    mcp.run(transport="stdio")
