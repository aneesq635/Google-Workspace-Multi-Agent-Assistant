import os
import sys
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional
from fastmcp import FastMCP

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from shared.google_client import _get_google_client
from shared.utility_functions import _find_calendar_by_name, _find_event_by_name

mcp = FastMCP('Google Calendar Server')

@mcp.tool(name="get_calendar_list", description="Get list of all calendars accessible to the user")
def get_calendar_list(
) -> Dict[str, Any]:
    """Get list of all calendars accessible to the user"""
    calendar_client = _get_google_client()
    if not calendar_client:
        return {"success": False, "error": "Calendar client not initialized"}
    
    try:
        calendar_client.refresh_token_if_needed()
        
        calendars_result = calendar_client.calendar.calendarList().list().execute()
        calendars = calendars_result.get('items', [])
        
        formatted_calendars = []
        for calendar in calendars:
            formatted_calendars.append({
                "id": calendar.get('id'),
                "summary": calendar.get('summary'),
                "description": calendar.get('description', ''),
                "primary": calendar.get('primary', False),
                "access_role": calendar.get('accessRole'),
                "color": calendar.get('backgroundColor'),
                "selected": calendar.get('selected', False)
            })
        
        return {
            "success": True,
            "data": {
                "calendars": formatted_calendars,
                "total_count": len(formatted_calendars)
            }
        }
    except Exception as e:
        return {"success": False, "error": str(e)}

@mcp.tool(name="list_calendar_events", description="List events from calendar with optional time range and filters")
def list_calendar_events(
    calendar_name_or_id: str = 'primary',
    time_min: str = None,
    time_max: str = None,
    max_results: int = 250,
    single_events: bool = True,
    order_by: str = 'startTime',
) -> Dict[str, Any]:
    """
    List events from a calendar
    
    Args:
        calendar_name_or_id: Calendar name or ID ('primary' for main calendar, or calendar name like 'Work', 'Personal')
        time_min: Lower bound (RFC3339 timestamp, e.g., '2024-01-01T00:00:00Z')
        time_max: Upper bound (RFC3339 timestamp)
        max_results: Maximum number of events to return (1-2500)
        single_events: Whether to expand recurring events
        order_by: Order results by 'startTime' or 'updated'
    """
    calendar_client = _get_google_client()
    if not calendar_client:
        return {"success": False, "error": "Calendar client not initialized"}

    try:
        calendar_client.refresh_token_if_needed()
        
        # Find the actual calendar ID based on name or use provided ID
        calendar_id = _find_calendar_by_name(calendar_client, calendar_name_or_id)
        
        # If no time range specified, default to next 30 days
        if not time_min:
            time_min = datetime.utcnow().isoformat() + 'Z'
        if not time_max:
            time_max = (datetime.utcnow() + timedelta(days=30)).isoformat() + 'Z'

        events_result = calendar_client.calendar.events().list(
            calendarId=calendar_id,
            timeMin=time_min,
            timeMax=time_max,
            maxResults=max_results,
            singleEvents=single_events,
            orderBy=order_by
        ).execute()

        events = events_result.get('items', [])

        formatted_events = []
        for event in events:
            start = event['start'].get('dateTime', event['start'].get('date'))
            end = event['end'].get('dateTime', event['end'].get('date'))
            
            formatted_events.append({
                "id": event.get('id'),
                "summary": event.get('summary', 'No title'),
                "description": event.get('description', ''),
                "start": start,
                "end": end,
                "location": event.get('location', ''),
                "status": event.get('status'),
                "html_link": event.get('htmlLink')
            })

        return {
            "success": True,
            "data": {
                "events": formatted_events,
                "total_count": len(formatted_events),
                "calendar_name_or_id": calendar_name_or_id,
                "resolved_calendar_id": calendar_id,
                "time_range": {
                    "start": time_min,
                    "end": time_max
                }
            }
        }
    except Exception as e:
        return {"success": False, "error": f"Failed to list events: {str(e)}"}

@mcp.tool(name="create_calendar_event", description="Create a new calendar event")
def create_calendar_event(
    summary: str,
    start_time: str,
    end_time: str,
    calendar_name_or_id: str = 'primary',
    description: str = '',
    location: str = '',
    attendees: List[str] = None,
    timezone: str = 'UTC',
    all_day: bool = False,
    recurrence: List[str] = None,
    reminders: Dict[str, Any] = None,
) -> Dict[str, Any]:
    """
    Create a new calendar event
    
    Args:
        summary: Event title
        start_time: Start time (ISO format: '2024-01-01T10:00:00' or '2024-01-01' for all-day)
        end_time: End time (ISO format)
        calendar_name_or_id: Calendar name or ID to create event in (e.g., 'Work', 'Personal', or direct ID)
        description: Event description
        location: Event location
        attendees: List of email addresses
        timezone: Timezone (e.g., 'America/New_York', 'UTC')
        all_day: Whether this is an all-day event
        recurrence: List of RRULE strings for recurring events
        reminders: Reminder settings {'useDefault': True} or {'overrides': [{'method': 'email', 'minutes': 30}]}
    """
    calendar_client = _get_google_client()
    if not calendar_client:
        return {"success": False, "error": "Calendar client not initialized"}

    try:
        calendar_client.refresh_token_if_needed()
        
        # Find the actual calendar ID based on name or use provided ID
        calendar_id = _find_calendar_by_name(calendar_client, calendar_name_or_id)

        # Prepare event data
        event = {
            'summary': summary,
            'description': description,
            'location': location,
        }

        # Handle start and end times
        if all_day:
            event['start'] = {'date': start_time.split('T')[0]}
            event['end'] = {'date': end_time.split('T')[0]}
        else:
            event['start'] = {
                'dateTime': start_time,
                'timeZone': timezone
            }
            event['end'] = {
                'dateTime': end_time,
                'timeZone': timezone
            }

        # Add attendees if provided
        if attendees:
            event['attendees'] = [{'email': email} for email in attendees]

        # Add recurrence if provided
        if recurrence:
            event['recurrence'] = recurrence

        # Add reminders
        if reminders:
            event['reminders'] = reminders
        else:
            event['reminders'] = {'useDefault': True}

        # Create the event
        created_event = calendar_client.calendar.events().insert(
            calendarId=calendar_id,
            body=event
        ).execute()

        return {
            "success": True,
            "data": {
                "event_id": created_event.get('id'),
                "html_link": created_event.get('htmlLink'),
                "summary": created_event.get('summary'),
                "start": created_event['start'],
                "end": created_event['end'],
                "status": created_event.get('status'),
                "created": created_event.get('created'),
                "calendar_name_or_id": calendar_name_or_id,
                "resolved_calendar_id": calendar_id
            }
        }
    except Exception as e:
        return {"success": False, "error": f"Failed to create event: {str(e)}"}


@mcp.tool(name="update_calendar_event", description="Update an existing calendar event")
def update_calendar_event(
    event_name_or_id: str,
    calendar_name_or_id: str = 'primary',
    summary: str = None,
    description: str = None,
    start_time: str = None,
    end_time: str = None,
    location: str = None,
    attendees: List[str] = None,
    timezone: str = None,
    status: str = None,
) -> Dict[str, Any]:
    """
    Update an existing calendar event
    
    Args:
        event_name_or_id: Event name/summary or ID to update
        calendar_name_or_id: Calendar name or ID containing the event
        summary: New event title
        description: New event description
        start_time: New start time (ISO format)
        end_time: New end time (ISO format)
        location: New event location
        attendees: New list of attendee emails
        timezone: New timezone
        status: New status ('confirmed', 'tentative', 'cancelled')
    """
    calendar_client = _get_google_client()
    if not calendar_client:
        return {"success": False, "error": "Calendar client not initialized"}
    
    try:
        calendar_client.refresh_token_if_needed()
        
        # Resolve calendar and event IDs
        calendar_id = _find_calendar_by_name(calendar_client, calendar_name_or_id)
        event_id = _find_event_by_name(calendar_client, calendar_id, event_name_or_id)
        
        # First, get the current event
        current_event = calendar_client.calendar.events().get(
            calendarId=calendar_id,
            eventId=event_id
        ).execute()
        
        # Update only the fields that are provided
        if summary is not None:
            current_event['summary'] = summary
        if description is not None:
            current_event['description'] = description
        if location is not None:
            current_event['location'] = location
        if status is not None:
            current_event['status'] = status
        
        # Update times if provided
        if start_time is not None:
            if 'T' in start_time:  # DateTime
                current_event['start'] = {
                    'dateTime': start_time,
                    'timeZone': timezone or current_event['start'].get('timeZone', 'UTC')
                }
            else:  # Date only (all-day)
                current_event['start'] = {'date': start_time}
        
        if end_time is not None:
            if 'T' in end_time:  # DateTime
                current_event['end'] = {
                    'dateTime': end_time,
                    'timeZone': timezone or current_event['end'].get('timeZone', 'UTC')
                }
            else:  # Date only (all-day)
                current_event['end'] = {'date': end_time}
        
        # Update attendees if provided
        if attendees is not None:
            current_event['attendees'] = [{'email': email} for email in attendees]
        
        # Update the event
        updated_event = calendar_client.calendar.events().update(
            calendarId=calendar_id,
            eventId=event_id,
            body=current_event
        ).execute()
        
        return {
            "success": True,
            "data": {
                "event_id": updated_event.get('id'),
                "html_link": updated_event.get('htmlLink'),
                "summary": updated_event.get('summary'),
                "start": updated_event['start'],
                "end": updated_event['end'],
                "status": updated_event.get('status'),
                "updated": updated_event.get('updated'),
                "calendar_name_or_id": calendar_name_or_id,
                "resolved_calendar_id": calendar_id,
                "event_name_or_id": event_name_or_id,
                "resolved_event_id": event_id
            }
        }
    except Exception as e:
        return {"success": False, "error": f"Failed to update event: {str(e)}"}
    
@mcp.tool(name="get_calendar_event", description="Get details of a specific calendar event")
def get_calendar_event(
    event_name_or_id: str,
    calendar_name_or_id: str = 'primary',
) -> Dict[str, Any]:
    """
    Get detailed information about a specific calendar event
    
    Args:
        event_name_or_id: Event name/summary or ID to retrieve
        calendar_name_or_id: Calendar name or ID containing the event
    """
    calendar_client = _get_google_client()
    if not calendar_client:
        return {"success": False, "error": "Calendar client not initialized"}
    
    try:
        calendar_client.refresh_token_if_needed()
        
        # Resolve calendar and event IDs
        calendar_id = _find_calendar_by_name(calendar_client, calendar_name_or_id)
        event_id = _find_event_by_name(calendar_client, calendar_id, event_name_or_id)
        
        event = calendar_client.calendar.events().get(
            calendarId=calendar_id,
            eventId=event_id
        ).execute()
        
        start = event['start'].get('dateTime', event['start'].get('date'))
        end = event['end'].get('dateTime', event['end'].get('date'))
        
        formatted_event = {
            "id": event.get('id'),
            "summary": event.get('summary', 'No title'),
            "description": event.get('description', ''),
            "start": start,
            "end": end,
            "location": event.get('location', ''),
            "attendees": [
                {
                    "email": attendee.get('email'),
                    "response_status": attendee.get('responseStatus'),
                    "display_name": attendee.get('displayName'),
                    "organizer": attendee.get('organizer', False)
                }
                for attendee in event.get('attendees', [])
            ],
            "creator": event.get('creator', {}),
            "organizer": event.get('organizer', {}),
            "status": event.get('status'),
            "html_link": event.get('htmlLink'),
            "created": event.get('created'),
            "updated": event.get('updated'),
            "recurring": event.get('recurringEventId') is not None,
            "recurrence": event.get('recurrence', []),
            "reminders": event.get('reminders', {}),
            "visibility": event.get('visibility'),
            "transparency": event.get('transparency'),
            "calendar_name_or_id": calendar_name_or_id,
            "resolved_calendar_id": calendar_id,
            "event_name_or_id": event_name_or_id,
            "resolved_event_id": event_id
        }
        
        return {
            "success": True,
            "data": formatted_event
        }
    except Exception as e:
        return {"success": False, "error": f"Failed to get event: {str(e)}"}
@mcp.tool(name="delete_calendar_event", description="Delete a calendar event")
def delete_calendar_event(
    event_name_or_id: str,
    calendar_name_or_id: str = 'primary',
) -> Dict[str, Any]:
    """
    Delete a calendar event
    
    Args:
        event_name_or_id: Event name/summary or ID to delete
        calendar_name_or_id: Calendar name or ID containing the event
    """
    calendar_client = _get_google_client()
    if not calendar_client:
        return {"success": False, "error": "Calendar client not initialized"}
    
    try:
        calendar_client.refresh_token_if_needed()
        
        # Resolve calendar and event IDs
        calendar_id = _find_calendar_by_name(calendar_client, calendar_name_or_id)
        event_id = _find_event_by_name(calendar_client, calendar_id, event_name_or_id)
        
        # Get event details before deletion (for confirmation)
        event = calendar_client.calendar.events().get(
            calendarId=calendar_id,
            eventId=event_id
        ).execute()
        
        event_summary = event.get('summary', 'No title')
        
        # Delete the event
        calendar_client.calendar.events().delete(
            calendarId=calendar_id,
            eventId=event_id
        ).execute()
        
        return {
            "success": True,
            "data": {
                "message": f"Event '{event_summary}' deleted successfully",
                "deleted_event": {
                    "summary": event_summary,
                    "start": event['start'].get('dateTime', event['start'].get('date')),
                    "end": event['end'].get('dateTime', event['end'].get('date'))
                },
                "calendar_name_or_id": calendar_name_or_id,
                "resolved_calendar_id": calendar_id,
                "event_name_or_id": event_name_or_id,
                "resolved_event_id": event_id
            }
        }
    except Exception as e:
        return {"success": False, "error": f"Failed to delete event: {str(e)}"}

@mcp.tool(name="search_calendar_events", description="Search for events by keywords across calendars")
def search_calendar_events(
    query: str,
    calendar_name_or_id: str = 'primary',
    time_min: str = None,
    time_max: str = None,
    max_results: int = 50,
) -> Dict[str, Any]:
    """
    Search for events by keywords in title, description, or location
    
    Args:
        query: Search keywords
        calendar_name_or_id: Calendar name or ID to search in
        time_min: Lower bound for search (RFC3339 timestamp)
        time_max: Upper bound for search (RFC3339 timestamp)
        max_results: Maximum number of results to return
    """
    calendar_client = _get_google_client()
    if not calendar_client:
        return {"success": False, "error": "Calendar client not initialized"}
    
    try:
        calendar_client.refresh_token_if_needed()
        
        # Resolve calendar ID
        calendar_id = _find_calendar_by_name(calendar_client, calendar_name_or_id)
        
        # If no time range specified, search in a wider range (past 30 days to future 90 days)
        if not time_min:
            time_min = (datetime.utcnow() - timedelta(days=30)).isoformat() + 'Z'
        if not time_max:
            time_max = (datetime.utcnow() + timedelta(days=90)).isoformat() + 'Z'
        
        events_result = calendar_client.calendar.events().list(
            calendarId=calendar_id,
            timeMin=time_min,
            timeMax=time_max,
            maxResults=2500,  # Get more to filter locally
            singleEvents=True,
            orderBy='startTime',
            q=query  # Google Calendar API search
        ).execute()
        
        events = events_result.get('items', [])
        
        # Additional local filtering for better results
        query_lower = query.lower()
        filtered_events = []
        
        for event in events:
            summary = event.get('summary', '').lower()
            description = event.get('description', '').lower()
            location = event.get('location', '').lower()
            
            if (query_lower in summary or 
                query_lower in description or 
                query_lower in location):
                
                start = event['start'].get('dateTime', event['start'].get('date'))
                end = event['end'].get('dateTime', event['end'].get('date'))
                
                filtered_events.append({
                    "id": event.get('id'),
                    "summary": event.get('summary', 'No title'),
                    "description": event.get('description', ''),
                    "start": start,
                    "end": end,
                    "location": event.get('location', ''),
                    "status": event.get('status'),
                    "html_link": event.get('htmlLink')
                })
                
                if len(filtered_events) >= max_results:
                    break
        
        return {
            "success": True,
            "data": {
                "events": filtered_events,
                "total_count": len(filtered_events),
                "search_query": query,
                "calendar_name_or_id": calendar_name_or_id,
                "resolved_calendar_id": calendar_id,
                "time_range": {
                    "start": time_min,
                    "end": time_max
                }
            }
        }
    except Exception as e:
        return {"success": False, "error": f"Failed to search events: {str(e)}"}


if __name__ == '__main__':
    transport = sys.argv[1] if len(sys.argv) > 1 else 'stdio'
    mcp.run(transport=transport)
