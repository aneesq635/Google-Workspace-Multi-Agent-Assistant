"""Specialist sub-agents (Gmail, Calendar, Drive & Docs, Notion)."""

from my_agent.sub_agents.calendar_agent import build_calendar_agent, calendar_agent
from my_agent.sub_agents.drive_agent import build_drive_agent, drive_agent
from my_agent.sub_agents.gmail_agent import build_gmail_agent, gmail_agent
from my_agent.sub_agents.notion_agent import build_notion_agent, notion_agent

__all__ = [
    "build_calendar_agent",
    "build_drive_agent",
    "build_gmail_agent",
    "build_notion_agent",
    "calendar_agent",
    "drive_agent",
    "gmail_agent",
    "notion_agent",
]
