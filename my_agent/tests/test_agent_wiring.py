"""Wiring tests: agent tree, orchestrator tools, callbacks, and MCP tool discovery."""

from __future__ import annotations

import asyncio
import unittest

from my_agent.agent import root_agent
from my_agent.callbacks import (
    after_tool_state_updater,
    before_model_guardrail,
    before_tool_guardrail,
)
from my_agent.sub_agents import calendar_agent, drive_agent, gmail_agent, notion_agent

EXPECTED_TOOL_COUNTS = {
    "gmail_agent": 11,
    "calendar_agent": 7,
    "drive_agent": 17,
    "notion_agent": 13,
}


class AgentWiringTests(unittest.TestCase):
    def test_orchestrator_has_no_tools_and_four_sub_agents(self) -> None:
        self.assertEqual(list(root_agent.tools), [])
        self.assertEqual(
            [a.name for a in root_agent.sub_agents],
            ["gmail_agent", "calendar_agent", "drive_agent", "notion_agent"],
        )

    def test_sub_agents_are_hub_and_spoke(self) -> None:
        for agent in (gmail_agent, calendar_agent, drive_agent, notion_agent):
            self.assertTrue(agent.disallow_transfer_to_peers, agent.name)
            self.assertFalse(agent.disallow_transfer_to_parent, agent.name)

    def test_callbacks_attached(self) -> None:
        self.assertIn(before_model_guardrail, root_agent.before_model_callback)
        for agent in (gmail_agent, calendar_agent, drive_agent, notion_agent):
            self.assertIn(before_model_guardrail, agent.before_model_callback)
            self.assertIn(before_tool_guardrail, agent.before_tool_callback)
            self.assertIn(after_tool_state_updater, agent.after_tool_callback)

    def test_output_keys(self) -> None:
        self.assertEqual(gmail_agent.output_key, "gmail_last_output")
        self.assertEqual(calendar_agent.output_key, "calendar_last_output")
        self.assertEqual(drive_agent.output_key, "drive_last_output")
        self.assertEqual(notion_agent.output_key, "notion_last_output")


class McpDiscoveryTests(unittest.TestCase):
    """Live stdio discovery of the 11 + 7 + 17 + 13 = 48 MCP tools."""

    def test_tool_counts(self) -> None:
        async def discover() -> dict[str, int]:
            counts: dict[str, int] = {}
            for agent in (gmail_agent, calendar_agent, drive_agent, notion_agent):
                toolset = agent.tools[0]
                try:
                    counts[agent.name] = len(await toolset.get_tools())
                finally:
                    await toolset.close()
            return counts

        self.assertEqual(asyncio.run(discover()), EXPECTED_TOOL_COUNTS)


if __name__ == "__main__":
    unittest.main()
