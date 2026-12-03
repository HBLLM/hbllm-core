"""Unit tests for action modules — logic_node."""

import pytest

from hbllm.actions.logic_node import LogicNode


class TestLogicNode:
    def test_init(self):
        node = LogicNode(node_id="logic-test")
        assert node.node_id == "logic-test"

    @pytest.mark.asyncio
    async def test_on_stop(self):
        node = LogicNode(node_id="logic-test")
        await node.on_stop()
