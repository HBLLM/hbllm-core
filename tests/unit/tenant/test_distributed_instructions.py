import asyncio
import json
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from hbllm.network.bus import InProcessBus
from hbllm.network.messages import Message, MessageType, TaskAssignmentPayload
from hbllm.serving.synapse_gateway import SynapseGateway


@pytest_asyncio.fixture
async def bus():
    b = InProcessBus()
    await b.start()
    yield b
    await b.stop()


@pytest.mark.asyncio
async def test_synapse_gateway_instruction_bridging(bus):
    """Test that SynapseGateway bridges TASK_ASSIGNMENT messages from bus to WebSocket."""
    gateway = SynapseGateway(bus=bus)
    await gateway.start()

    # Mock a connected device
    mock_ws = AsyncMock()
    tenant_id, user_id, device_id = "t1", "u1", "d1"
    await gateway.connect(mock_ws, tenant_id, user_id, device_id)

    # Publish an instruction to the bus targeted at this device
    task_payload = TaskAssignmentPayload(instruction="Analyze logs").model_dump()
    instruction_msg = Message(
        type=MessageType.TASK_ASSIGNMENT,
        source_node_id="planner",
        tenant_id=tenant_id,
        user_id=user_id,
        device_id=device_id,
        topic="edge.task_assignment",
        payload=task_payload,
    )

    # The gateway should be listening to "edge.task_assignment"
    await bus.publish("edge.task_assignment", instruction_msg)
    await asyncio.sleep(0.1)  # Wait for async processing

    # Verify WebSocket received the bridged message
    assert mock_ws.send_text.called
    sent_data = json.loads(mock_ws.send_text.call_args[0][0])

    assert sent_data["type"] == "bridge_message"
    assert sent_data["msg_type"] == MessageType.TASK_ASSIGNMENT.value
    assert sent_data["payload"]["instruction"] == "Analyze logs"

    await gateway.stop()


@pytest.mark.asyncio
async def test_synapse_gateway_legacy_tool_compatibility(bus):
    """Ensure legacy tool_call format is still preserved for older clients."""
    gateway = SynapseGateway(bus=bus)
    await gateway.start()

    mock_ws = AsyncMock()
    await gateway.connect(mock_ws, "t1", "u1", "d1")

    # Legacy-style tool call
    tool_msg = Message(
        type=MessageType.QUERY,
        source_node_id="planner",
        tenant_id="t1",
        user_id="u1",
        device_id="d1",
        topic="edge.tool_call",
        payload={"tool_name": "web_search", "args": {"q": "HBLLM"}},
    )

    await bus.publish("edge.tool_call", tool_msg)
    await asyncio.sleep(0.1)

    assert mock_ws.send_text.called
    sent_data = json.loads(mock_ws.send_text.call_args[0][0])

    # Check that both new and legacy fields exist
    assert sent_data["type"] == "tool_call"  # Legacy type
    assert sent_data["tool_name"] == "web_search"
    assert sent_data["args"]["q"] == "HBLLM"
    assert "msg_type" in sent_data  # New bridge metadata also present

    await gateway.stop()
