"""Tests for the Perception Ingestion Layer (Phase 3.1)."""

from __future__ import annotations

import asyncio

import pytest

from hbllm.perception.event_log import EventLog
from hbllm.perception.reality_bus import (
    PerceptionEvent,
    PerceptionModality,
    RealityEventBus,
)


@pytest.fixture
def temp_event_log(tmp_path):
    """Provides a temporary SQLite EventLog."""
    return EventLog(data_dir=tmp_path)


@pytest.fixture
def bus():
    """Provides a RealityEventBus."""
    return RealityEventBus()


@pytest.mark.asyncio
class TestRealityEventBus:
    async def test_ingest_assigns_clocks_and_timestamps(self, bus):
        event = PerceptionEvent(event_type="test", modality=PerceptionModality.APP)
        await bus.ingest(event)

        assert event.logical_clock == 1
        assert event.ingest_timestamp > 0.0
        assert event.event_timestamp <= event.ingest_timestamp

    async def test_subscribers_receive_events(self, bus):
        received = []

        def _sub(e: PerceptionEvent):
            received.append(e)

        bus.subscribe(_sub)
        await bus.ingest(PerceptionEvent(event_type="A"))
        await bus.ingest(PerceptionEvent(event_type="B"))

        # Wait briefly for fire-and-forget sync wrapper if it were fully async,
        # but our bus fires them synchronously if they aren't coroutines.
        await asyncio.sleep(0.01)

        assert len(received) == 2
        assert received[0].logical_clock == 1
        assert received[1].logical_clock == 2

    async def test_async_subscribers(self, bus):
        received = []

        async def _async_sub(e: PerceptionEvent):
            await asyncio.sleep(0.01)
            received.append(e)

        bus.subscribe(_async_sub)
        await bus.ingest(PerceptionEvent(event_type="A"))

        # Wait for the async task to complete
        await asyncio.sleep(0.05)

        assert len(received) == 1


class TestEventLog:
    def test_append_and_replay(self, temp_event_log):
        e1 = PerceptionEvent(event_type="A", logical_clock=1)
        e2 = PerceptionEvent(event_type="B", logical_clock=2)

        temp_event_log.append(e1)
        temp_event_log.append(e2)

        replayed = list(temp_event_log.replay())
        assert len(replayed) == 2
        assert replayed[0].event_type == "A"
        assert replayed[1].event_type == "B"

    def test_get_latest_clock(self, temp_event_log):
        assert temp_event_log.get_latest_clock() == 0

        temp_event_log.append(PerceptionEvent(event_type="A", logical_clock=42))
        assert temp_event_log.get_latest_clock() == 42

    def test_idempotent_append(self, temp_event_log):
        """Test that appending the same event ID fails silently (SQLite IGNORE)."""
        e1 = PerceptionEvent(event_id="same_id", event_type="A", logical_clock=1)
        temp_event_log.append(e1)

        e2 = PerceptionEvent(event_id="same_id", event_type="B", logical_clock=2)
        temp_event_log.append(e2)

        replayed = list(temp_event_log.replay())
        assert len(replayed) == 1
        assert replayed[0].event_type == "A"
