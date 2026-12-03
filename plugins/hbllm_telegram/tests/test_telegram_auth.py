"""Fail-closed allowlist and PrincipalContext unit tests for hbllm_telegram."""

from __future__ import annotations

import asyncio

import pytest

from hbllm.hcir.types import TrustTier
from hbllm.network.bus import InProcessBus
from hbllm.network.messages import Message
from plugins.hbllm_telegram import TelegramInterfaceNode


@pytest.mark.asyncio
async def test_telegram_blocks_unauthorized_chat_by_default() -> None:
    bus = InProcessBus()
    await bus.start()
    captured: list[Message] = []

    async def capture(msg: Message) -> None:
        captured.append(msg)

    await bus.subscribe("router.query", capture)

    node = TelegramInterfaceNode(node_id="tg_secure")
    await node.run(bus)

    allowed = await node.publish_incoming("unlock front door", chat_id=999)
    assert allowed is False
    assert captured == []
    p = node.build_principal(999)
    assert p.trust_tier == TrustTier.UNTRUSTED
    assert p.role_tag == "intruder"
    await bus.stop()


@pytest.mark.asyncio
async def test_telegram_env_allowlist_and_owner_principal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TELEGRAM_OWNER_CHAT_IDS", "101")
    monkeypatch.setenv("TELEGRAM_ALLOWED_CHAT_IDS", "202,303")
    bus = InProcessBus()
    await bus.start()
    captured: list[Message] = []

    async def capture(msg: Message) -> None:
        captured.append(msg)

    await bus.subscribe("router.query", capture)

    node = TelegramInterfaceNode(node_id="tg_env")
    await node.run(bus)

    assert await node.publish_incoming("status", chat_id=101) is True
    assert await node.publish_incoming("lights on", chat_id=202) is True
    assert await node.publish_incoming("intrude", chat_id=404) is False
    await asyncio.sleep(0.05)
    assert len(captured) == 2

    owner_payload = captured[0].payload["principal"]
    assert owner_payload["role_tag"] == "owner"
    assert owner_payload["trust_tier"] == int(TrustTier.ADMIN)
    assert owner_payload["auth_method"] == "telegram_allowlist"

    member_payload = captured[1].payload["principal"]
    assert member_payload["role_tag"] == "member"
    assert member_payload["trust_tier"] == int(TrustTier.MEMBER)
    await bus.stop()
