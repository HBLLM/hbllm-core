from __future__ import annotations

import logging
import os
from collections.abc import Iterable
from typing import Any

from hbllm.hcir.kernel.normative import PrincipalContext
from hbllm.hcir.types import TrustTier
from hbllm.network.bus import InProcessBus
from hbllm.network.messages import Message, MessageType

logger = logging.getLogger("hbllm_assistant.telegram")


def _parse_chat_id_env(var_name: str) -> set[int]:
    raw = os.environ.get(var_name, "")
    ids: set[int] = set()
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        try:
            ids.add(int(tok))
        except ValueError:
            logger.warning("Ignoring non-integer Telegram chat id in %s: %r", var_name, tok)
    return ids


class TelegramInterfaceNode:
    """
    A foundational driver that intercepts external chat messages (e.g. from Telegram)
    and passes them seamlessly into the HBLLM MessageBus.
    """

    def __init__(
        self,
        node_id: str = "assistant_telegram",
        *,
        allowed_chat_ids: Iterable[int] | None = None,
        owner_chat_ids: Iterable[int] | None = None,
        allowed_user_ids: Iterable[int] | None = None,
        owner_user_ids: Iterable[int] | None = None,
    ) -> None:
        self.node_id = node_id
        self.bot_app: Any = None
        self.bus: InProcessBus | None = None
        self.owner_chat_ids: set[int] = (
            {int(cid) for cid in owner_chat_ids}
            if owner_chat_ids is not None
            else _parse_chat_id_env("TELEGRAM_OWNER_CHAT_IDS")
        )
        self.allowed_chat_ids: set[int] = (
            {int(cid) for cid in allowed_chat_ids}
            if allowed_chat_ids is not None
            else _parse_chat_id_env("TELEGRAM_ALLOWED_CHAT_IDS")
        )
        self.allowed_chat_ids.update(self.owner_chat_ids)
        self.owner_user_ids: set[int] = (
            {int(uid) for uid in owner_user_ids}
            if owner_user_ids is not None
            else _parse_chat_id_env("TELEGRAM_OWNER_USER_IDS")
        )
        self.allowed_user_ids: set[int] = (
            {int(uid) for uid in allowed_user_ids}
            if allowed_user_ids is not None
            else _parse_chat_id_env("TELEGRAM_ALLOWED_USER_IDS")
        )
        self.allowed_user_ids.update(self.owner_user_ids)

    def is_chat_authorized(self, chat_id: int) -> bool:
        """Fail-closed authorization check requiring explicit chat/owner allowlisting."""
        try:
            cid = int(chat_id)
        except (TypeError, ValueError):
            return False
        return cid in self.allowed_chat_ids or cid in self.owner_chat_ids

    def is_user_authorized(self, user_id: int | None) -> bool:
        """Enforce explicit user allowlist when configured (chat-only allowlist if unset)."""
        if not self.allowed_user_ids:
            return True
        if user_id is None:
            return False
        try:
            uid = int(user_id)
        except (TypeError, ValueError):
            return False
        return uid in self.allowed_user_ids or uid in self.owner_user_ids

    def build_principal(self, chat_id: int, *, user_id: int | None = None) -> PrincipalContext:
        """Build an authenticated ``PrincipalContext`` for a verified Telegram chat/user."""
        try:
            cid = int(chat_id)
        except (TypeError, ValueError):
            return PrincipalContext(
                principal_id="telegram:invalid",
                role_tag="intruder",
                trust_tier=TrustTier.UNTRUSTED,
                auth_method="none",
                auth_confidence=0.0,
            )
        uid: int | None = None
        if user_id is not None:
            try:
                uid = int(user_id)
            except (TypeError, ValueError):
                return PrincipalContext(
                    principal_id=f"telegram:{cid}:invalid",
                    role_tag="intruder",
                    trust_tier=TrustTier.UNTRUSTED,
                    auth_method="none",
                    auth_confidence=0.0,
                )

        if not self.is_chat_authorized(cid) or not self.is_user_authorized(uid):
            pid = f"telegram:{cid}:{uid}" if uid is not None else f"telegram:{cid}"
            return PrincipalContext(
                principal_id=pid,
                role_tag="intruder",
                trust_tier=TrustTier.UNTRUSTED,
                auth_method="none",
                auth_confidence=0.0,
            )

        pid = f"telegram:{cid}:{uid}" if uid is not None else f"telegram:{cid}"
        if cid in self.owner_chat_ids or (uid is not None and uid in self.owner_user_ids):
            return PrincipalContext(
                principal_id=pid,
                role_tag="owner",
                trust_tier=TrustTier.ADMIN,
                auth_method="telegram_allowlist",
                auth_confidence=1.0,
            )
        return PrincipalContext(
            principal_id=pid,
            role_tag="member",
            trust_tier=TrustTier.MEMBER,
            auth_method="telegram_allowlist",
            auth_confidence=0.95,
        )

    async def run(self, bus: InProcessBus) -> None:
        """
        Registers this interface onto the core MessageBus.
        """
        self.bus = bus
        logger.info(f"[{self.node_id}] Initializing Telegram comms driver...")

        # Subscribe to any outputs directed back to the user
        await bus.subscribe("sensory.output", self._handle_reply)

        # Init Telegram App
        token = os.environ.get("TELEGRAM_BOT_TOKEN")
        if not token:
            logger.warning(
                f"[{self.node_id}] TELEGRAM_BOT_TOKEN not found. Node will run in stub mode."
            )
            return

        try:
            from telegram import Update  # type: ignore
            from telegram.ext import (  # type: ignore
                Application,
                ContextTypes,
                MessageHandler,
                filters,
            )

            self.bot_app = Application.builder().token(token).build()

            async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:  # type: ignore
                if update.message and update.message.text and update.effective_chat is not None:
                    uid = update.effective_user.id if update.effective_user is not None else None
                    await self.publish_incoming(
                        update.message.text,
                        chat_id=update.effective_chat.id,
                        user_id=uid,
                    )

            self.bot_app.add_handler(
                MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message)  # type: ignore
            )

            await self.bot_app.initialize()  # type: ignore
            await self.bot_app.start()  # type: ignore
            await self.bot_app.updater.start_polling()  # type: ignore
            logger.info(f"[{self.node_id}] Telegram bot polling started.")

        except ImportError:
            logger.error("python-telegram-bot not installed. Please pip install it.")

    async def publish_incoming(
        self, text: str, chat_id: int, *, user_id: int | None = None
    ) -> bool:
        """
        Publish an incoming Telegram message to the core bus if *chat_id* and *user_id* are allowlisted.
        """
        if not self.is_chat_authorized(chat_id) or not self.is_user_authorized(user_id):
            logger.warning(
                "[%s] Blocked unauthorized Telegram message from chat_id=%s user_id=%s",
                self.node_id,
                chat_id,
                user_id,
            )
            return False
        if not self.bus:
            return False

        principal = self.build_principal(chat_id, user_id=user_id)
        payload: dict[str, Any] = {
            "text": text,
            "chat_id": chat_id,
            "principal": {
                "principal_id": principal.principal_id,
                "role_tag": principal.role_tag,
                "trust_tier": int(principal.trust_tier),
                "auth_method": principal.auth_method,
                "auth_confidence": principal.auth_confidence,
            },
        }
        if user_id is not None:
            payload["user_id"] = user_id
        msg = Message(
            topic="router.query",
            type=MessageType.EVENT,
            source_node_id=self.node_id,
            payload=payload,
        )
        await self.bus.publish("router.query", msg)
        return True

    async def _handle_reply(self, message: Message) -> None:
        """
        Push HBLLM internal replies out to authorized Telegram chats only.
        """
        if message.payload.get("target") == "telegram":
            text = message.payload.get("text")
            chat_id = message.payload.get("chat_id")
            if chat_id is None or not self.is_chat_authorized(chat_id):
                logger.warning(
                    "[%s] Blocked outbound Telegram reply to unauthorized chat_id=%s",
                    self.node_id,
                    chat_id,
                )
                return

            if self.bot_app and self.bot_app.bot and text:
                try:
                    await self.bot_app.bot.send_message(chat_id=chat_id, text=text)
                except Exception as e:
                    logger.error(f"[{self.node_id}] Failed to send telegram message: {e}")


__plugin__ = {
    "name": "telegram_node",
    "version": "0.1.0",
    "description": "Connects HBLLM back to your mobile device via Telegram BOT API.",
}


async def register(bus: Any, registry: Any = None) -> Any:
    node = TelegramInterfaceNode(node_id="user_telegram")
    await node.run(bus)
    return node
