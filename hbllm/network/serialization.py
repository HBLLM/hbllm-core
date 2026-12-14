"""
Message serialization — converts messages to/from wire format.

Phase 1-2: Uses msgpack for fast binary serialization.
Phase 3+: Can switch to protobuf for cross-language compatibility.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import cast

# msgpack might not have stubs installed
try:
    import msgpack  # type: ignore
except ImportError:
    msgpack = None

from hbllm.network.messages import Message

logger = logging.getLogger(__name__)


class Serializer(ABC):
    """Abstract serializer for messages."""

    @abstractmethod
    def serialize(self, message: Message) -> bytes:
        """Serialize a message to bytes."""
        ...

    @abstractmethod
    def deserialize(self, data: bytes) -> Message:
        """Deserialize bytes back to a message."""
        ...


class JsonSerializer(Serializer):
    """JSON-based serialization (human-readable, good for debugging)."""

    def serialize(self, message: Message) -> bytes:
        return message.model_dump_json().encode("utf-8")

    def deserialize(self, data: bytes) -> Message:
        return Message.model_validate_json(data)


class MsgpackSerializer(Serializer):
    """
    Msgpack-based serialization (fast, compact binary format).

    Falls back to JSON if msgpack is not available.
    """

    def __init__(self) -> None:
        self._fallback = JsonSerializer()
        if msgpack is not None:
            self._has_msgpack = True
        else:
            logger.warning("msgpack not installed, falling back to JSON serialization")
            self._has_msgpack = False

    def serialize(self, message: Message) -> bytes:
        if not self._has_msgpack or msgpack is None:
            return self._fallback.serialize(message)

        data = message.model_dump(mode="json")
        return cast(bytes, msgpack.packb(data, use_bin_type=True))

    def deserialize(self, data: bytes) -> Message:
        if not self._has_msgpack or msgpack is None:
            return self._fallback.deserialize(data)

        raw = msgpack.unpackb(data, raw=False)
        return Message.model_validate(raw)


# Protobuf support (optional)
try:
    from google.protobuf import wrappers_pb2  # type: ignore

    _HAS_PROTOBUF = True
except ImportError:
    wrappers_pb2 = None  # type: ignore
    _HAS_PROTOBUF = False

_DEFAULT_MAX_WIRE_BYTES = 16 * 1024 * 1024


class ProtobufSerializer(Serializer):
    """
    Protobuf-based serialization preserving exact JSON numeric & canonical byte fidelity.

    Encodes canonical UTF-8 JSON bytes inside ``google.protobuf.BytesValue`` so large
    int64 values (``> 2**53``), ``int`` vs ``float`` distinction, and canonical v2
    signatures roundtrip losslessly without ``google.protobuf.Struct`` double rounding.
    """

    def __init__(
        self,
        *,
        allow_json_fallback: bool = False,
        max_bytes: int = _DEFAULT_MAX_WIRE_BYTES,
    ) -> None:
        self._max_bytes = max(1, int(max_bytes))
        self._fallback = JsonSerializer()
        if _HAS_PROTOBUF and wrappers_pb2 is not None:
            self._has_protobuf = True
        elif allow_json_fallback:
            logger.warning("protobuf not installed, falling back to explicit JSON serialization")
            self._has_protobuf = False
        else:
            raise RuntimeError(
                "protobuf package is required for ProtobufSerializer "
                "(pass allow_json_fallback=True for explicit JSON fallback)"
            )

    def serialize(self, message: Message) -> bytes:
        if not self._has_protobuf or wrappers_pb2 is None:
            raw = self._fallback.serialize(message)
            if len(raw) > self._max_bytes:
                raise ValueError(f"Serialized message exceeds max_bytes={self._max_bytes}")
            return raw

        raw_json = message.model_dump_json().encode("utf-8")
        if len(raw_json) > self._max_bytes:
            raise ValueError(f"Serialized message exceeds max_bytes={self._max_bytes}")
        envelope = wrappers_pb2.BytesValue(value=raw_json)
        return bytes(envelope.SerializeToString())

    def deserialize(self, data: bytes) -> Message:
        if len(data) > self._max_bytes:
            raise ValueError(f"Serialized payload exceeds max_bytes={self._max_bytes}")
        if not self._has_protobuf or wrappers_pb2 is None:
            return self._fallback.deserialize(data)

        envelope = wrappers_pb2.BytesValue()
        envelope.ParseFromString(data)
        raw_json = bytes(envelope.value)
        if not raw_json or len(raw_json) > self._max_bytes:
            raise ValueError("Invalid or oversized protobuf BytesValue message payload")
        return Message.model_validate_json(raw_json)


def get_serializer(format_name: str = "json") -> Serializer:
    """Factory function to get a serializer by format name."""
    if format_name == "msgpack":
        return MsgpackSerializer()
    if format_name == "protobuf":
        return ProtobufSerializer()
    return JsonSerializer()
