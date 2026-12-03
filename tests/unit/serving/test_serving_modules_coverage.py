"""Unit tests for serving modules — launcher."""

from unittest.mock import MagicMock

from hbllm.serving.launcher import ServerInstance


class TestServerInstance:
    def test_init(self):
        config = MagicMock()
        instance = ServerInstance(server_name="test-server", config=config)
        assert instance is not None

    def test_summary(self):
        config = MagicMock()
        config.nodes = {}
        instance = ServerInstance(server_name="test-server", config=config)
        summary = instance.summary()
        assert isinstance(summary, str)
