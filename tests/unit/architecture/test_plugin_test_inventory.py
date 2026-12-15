"""LA-14: Verify every tracked plugin test module is accounted for in CI."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

EXTERNAL_SIMULATOR_MODULES = frozenset(
    {
        "plugins/highway_env_adapter/tests/test_highway_env_adapter.py",
        "plugins/metadrive_adapter/tests/test_metadrive_adapter.py",
        "plugins/mujoco_adapter/tests/test_mujoco_adapter.py",
        "plugins/multiagent_pomdp_adapter/tests/test_multiagent_pomdp_adapter.py",
    }
)


def test_la14_all_tracked_plugin_tests_classified_for_ci() -> None:
    """Every tracked plugins/**/test_*.py module must run in CI or be explicitly classified external."""
    ci_text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "pytest tests/unit/ plugins/" in ci_text

    ignored = frozenset(re.findall(r"--ignore=(plugins/[^\s\\]+)", ci_text))
    assert ignored == EXTERNAL_SIMULATOR_MODULES

    out = subprocess.check_output(
        ["git", "-C", str(ROOT), "ls-files", "plugins/**/test_*.py"],
        text=True,
    )
    tracked = {line.strip() for line in out.splitlines() if line.strip()}
    assert len(tracked) >= 85
    hermetic = tracked - ignored
    assert len(hermetic) >= 80
    assert (hermetic & EXTERNAL_SIMULATOR_MODULES) == set()
