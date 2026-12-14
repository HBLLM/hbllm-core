"""LA-15 & LA-16: Verify Docker Rust wheel fail-fast build & Helm port alignment."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

from hbllm.native.registry import NativeAccelerationRegistry

ROOT = Path(__file__).resolve().parents[3]


def test_la15_dockerfile_builds_all_crates_fail_fast_and_verifies_runtime_imports() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")

    # Fail-fast shell flags & manifest presence check (no silent skipping of missing Cargo.toml)
    assert "RUN set -eu;" in dockerfile
    assert 'if [ ! -f "$crate/Cargo.toml" ]' in dockerfile
    assert "|| exit 1" in dockerfile
    assert '"$wheel_count" -ne 10' in dockerfile

    # Crate directory list matches actual rust/* Cargo.toml crates
    expected_crate_dirs = sorted(
        f"rust/{p.parent.name}" for p in (ROOT / "rust").glob("*/Cargo.toml")
    )
    assert len(expected_crate_dirs) == 10
    for crate_dir in expected_crate_dirs:
        assert crate_dir in dockerfile

    # Stage 3 verifies runtime import + NativeAccelerationRegistry 10/10 availability
    for _, mod_name, _ in NativeAccelerationRegistry.REGISTERED_CRATES:
        assert mod_name in dockerfile
    assert "NativeAccelerationRegistry" in dockerfile


def test_la16_helm_service_port_override_preserves_listener_and_probe_alignment() -> None:
    values = yaml.safe_load((ROOT / "helm" / "hbllm" / "values.yaml").read_text(encoding="utf-8"))
    svc_tmpl = (ROOT / "helm" / "hbllm" / "templates" / "service.yaml").read_text(encoding="utf-8")
    dep_tmpl = (ROOT / "helm" / "hbllm" / "templates" / "deployment.yaml").read_text(
        encoding="utf-8"
    )
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")

    default_target_port = int(values["service"]["targetPort"])
    assert int(values["service"]["port"]) == 8000
    assert default_target_port == 8000
    assert "8000" in dockerfile

    # Service routes service.port -> named port "http" on Pod
    assert "port: {{ .Values.service.port }}" in svc_tmpl
    assert "targetPort: http" in svc_tmpl

    # Deployment binds containerPort & uvicorn --port to targetPort (independent of service.port!)
    assert re.search(r"containerPort:\s*\{\{\s*\.Values\.service\.targetPort", dep_tmpl)
    assert re.search(r"--port[\s\S]{0,80}\.Values\.service\.targetPort", dep_tmpl)
    assert "containerPort: {{ .Values.service.port }}" not in dep_tmpl
    assert (
        "port: http" in dep_tmpl
    )  # liveness & readiness probes resolve via named containerPort http
