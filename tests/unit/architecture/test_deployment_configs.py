"""LA-15 & LA-16: Verify Docker Rust wheel fail-fast build & Helm port alignment."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

from hbllm.native.registry import NativeAccelerationRegistry

ROOT = Path(__file__).resolve().parents[3]


def test_la15_dockerfile_builds_all_crates_fail_fast_and_verifies_runtime_imports() -> None:
    import json
    import subprocess

    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")

    # Fail-fast shell flags & manifest presence check (no silent skipping of missing Cargo.toml)
    assert "RUN set -eu;" in dockerfile
    assert 'if [ ! -f "$crate/Cargo.toml" ]' in dockerfile
    assert "|| exit 1" in dockerfile

    # Authoritative classification via `cargo metadata`:
    # - `cdylib` targets = Python extension wheels (built by Dockerfile & CI)
    # - non-`cdylib` crates = pure-Rust internal libraries / standalone binaries (zero PyO3!)
    meta = json.loads(
        subprocess.check_output(
            ["cargo", "metadata", "--no-deps", "--format-version", "1"],
            cwd=ROOT,
            text=True,
        )
    )
    extension_dirs: list[str] = []
    pure_rust_dirs: list[str] = []
    has_standalone_node_bin = False
    for pkg in meta["packages"]:
        manifest = Path(pkg["manifest_path"]).resolve()
        rel_dir = manifest.parent.relative_to(ROOT).as_posix()
        target_kinds = {kind for tgt in pkg["targets"] for kind in tgt["kind"]}
        normal_deps = {
            dep["name"] for dep in pkg["dependencies"] if dep.get("kind") in (None, "normal")
        }
        if "cdylib" in target_kinds:
            extension_dirs.append(rel_dir)
        else:
            pure_rust_dirs.append(rel_dir)
            assert "pyo3" not in normal_deps, (
                f"Pure-Rust crate {pkg['name']} ({rel_dir}) must not depend on pyo3"
            )
            if pkg["name"] == "hbllm_node" and "bin" in target_kinds:
                has_standalone_node_bin = True

    extension_dirs.sort()
    assert len(extension_dirs) == len(NativeAccelerationRegistry.REGISTERED_CRATES)
    assert has_standalone_node_bin, "Standalone hbllm_node binary target must exist"
    assert f'"$wheel_count" -ne {len(extension_dirs)}' in dockerfile

    # Extract explicit crate list from Dockerfile wheel loop and match exact `cdylib` set
    m = re.search(r"for crate in ([^;]+); do", dockerfile)
    assert m is not None, "Dockerfile must declare explicit wheel build crate list"
    dockerfile_crates = sorted(m.group(1).split())
    assert dockerfile_crates == extension_dirs, (
        f"Dockerfile wheels {dockerfile_crates} != cargo cdylib targets {extension_dirs}"
    )
    for pure_dir in pure_rust_dirs:
        assert pure_dir not in dockerfile_crates, (
            f"Pure-Rust non-wheel crate {pure_dir} must not be built as a Python wheel"
        )

    # Stage 3 verifies runtime import + NativeAccelerationRegistry availability for every wheel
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
