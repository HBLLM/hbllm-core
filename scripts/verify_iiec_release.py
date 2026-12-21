#!/usr/bin/env python3
"""Verify an IIEC evaluation bundle: checksums, event chain, conservation, and redaction."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from benchmarks.iiec.evidence import scan_for_redaction_leaks, verify_run_bundle  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify IIEC release evidence bundle")
    parser.add_argument("--bundle", type=Path, required=True)
    args = parser.parse_args()
    ok, errors = verify_run_bundle(args.bundle)
    leaks = scan_for_redaction_leaks(args.bundle)
    payload = {
        "bundle": str(args.bundle),
        "verified": ok and not leaks,
        "errors": errors,
        "leak_findings": leaks,
    }
    print(json.dumps(payload, indent=2))
    return 0 if (ok and not leaks) else 1


if __name__ == "__main__":
    sys.exit(main())
