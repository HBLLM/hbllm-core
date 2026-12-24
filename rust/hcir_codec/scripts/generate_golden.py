#!/usr/bin/env python3
"""Reproducible Python reference fixture generator for M2/R1 golden vectors (R29-09).

Test-only script (never imported by Rust runtime). Run from `HBLLM/core/`:
    .venv/bin/python rust/hcir_codec/scripts/generate_golden.py
"""

from __future__ import annotations

import json
from pathlib import Path

from hbllm.hcir.sexpr_ast import _format_float, _parse_sexpr_nodes
from hbllm.hcir.sexpr_blake3 import blake3_hex


def main() -> None:
    samples = [
        {"name": "unicode_en", "raw": "hello world", "blake3": blake3_hex(b"hello world")},
        {
            "name": "unicode_si",
            "raw": "දොර අරින්න",
            "blake3": blake3_hex("දොර අරින්න".encode()),
        },
        {
            "name": "unicode_ta",
            "raw": "கதவை திறக்கவும்",
            "blake3": blake3_hex("கதவை திறக்கவும்".encode()),
        },
        {
            "name": "escaped_quotes_and_newlines",
            "raw": 'line1\n"quoted"\\slash',
            "blake3": blake3_hex(b'line1\n"quoted"\\slash'),
        },
        {"name": "neg_zero_fmt", "value": -0.0, "expected_fmt": _format_float(-0.0)},
        {"name": "pos_inf_fmt", "value": "inf", "expected_fmt": _format_float(float("inf"))},
        {"name": "neg_inf_fmt", "value": "-inf", "expected_fmt": _format_float(float("-inf"))},
    ]
    sexpr = '(concept "c1" :label "දොර අරින්න" :weight -0.0)'
    assert len(_parse_sexpr_nodes(sexpr)) == 1
    out = {
        "schema_version": 1,
        "generator": "rust/hcir_codec/scripts/generate_golden.py",
        "samples": samples,
        "sexpr_roundtrip": sexpr,
        "expected_canonical": '(concept "c1" :label "දොර අරින්න" :weight 0.0)',
        "unsupported_parity_notes": [
            "Typed HCIRNode/YAML seed emission parity remains pending in M2 follow-on wave."
        ],
    }
    dest = Path(__file__).resolve().parents[1] / "tests/fixtures/m2_cross_lang_golden.json"
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {dest}")


if __name__ == "__main__":
    main()
