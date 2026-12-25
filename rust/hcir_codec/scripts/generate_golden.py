#!/usr/bin/env python3
"""Reproducible Python reference fixture generator for M2/R1 golden vectors (R30-08).

Invokes Python's authoritative `.hcir` parser, value encoder, float formatter,
canonical renderer (`_render_snode`), and BLAKE3 hasher — zero hardcoded
`expected_canonical` outputs!

Test-only script (never imported by Rust runtime). Run from `HBLLM/core/`:
    .venv/bin/python rust/hcir_codec/scripts/generate_golden.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hbllm.hcir.sexpr import _render_atom, _render_snode
from hbllm.hcir.sexpr_ast import (
    HCIRParseError,
    SList,
    SNode,
    _encode_value,
    _format_float,
    _parse_sexpr_nodes,
)
from hbllm.hcir.sexpr_blake3 import blake3_hex


def _render_single_line(node: SNode) -> str:
    """Authoritative single-line canonical form derived directly from Python's `_render_atom`."""
    if isinstance(node, SList):
        return "(" + " ".join(_render_single_line(c) for c in node.items) + ")"
    return _render_atom(node)


def _canon(expr: str) -> tuple[str, str]:
    forms = _parse_sexpr_nodes(expr)
    if len(forms) != 1:
        raise ValueError(f"Expected single form in {expr!r}, got {len(forms)}")
    return _render_single_line(forms[0]), _render_snode(forms[0], 0)


def _canon_val(value: Any) -> tuple[str, str]:
    node = _encode_value(value)
    return _render_single_line(node), _render_snode(node, 0)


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
            "name": "unicode_si_combining",
            "raw": "ශ්‍රී ලංකා",
            "blake3": blake3_hex("ශ්‍රී ලංකා".encode()),
        },
        {
            "name": "unicode_ta_combining",
            "raw": "தமிழ் மொழி",
            "blake3": blake3_hex("தமிழ் மொழி".encode()),
        },
        {
            "name": "escaped_quotes_and_newlines",
            "raw": 'line1\n"quoted"\\slash\tindented',
            "blake3": blake3_hex(b'line1\n"quoted"\\slash\tindented'),
        },
        {"name": "neg_zero_fmt", "value": -0.0, "expected_fmt": _format_float(-0.0)},
        {"name": "pos_zero_fmt", "value": 0.0, "expected_fmt": _format_float(0.0)},
        {"name": "pos_inf_fmt", "value": "inf", "expected_fmt": _format_float(float("inf"))},
        {"name": "neg_inf_fmt", "value": "-inf", "expected_fmt": _format_float(float("-inf"))},
    ]

    raw_cases = [
        ("concept_si_neg_zero", '(concept "c1" :label "දොර අරින්න" :weight -0.0)'),
        ("nested_symbolic_ta", '(rel "r1" (node "n1" :text "தமிழ் மொழி") (edge :w 1.5))'),
        (
            "typed_atoms",
            "(atoms nil true false 0 -42 9223372036854775807 -9223372036854775808)",
        ),
        ("escaped_strings", r'(str "line1\n\"q\"\\s\t")'),
        (
            "typed_concept_node_record",
            '(hcir-doc :version 1 (concept-node "c-si-1" :label "දොර" :confidence 0.9 '
            ':tags ("door" "affordance") (props ("weight" 2.5))))',
        ),
        (
            "typed_hcir_edge_record",
            '(hcir-doc :version 1 (edge-record "e-ta-1" :type "opens" '
            ':sources ("n1") :targets ("n2") :weight 1.25 (props ("lang" "ta"))))',
        ),
    ]
    canonical_cases: list[dict[str, str]] = []
    for name, expr in raw_cases:
        single, pretty = _canon(expr)
        canonical_cases.append(
            {
                "name": name,
                "input": expr,
                "expected_canonical": single,
                "expected_python_pretty": pretty,
            }
        )
    for name, val in [
        ("encoded_list", [1, "two", True, None, -0.0]),
        ("encoded_tuple", ("x", 7, 2.5)),
        ("encoded_sorted_map", {"z": 1, "a": "දොර", "m": [False, 3]}),
    ]:
        single, pretty = _canon_val(val)
        canonical_cases.append(
            {
                "name": name,
                "input": single,
                "expected_canonical": single,
                "expected_python_pretty": pretty,
            }
        )

    invalid_inputs = [
        {"name": "unclosed_paren", "input": '(concept "x"'},
        {"name": "stray_close_paren", "input": ")"},
        {"name": "unterminated_string", "input": '(concept "oops)'},
    ]
    for case in invalid_inputs:
        try:
            _parse_sexpr_nodes(case["input"])
            raise AssertionError(f"Python unexpectedly accepted invalid input {case['name']}")
        except HCIRParseError:
            case["python_rejected"] = True

    nan_rejected = False
    try:
        _format_float(float("nan"))
    except ValueError:
        nan_rejected = True
    assert nan_rejected, "Python must reject NaN in canonical .hcir"

    out = {
        "schema_version": 2,
        "generator": "rust/hcir_codec/scripts/generate_golden.py",
        "samples": samples,
        "canonical_cases": canonical_cases,
        "invalid_inputs": invalid_inputs,
        "nan_rejected": nan_rejected,
        # Backward-compat fields retained for existing readers:
        "sexpr_roundtrip": canonical_cases[0]["input"],
        "expected_canonical": canonical_cases[0]["expected_canonical"],
        "unsupported_parity_notes": [
            "Typed HCIR document round-trip and multiline formatting are implemented in Rust `hcir_ir`.",
            "Arbitrary-precision Python integers outside signed 64-bit range are rejected by Rust i64 AST.",
            "YAML seed emission parity remains outside the M2 pure-Rust offline codec boundary.",
        ],
    }
    dest = Path(__file__).resolve().parents[1] / "tests/fixtures/m2_cross_lang_golden.json"
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {dest} ({len(samples)} samples, {len(canonical_cases)} canonical cases)")


if __name__ == "__main__":
    main()
