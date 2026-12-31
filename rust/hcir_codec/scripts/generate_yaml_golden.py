#!/usr/bin/env python3
"""Generate shared M2 YAML + typed-node parity golden vectors directly from PyYAML + Python sexpr.

Test-only script (never imported by Rust runtime). Run from `HBLLM/core/`:
    .venv/bin/python rust/hcir_codec/scripts/generate_yaml_golden.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from hbllm.hcir.sexpr import _render_atom
from hbllm.hcir.sexpr_ast import SList, SNode, _encode_value


def _render_single_line(node: SNode) -> str:
    if isinstance(node, SList):
        return "(" + " ".join(_render_single_line(c) for c in node.items) + ")"
    return _render_atom(node)


def _canon_from_py(value: Any) -> str:
    return _render_single_line(_encode_value(value))


def main() -> None:
    yaml_cases: list[tuple[str, str]] = [
        ("text_simple", 'text: "hello world"\n'),
        ("text_special_chars", 'text: "line1\\n\\"quoted\\"\\\\slash\\ttab"\n'),
        (
            "numeric_types",
            "zero: 0\nneg: -42\nmax_i64: 9223372036854775807\nmin_i64: -9223372036854775808\n"
            "bigint: 123456789012345678901234567890\nflt: 1.5\nneg_zero: -0.0\npos_inf: .inf\nneg_inf: -.inf\n",
        ),
        ("booleans_and_null", "t: true\nf: false\nn1: null\nn2: ~\n"),
        (
            "list_block_and_flow",
            'flow: [1, "two", true, null]\nblock:\n  - alpha\n  - beta\n  - 3\n',
        ),
        (
            "map_nested",
            'outer:\n  z: 1\n  a: "දොර"\n  inner:\n    flag: true\n    items: [10, 20]\n',
        ),
        (
            "multilingual_utf8",
            'en: "open the door"\nsi: "දොර අරින්න"\nta: "கதவை திறக்கவும்"\n'
            'ja: "朝食は何時ですか"\nar: "موعد تسجيل الدخول"\n',
        ),
        (
            "empty_values",
            'empty_str: ""\nempty_list: []\nempty_map: {}\nnil_val:\n',
        ),
        (
            "inline_map_in_sequence",
            'cases:\n  - id: sp_1\n    tags: ["a", "b"]\n    meta: {subject: "prism", ok: true}\n'
            '  - id: sp_2\n    utterance: "Where is it?"\n    score: 0.75\n',
        ),
        (
            "block_scalar_literal",
            "note: |\n  line one\n  line two\n",
        ),
        (
            "single_quoted_escape",
            "msg: 'it''s fine'\n",
        ),
        (
            "large_payload",
            "items:\n" + "".join(f'  - "entry_{i:04d}_දොර"\n' for i in range(250)),
        ),
    ]

    vectors = []
    for name, raw_yaml in yaml_cases:
        parsed = yaml.safe_load(raw_yaml)
        vectors.append(
            {
                "name": name,
                "yaml": raw_yaml,
                "expected_canonical": _canon_from_py(parsed),
            }
        )

    invalid_yaml = [
        {"name": "tab_indent", "yaml": "a:\n\tb: 1\n"},
        {"name": "anchor_forbidden", "yaml": "a: &x 1\nb: *x\n"},
        {"name": "custom_tag_forbidden", "yaml": "a: !!python/object/apply:os.system [ls]\n"},
        {"name": "unclosed_flow_seq", "yaml": "a: [1, 2\n"},
        {"name": "unterminated_quote", "yaml": 'a: "oops\n'},
        {"name": "duplicate_key", "yaml": "a: 1\na: 2\n"},
    ]

    nan_yaml = "bad: .nan\n"
    nan_rejected = False
    try:
        _canon_from_py(yaml.safe_load(nan_yaml))
    except ValueError:
        nan_rejected = True
    assert nan_rejected, "Python must reject .nan in canonical HCIR"

    out = {
        "schema_version": 1,
        "generator": "rust/hcir_codec/scripts/generate_yaml_golden.py",
        "pyyaml_version": yaml.__version__,
        "vectors": vectors,
        "invalid_yaml": invalid_yaml,
        "nan_yaml": nan_yaml,
        "nan_rejected": nan_rejected,
    }
    dest = (
        Path(__file__).resolve().parents[1] / "tests/fixtures/m2_yaml_and_typed_nodes_golden.json"
    )
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {dest} ({len(vectors)} vectors, {len(invalid_yaml)} invalid cases)")


if __name__ == "__main__":
    main()
