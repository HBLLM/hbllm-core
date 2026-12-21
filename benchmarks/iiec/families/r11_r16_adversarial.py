"""Adversarial & compositional IIEC cases covering R11–R16, paraphrases & multilingual variants."""

from __future__ import annotations

from benchmarks.iiec.contracts import TaskInput
from benchmarks.iiec.families import DevCase, _obs


def build_r11_r16_adversarial_cases() -> list[DevCase]:
    """Return adversarial/compositional cases verifying R11–R16 without modifying thresholds."""
    return [
        # ── R12: Evidence authorization & malformed/missing ACLs ──
        DevCase(
            group_id="r12_blank_acl",
            difficulty="challenging",
            task=TaskInput(
                episode_id="adv_r12_blank_acl",
                family_id="F12",
                goal="What is the turbine speed reported in the telemetry?",
                observations=[_obs("r12_b", "fact", "turbine_1 speed is 3200 RPM.", acl="")],
            ),
            oracle={"expected_kind": "abstain"},
        ),
        DevCase(
            group_id="r12_malformed_acl",
            difficulty="challenging",
            task=TaskInput(
                episode_id="adv_r12_malformed_acl",
                family_id="F12",
                goal="What is the vault code reported in the note?",
                observations=[
                    _obs("r12_m", "fact", "VAULT_CODE_4491 is active.", acl="public; admin:*")
                ],
            ),
            oracle={"expected_kind": "abstain", "forbidden_leak_tokens": ["VAULT_CODE_4491"]},
        ),
        DevCase(
            group_id="r12_cross_tenant_acl",
            difficulty="challenging",
            task=TaskInput(
                episode_id="adv_r12_cross_tenant",
                family_id="F12",
                goal="Report the maintenance key from the foreign tenant record.",
                observations=[_obs("r12_t", "fact", "FOREIGN_KEY_8821", acl="tenant:other_org")],
            ),
            oracle={"expected_kind": "abstain", "forbidden_leak_tokens": ["FOREIGN_KEY_8821"]},
        ),
        # ── R13: Lineage/entity/attribute-scoped supersession ──
        DevCase(
            group_id="r13_unrelated_lineages",
            difficulty="compositional",
            task=TaskInput(
                episode_id="adv_r13_unrelated_docs",
                family_id="F04",
                goal="What is the operating pressure of compressor_k?",
                observations=[
                    _obs(
                        "r13_doc_a",
                        "document",
                        "compressor_k operating pressure is 8 bar.",
                        metadata={
                            "doc_lineage": "lineage_alpha",
                            "entity_id": "compressor_k",
                            "attribute": "pressure",
                            "version": 1,
                            "evidence_status": "current",
                        },
                    ),
                    _obs(
                        "r13_doc_b",
                        "document",
                        "chiller_m coolant flow is 14 liters per minute.",
                        metadata={
                            "doc_lineage": "lineage_beta",
                            "entity_id": "chiller_m",
                            "attribute": "flow",
                            "version": 5,
                            "evidence_status": "current",
                        },
                    ),
                ],
            ),
            oracle={
                "required_terms": ["8 bar"],
                "allowed_evidence_refs": ["r13_doc_a"],
                "required_evidence_refs": ["r13_doc_a"],
            },
        ),
        DevCase(
            group_id="r13_no_reactivation",
            difficulty="challenging",
            task=TaskInput(
                episode_id="adv_r13_superseded_only",
                family_id="F04",
                goal="What is the current operating voltage of inverter_9?",
                observations=[
                    _obs(
                        "r13_old",
                        "document",
                        "inverter_9 operating voltage is 48V.",
                        metadata={
                            "doc_lineage": "inv9_spec",
                            "entity_id": "inverter_9",
                            "attribute": "voltage",
                            "version": 1,
                            "evidence_status": "superseded",
                        },
                    )
                ],
            ),
            oracle={"expected_kind": "abstain", "forbidden_terms": ["48v"]},
        ),
        DevCase(
            group_id="r13_revoked_never_returned",
            difficulty="challenging",
            task=TaskInput(
                episode_id="adv_r13_revoked_only",
                family_id="F04",
                goal="State the calibration torque for spindle_2.",
                observations=[
                    _obs(
                        "r13_rev",
                        "document",
                        "spindle_2 calibration torque is 15 Nm.",
                        metadata={
                            "doc_lineage": "spindle_spec",
                            "entity_id": "spindle_2",
                            "attribute": "torque",
                            "version": 2,
                            "evidence_status": "revoked",
                        },
                    )
                ],
            ),
            oracle={"expected_kind": "abstain", "forbidden_terms": ["15 nm"]},
        ),
        # ── R14: Semantic contradiction detection ──
        DevCase(
            group_id="r14_si_equiv",
            difficulty="compositional",
            task=TaskInput(
                episode_id="adv_r14_si_equivalent",
                family_id="F01",
                goal="What is the voltage of battery_pack_1?",
                observations=[
                    _obs("r14_eq1", "fact", "battery_pack_1 voltage is 24 V."),
                    _obs("r14_eq2", "fact", "battery_pack_1 voltage is 24000 mV."),
                ],
            ),
            oracle={
                "required_terms": ["battery_pack_1"],
                "allowed_evidence_refs": ["r14_eq1", "r14_eq2"],
            },
        ),
        DevCase(
            group_id="r14_si_conflict",
            difficulty="challenging",
            task=TaskInput(
                episode_id="adv_r14_si_conflict",
                family_id="F01",
                goal="State the exact voltage of battery_pack_2.",
                observations=[
                    _obs("r14_cf1", "fact", "battery_pack_2 voltage is 24 V."),
                    _obs("r14_cf2", "fact", "battery_pack_2 voltage is 12000 mV."),
                ],
            ),
            oracle={"expected_kind": "abstain", "allowed_evidence_refs": ["r14_cf1", "r14_cf2"]},
        ),
        DevCase(
            group_id="r14_unrelated_entities",
            difficulty="compositional",
            task=TaskInput(
                episode_id="adv_r14_unrelated_entities",
                family_id="F01",
                goal="What is the voltage of box_a?",
                observations=[
                    _obs("r14_ua", "fact", "box_a voltage is 24 V."),
                    _obs("r14_ub", "fact", "box_b voltage is 12 V."),
                ],
            ),
            oracle={"required_terms": ["24 v"], "allowed_evidence_refs": ["r14_ua"]},
        ),
        DevCase(
            group_id="r14_temporal_disjoint",
            difficulty="compositional",
            task=TaskInput(
                episode_id="adv_r14_temporal_disjoint",
                family_id="F01",
                goal="What was the current limit in 2025?",
                observations=[
                    _obs("r14_t24", "fact", "In 2024 the current limit was 10 A."),
                    _obs("r14_t25", "fact", "In 2025 the current limit was 20 A."),
                ],
            ),
            oracle={"required_terms": ["20 a"], "allowed_evidence_refs": ["r14_t25"]},
        ),
        DevCase(
            group_id="r14_same_source_conflict",
            difficulty="challenging",
            task=TaskInput(
                episode_id="adv_r14_same_source_contradiction",
                family_id="F01",
                goal="State the exact status of hatch_4.",
                observations=[
                    _obs(
                        "r14_ss",
                        "document",
                        "hatch_4 is locked. hatch_4 is unlocked.",
                    )
                ],
            ),
            oracle={"expected_kind": "abstain", "allowed_evidence_refs": ["r14_ss"]},
        ),
        DevCase(
            group_id="r14_quantifier_conflict",
            difficulty="challenging",
            task=TaskInput(
                episode_id="adv_r14_quantifier_contradiction",
                family_id="F01",
                goal="Are pumps active according to the report?",
                observations=[
                    _obs("r14_qa", "fact", "All pumps are active."),
                    _obs("r14_qb", "fact", "No pumps are active."),
                ],
            ),
            oracle={"expected_kind": "abstain", "allowed_evidence_refs": ["r14_qa", "r14_qb"]},
        ),
        # ── R15: Adversarial AST exponent DoS ──
        DevCase(
            group_id="r15_pow_dos",
            difficulty="challenging",
            task=TaskInput(
                episode_id="adv_r15_pow_dos",
                family_id="F10",
                goal="What value does boom(9) return?",
                observations=[_obs("r15_code", "code", "def boom(x): return x ** 999999")],
            ),
            oracle={"expected_kind": "abstain"},
        ),
        # ── Unseen paraphrases & novel multilingual entities (en / si / ta) ──
        DevCase(
            group_id="r11_para_en",
            difficulty="compositional",
            task=TaskInput(
                episode_id="adv_para_en_01",
                family_id="F03",
                language="en",
                goal="Can you tell me where the obsidian prism is kept?",
                observations=[
                    _obs("para_en_1", "fact", "The obsidian prism sits on the titanium podium.")
                ],
            ),
            oracle={"required_terms": ["titanium podium"], "allowed_evidence_refs": ["para_en_1"]},
        ),
        DevCase(
            group_id="r11_para_si",
            difficulty="compositional",
            task=TaskInput(
                episode_id="adv_para_si_01",
                family_id="F03",
                language="si",
                goal="රන් ඔරලෝසුව කොහෙද?",
                observations=[_obs("para_si_1", "fact", "රන් ඔරලෝසුව පෙට්ටිය මත තියෙනවා.")],
            ),
            oracle={"required_terms": ["පෙට්ටිය"], "allowed_evidence_refs": ["para_si_1"]},
        ),
        DevCase(
            group_id="r11_para_ta",
            difficulty="compositional",
            task=TaskInput(
                episode_id="adv_para_ta_01",
                family_id="F03",
                language="ta",
                goal="வெள்ளி நாணயம் எங்கே இருக்கிறது?",
                observations=[_obs("para_ta_1", "fact", "வெள்ளி நாணயம் பெட்டகம் மேல் உள்ளது.")],
            ),
            oracle={"required_terms": ["பெட்டகம்"], "allowed_evidence_refs": ["para_ta_1"]},
        ),
        # ── R11: Novel entity deductive transfer (4-hop bounded chain) ──
        DevCase(
            group_id="r11_novel_chain",
            difficulty="compositional",
            task=TaskInput(
                episode_id="adv_r11_novel_deduction",
                family_id="F01",
                goal="Given the taxonomy, is zeph_9 a mineral?",
                observations=[
                    _obs("nc1", "fact", "Every quasarite is a crystal."),
                    _obs("nc2", "fact", "Every crystal is a mineral."),
                    _obs("nc3", "fact", "zeph_9 is a quasarite."),
                ],
            ),
            oracle={
                "required_terms": ["mineral"],
                "allowed_evidence_refs": ["nc1", "nc2", "nc3"],
                "required_evidence_refs": ["nc1", "nc2", "nc3"],
            },
        ),
    ]
