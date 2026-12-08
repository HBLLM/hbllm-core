"""Plugin tests for composite co-moving sprites, tiled grids, and visual panel goals."""

from __future__ import annotations

import numpy as np

from plugins.arc_agi_adapter.arc_perception import (
    ARCPerceptionAdapter,
    _detect_tiled_region_centers,
    _extract_composite_regions,
)


def test_composite_comoving_sprite_excludes_parts_and_emits_patch_sig() -> None:
    """Multi-color moving sprite pixels must NOT pollute entities_meta as fake enemies."""
    adapter = ARCPerceptionAdapter()
    g0 = np.zeros((32, 32), dtype=int)
    # Build 4x4 multi-color sprite (colors 5 & 6) at (10..13, 10..13)
    g0[10:12, 10:14] = 5
    g0[12:14, 10:14] = 6
    # Static goal target at (24, 24)
    g0[24:26, 24:26] = 8

    obs0 = adapter.lift_to_symbolic_observation(g0, [1, 2, 3, 4], context_id="test_ctx")
    assert len(obs0.metadata["perceptual_graph"]["entities"]) >= 1

    # Translate entire 2-color sprite right by +4 px
    g1 = np.zeros((32, 32), dtype=int)
    g1[10:12, 14:18] = 5
    g1[12:14, 14:18] = 6
    g1[24:26, 24:26] = 8

    obs1 = adapter.lift_to_symbolic_observation(g1, [1, 2, 3, 4], context_id="test_ctx")
    pg1 = obs1.metadata["perceptual_graph"]
    # Co-moving second color (5/6) inside mover bbox is excluded; only target feat 8 remains
    feats = [int(e["color"]) for e in obs1.metadata["entities"]]
    assert 8 in feats
    assert 5 not in feats and 6 not in feats
    assert "avatar_patch_sig" in obs1.facts

    # Modify sprite's internal pattern -> avatar_patch_sig changes cleanly
    g2 = g1.copy()
    g2[10:12, 14:18] = 7
    obs2 = adapter.lift_to_symbolic_observation(g2, [1, 2, 3, 4], context_id="test_ctx")
    assert pg1["shape"] is not None
    assert obs2.facts.get("avatar_patch_sig") != obs1.facts.get("avatar_patch_sig")


def test_scaled_visual_panel_goal_and_tiled_grid_prioritization() -> None:
    """Detect tiled grids, infer visual alignment goal on scaled panels, & prune inert clicks."""
    adapter = ARCPerceptionAdapter()
    g = np.zeros((40, 40), dtype=int)

    # Reference 4x4 panel at top-left (r=4..7, c=4..7)
    g[4:8, 4:8] = 2
    g[4:6, 4:6] = 3

    # Active 2x-scaled 8x8 tiled panel at (r=16..23, c=16..23) differing on bottom-right quadrant
    g[16:24, 16:24] = 2
    g[16:20, 16:20] = 3
    g[20:24, 20:24] = 4  # Mismatch vs ref (which has 2 there)

    regions = _extract_composite_regions(g, bg=0, wall_val=0, has_wall=False)
    assert len(regions) == 2

    centers = _detect_tiled_region_centers(g, regions, bg=0)
    assert centers

    obs0 = adapter.lift_to_symbolic_observation(g, [6], context_id="tile_ctx")
    assert any(goal.goal_id == "visual_patch_alignment" for goal in obs0.goals)
    assert obs0.facts.get("template_diff", 0) > 0
    assert obs0.goal_distance is not None and obs0.goal_distance > 0

    b_attrs = obs0.metadata.get("binding_attributes", {})
    assert any(float(v.get("affordance_prior", 0.0)) >= 0.85 for v in b_attrs.values())
    assert all("control_group" in v for v in b_attrs.values())

    # Mutate active 2x-scaled panel (16..23, 16..23) -> polarity locks mutable panel & emits state_vars
    g_mut = g.copy()
    g_mut[20:24, 16:20] = 3
    obs_mut = adapter.lift_to_symbolic_observation(g_mut, [6], context_id="tile_ctx")
    assert isinstance(obs_mut.facts.get("state_vars"), dict)
    assert isinstance(obs_mut.metadata.get("target_state_vars"), dict)
    mut_attrs = obs_mut.metadata.get("binding_attributes", {})
    assert any("var_anchor" in v for v in mut_attrs.values())
    # No candidate inside read-only panel (4..7, 4..7) once polarity is locked
    ro_clicks = [
        p
        for _, p in obs_mut.candidate_bindings
        if p and 4 <= int(p["x"]) <= 7 and 4 <= int(p["y"]) <= 7
    ]
    assert not ro_clicks

    # Simulate 2 rejected inert clicks on background (35, 35)
    for _ in range(2):
        adapter.lift_to_symbolic_observation(
            g_mut,
            [6],
            context_id="tile_ctx",
            metadata={
                "last_action_id": 6,
                "last_action_params": {"x": 35, "y": 35},
                "actuation_rejected": True,
                "rejected_action_params": {"x": 35, "y": 35},
            },
        )
    assert adapter._inert_class_misses["tile_ctx"]


def test_dynamic_border_hud_detection_lifts_resource_strip() -> None:
    """Monotonically changing perimeter strips are masked into facts['resource_strip']."""
    adapter = ARCPerceptionAdapter()
    frames = []
    for k in range(3):
        f = np.zeros((32, 32), dtype=int)
        f[12:16, 12:16] = 4  # static interior object
        f[0, : 6 - k] = 9  # top-row countdown bar shrinking each step
        frames.append(f)

    adapter.lift_to_symbolic_observation(frames[0], [6], context_id="hud_ctx")
    adapter.lift_to_symbolic_observation(frames[1], [6], context_id="hud_ctx")
    obs2 = adapter.lift_to_symbolic_observation(frames[2], [6], context_id="hud_ctx")
    assert "top" in adapter._active_hud_strips.get("hud_ctx", set())
    assert "resource_strip" in obs2.facts
    assert obs2.metadata.get("actuation_rejected") is True


def test_large_tiled_panel_emits_compact_slot_state_vars() -> None:
    """Large lined >64px interactive boards map cleanly to <=64 compact logical slot vars."""
    adapter = ARCPerceptionAdapter()
    g = np.zeros((48, 48), dtype=int)
    # Small 3x3 reference panel at top-left (r=4..6, c=4..6)
    g[4:7, 4:7] = 2
    g[4, 4] = 3

    # Large lined 3x3 board at (r=18..37, c=18..37): three 6x6 cells separated by 1px line (color=5)
    # Rows: 18..23, line 24, 25..30, line 31, 32..37
    g[18:38, 18:38] = 2
    g[24, 18:38] = 5
    g[31, 18:38] = 5
    g[18:38, 24] = 5
    g[18:38, 31] = 5
    # Mismatch in top-left cell vs ref? Ref is 3 at (0,0) and 2 elsewhere; board has 4 at (2,2)
    g[18:24, 18:24] = 3
    g[32:38, 32:38] = 4

    obs = adapter.lift_to_symbolic_observation(g, [6], context_id="lined_ctx")
    sv = obs.facts.get("state_vars")
    tv = obs.metadata.get("target_state_vars")
    assert isinstance(sv, dict) and len(sv) == 9
    assert isinstance(tv, dict) and len(tv) == 9
    assert sv["v_0_0"] == 3 and sv["v_2_2"] == 4 and tv["v_2_2"] == 2
    b_attrs = obs.metadata.get("binding_attributes", {})
    assert any("var_anchor" in v for v in b_attrs.values())
