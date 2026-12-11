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


def test_thin_sensory_tiled_regions_and_click_bindings_without_goal_injection() -> None:
    """Detect tiled grids & emit raw click bindings + attributes without plugin goal synthesis."""
    adapter = ARCPerceptionAdapter()
    g = np.zeros((40, 40), dtype=int)

    # Reference 4x4 panel at top-left (r=4..7, c=4..7)
    g[4:8, 4:8] = 2
    g[4:6, 4:6] = 3

    # Scaled 8x8 tiled panel at (r=16..23, c=16..23)
    g[16:24, 16:24] = 2
    g[16:20, 16:20] = 3
    g[20:24, 20:24] = 4

    regions = _extract_composite_regions(g, bg=0, wall_val=0, has_wall=False)
    assert len(regions) == 2

    centers = _detect_tiled_region_centers(g, regions, bg=0)
    assert centers

    obs0 = adapter.lift_to_symbolic_observation(g, [6], context_id="tile_ctx")
    assert not any(goal.goal_id == "visual_patch_alignment" for goal in obs0.goals)
    assert "template_diff" not in obs0.facts
    assert "target_state_vars" not in obs0.metadata
    assert obs0.candidate_bindings

    b_attrs = obs0.metadata.get("binding_attributes", {})
    assert b_attrs
    assert all("control_group" in v and "feat" in v for v in b_attrs.values())
    assert all("affordance_prior" not in v for v in b_attrs.values())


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
