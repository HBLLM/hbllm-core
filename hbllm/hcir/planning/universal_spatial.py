"""Spatial, kinematic, TAMP, hierarchical, and belief-MCTS planning mixin."""

from __future__ import annotations

import heapq
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from hbllm.hcir.planning.causal_chaining import resolve_causal_precondition_boosts
from hbllm.hcir.planning.control_synergies import (
    extract_goal_heading_and_waypoints,
    extract_grid_obstacles_and_bounds,
    extract_tamp_grid_obstacles,
    has_hierarchical_metadata,
    should_delay_se2_for_deceleration,
    should_use_general_mpc,
    verify_or_evade_trajectory,
)
from hbllm.hcir.planning.dynamics_synergies import (
    extract_belief_action_priors,
    find_stalled_state_transform_hop,
)
from hbllm.hcir.planning.plan_composer import is_proven_inert_candidate
from hbllm.hcir.planning.spacetime_alu import plan_spacetime_reach
from hbllm.hcir.planning.spatiotemporal import extract_continuous_pose
from hbllm.hcir.planning.stabilization_ilqr import prefers_ilqr_stabilization
from hbllm.hcir.planning.stochastic_alu import plan_stochastic_shortest_path
from hbllm.hcir.planning.synergies import (
    compose_reach_and_probe_synergy,
    compute_motion_stride,
    extract_entity_footprint,
    filter_stochastic_mcts_candidates,
    find_unprobed_adjacent_action,
    is_axial_adjacent,
    is_entity_of_kind,
    plan_geodesic_reach,
    rank_pursuit_targets,
)
from hbllm.hcir.planning.tamp_rrt import ContinuousWorkspaceGeometry
from hbllm.hcir.planning.universal_types import (
    PlannedExecution,
    PlannedStep,
    SymbolicObservation,
    canonical_param_key,
)
from hbllm.hcir.topological_cut_set import TopologicalCutSetAnalyzer

if TYPE_CHECKING:
    from hbllm.hcir.planning.universal import UniversalSymbolicPlanner


class UniversalSpatialPlanMixin:
    """Mixin supplying kinematic detour, coupled transfer, pursuit, SE(2)/MPC, TAMP & MCTS plans."""

    def _plan_kinematic_detour(
        self: UniversalSymbolicPlanner,
        observation: SymbolicObservation,
        pg: Mapping[str, Any],
        avail_set: set[str | int],
        *,
        workspace: Any | None = None,
        services: Any | None = None,
        execute_in_vm: bool = True,
    ) -> PlannedExecution | None:
        ax = observation.facts.get("agent_x")
        ay = observation.facts.get("agent_y")
        if not isinstance(ax, (int, float)) or not isinstance(ay, (int, float)):
            return None
        metric_acts = [
            (aid, self._param_registry.get(pk), vec)
            for (aid, pk), vec in self._metric_vectors.items()
            if aid in avail_set
            and not self.is_prefix_failed(observation.resolved_signature(), aid, None)
        ]
        if len(metric_acts) < 2:
            return None
        shape = pg.get("shape") or (10, 10)
        H, W = int(shape[0]), int(shape[1])
        obstacles = {tuple(pt) for pt in (pg.get("barriers") or ())}
        raw_entities = list(pg.get("entities") or ())
        occ_entities = self._entity_tracker.occluded_entities()
        if occ_entities:
            raw_entities.extend(occ_entities)
        entities = [e for e in raw_entities if int(e.get("feat", -1)) not in self._fatal_features]
        targets = [e for e in entities if int(e.get("count", 0)) == 1 and e.get("reachable")]
        if not targets:
            targets = entities
        if not targets:
            return None
        tr, tc = tuple(targets[0]["pos"])
        gx, gy = float(tc) + 0.5, (float(H) - 0.5) - float(tr)
        min_step = min(max(0.1, (dx * dx + dy * dy) ** 0.5) for _, _, (dx, dy) in metric_acts)
        stop_radius = max(0.36, 0.75 * min_step)
        start = (round(float(ax), 2), round(float(ay), 2))
        h0 = ((start[0] - gx) ** 2 + (start[1] - gy) ** 2) ** 0.5
        pq: list[tuple[float, float, int, tuple[float, float], list[PlannedStep]]] = [
            (h0, 0.0, 0, start, [])
        ]
        visited: set[tuple[float, float]] = {start}
        best_path: list[PlannedStep] | None = None
        best_h = h0
        ctr = 0
        expansions = 0
        while pq and expansions < 1200:
            _, g_cost, _, (cx, cy), path = heapq.heappop(pq)
            expansions += 1
            cur_h = ((cx - gx) ** 2 + (cy - gy) ** 2) ** 0.5
            if cur_h <= stop_radius and path:
                best_path = path
                break
            if len(path) >= 64:
                continue
            blocked_here = self._metric_step_blocked.get((cx, cy), set())
            for aid, prm, (dx, dy) in metric_acts:
                pkey = canonical_param_key(prm)
                if (aid, pkey) in blocked_here:
                    continue
                nx = round(cx + dx, 2)
                ny = round(cy + dy, 2)
                if not (0.5 <= nx <= float(W) - 0.5 and 0.5 <= ny <= float(H) - 0.5):
                    continue
                rr = max(0, min(H - 1, int(round((float(H) - 0.5) - ny))))
                cc = max(0, min(W - 1, int(round(nx - 0.5))))
                if (rr, cc) in obstacles:
                    continue
                nkey = (nx, ny)
                if nkey in visited:
                    continue
                visited.add(nkey)
                nh = ((nx - gx) ** 2 + (ny - gy) ** 2) ** 0.5
                step = PlannedStep(action_id=aid, params=prm, rule_id="kinematic_detour")
                nxt_path = [*path, step]
                if nh < best_h - 1e-4:
                    best_h = nh
                    best_path = nxt_path
                ctr += 1
                step_cost = max(0.1, (dx * dx + dy * dy) ** 0.5)
                heapq.heappush(
                    pq, (g_cost + step_cost + nh, g_cost + step_cost, ctr, nkey, nxt_path)
                )
        if not best_path:
            return None
        return self._build_stream_execution(
            best_path,
            goal_id="kinematic_detour",
            branch="kinematic_detour_plan",
            confidence=0.85,
            workspace=workspace,
            services=services,
            execute_in_vm=execute_in_vm,
        )

    def _plan_coupled_transfer(
        self: UniversalSymbolicPlanner,
        pg: Mapping[str, Any],
        move_acts: list[tuple[str | int, dict[str, Any] | None, tuple[int, int]]],
        *,
        workspace: Any | None = None,
        services: Any | None = None,
        execute_in_vm: bool = True,
    ) -> PlannedExecution | None:
        if not self._coupled_features or not move_acts:
            return None
        ego = pg.get("ego")
        shape = pg.get("shape")
        if not ego or not shape:
            return None
        H, W = int(shape[0]), int(shape[1])
        er0, ec0 = int(ego[0]), int(ego[1])
        obstacles = {
            tuple(pt) for pt in (pg.get("barriers") or ())
        } | self._affordance_map.blocked_cells
        entities = list(pg.get("entities") or ())
        occ_entities = self._entity_tracker.occluded_entities()
        if occ_entities:
            entities.extend(occ_entities)
        movable = [
            e
            for e in entities
            if int(e.get("feat", -1)) in self._coupled_features and e.get("reachable")
        ]
        if not movable:
            return None
        m_ent = movable[0]
        m_feat = int(m_ent["feat"])
        br0, bc0 = int(m_ent["pos"][0]), int(m_ent["pos"][1])
        targets = [
            e
            for e in entities
            if int(e.get("feat", -1)) != m_feat
            and int(e.get("feat", -1)) not in self._fatal_features
            and int(e.get("count", 0)) == 1
            and e.get("reachable")
        ]
        if not targets:
            return None
        targets.sort(
            key=lambda e: (
                0 if int(e.get("feat", -1)) in self._terminal_success_features else 1,
                abs(int(e["pos"][0]) - br0) + abs(int(e["pos"][1]) - bc0),
            )
        )
        tpos = (int(targets[0]["pos"][0]), int(targets[0]["pos"][1]))
        fatal_static = {
            tuple(e["pos"]) for e in entities if int(e.get("feat", -1)) in self._fatal_features
        } | self._fatal_positions

        start = (br0, bc0, er0, ec0)
        cache_key = (br0, bc0, er0, ec0, tpos)
        if cache_key in self._coupled_unsolvable:
            return None
        h0 = abs(br0 - tpos[0]) + abs(bc0 - tpos[1])
        pq: list[tuple[int, int, int, tuple[int, int, int, int], list[PlannedStep]]] = [
            (h0, 0, 0, start, [])
        ]
        seen: set[tuple[int, int, int, int]] = {start}
        ctr = 0
        expansions = 0
        while pq and expansions < 650:
            _, g_cost, _, (br, bc, ar, ac), path = heapq.heappop(pq)
            expansions += 1
            if (br, bc) == tpos and path:
                return self._build_stream_execution(
                    path,
                    goal_id="coupled_transfer",
                    branch="coupled_transfer_plan",
                    confidence=0.9,
                    workspace=workspace,
                    services=services,
                    execute_in_vm=execute_in_vm,
                )
            if len(path) >= 32:
                continue
            for aid, prm, (dr, dc) in move_acts:
                nar, nac = ar + dr, ac + dc
                if not (0 <= nar < H and 0 <= nac < W):
                    continue
                if (nar, nac) in obstacles or (nar, nac) in fatal_static:
                    continue
                if (nar, nac) == (br, bc):
                    nbr, nbc = br + dr, bc + dc
                    if not (0 <= nbr < H and 0 <= nbc < W):
                        continue
                    if (nbr, nbc) in obstacles or (nbr, nbc) in fatal_static:
                        continue
                    # Prune corner-locked displaced box states early unless at target
                    if (nbr, nbc) != tpos:
                        v_blk = (nbr - 1, nbc) in obstacles or (nbr + 1, nbc) in obstacles
                        h_blk = (nbr, nbc - 1) in obstacles or (nbr, nbc + 1) in obstacles
                        if v_blk and h_blk:
                            continue
                    nxt = (nbr, nbc, nar, nac)
                else:
                    nxt = (br, bc, nar, nac)
                if nxt not in seen:
                    seen.add(nxt)
                    ctr += 1
                    h_b = abs(nxt[0] - tpos[0]) + abs(nxt[1] - tpos[1])
                    h_a = abs(nxt[2] - nxt[0]) + abs(nxt[3] - nxt[1])
                    heapq.heappush(
                        pq,
                        (
                            g_cost + 1 + 2 * h_b + (1 if h_a > 2 else 0),
                            g_cost + 1,
                            ctr,
                            nxt,
                            [*path, PlannedStep(action_id=aid, params=prm, rule_id="coupled_step")],
                        ),
                    )
        self._coupled_unsolvable.add(cache_key)
        return None

    def _plan_entity_pursuit(
        self: UniversalSymbolicPlanner,
        observation: SymbolicObservation,
        pg: Mapping[str, Any],
        avail_set: set[str | int],
        move_acts: list[tuple[str | int, dict[str, Any] | None, tuple[int, int]]],
        *,
        workspace: Any | None = None,
        services: Any | None = None,
        execute_in_vm: bool = True,
    ) -> PlannedExecution | None:
        ego = pg.get("ego")
        shape = pg.get("shape")
        if not ego or not shape or not move_acts:
            return None
        H, W = int(shape[0]), int(shape[1])
        mr, mc = int(ego[0]), int(ego[1])
        if isinstance(observation.metadata, Mapping) and observation.metadata.get(
            "sensor_recalibrated"
        ):
            self._entity_tracker.reset_episode()
            self._entity_tracker.observe(
                pg,
                ego_pos=(float(mr), float(mc)),
                fatal_features=self._fatal_features,
                fatal_shapes=self._fatal_shapes,
                goal_features=self._terminal_success_features,
                goal_shapes=self._terminal_success_shapes,
            )

        obstacles = {
            tuple(pt) for pt in (pg.get("barriers") or ())
        } | self._affordance_map.blocked_cells
        entities = list(pg.get("entities") or ())
        occ_entities = self._entity_tracker.occluded_entities()
        if occ_entities:
            entities.extend(occ_entities)
        has_dynamic_fatal = self._entity_tracker.has_moving_or_occluded_fatal(
            self._fatal_features, self._fatal_shapes
        )
        non_motion = [
            (aid, self._param_registry.get(pk))
            for (aid, pk) in sorted(self._non_motion_actions, key=lambda x: str(x[0]))
            if aid in avail_set
            and not self._is_memory_blocked(observation.facts, aid)
            and not self.is_prefix_failed(observation.resolved_signature(), aid, None)
        ]
        distinct_vecs = {vec for _, _, vec in move_acts}
        if len(distinct_vecs) >= 4:
            known_nm_aids = {aid for aid, _ in non_motion}
            param_only_aids = {
                aid for aid, prm in observation.candidate_bindings if prm is not None
            } | set(self._actuator_bounds.keys())
            for aid in sorted(avail_set, key=str):
                if (
                    aid in known_nm_aids
                    or aid in param_only_aids
                    or (aid, "") in self._motion_vectors
                    or (aid, "") in self._metric_vectors
                    or (aid, "") in self._se2_model.effects
                    or self._is_memory_blocked(observation.facts, aid)
                    or self.is_prefix_failed(observation.resolved_signature(), aid, None)
                ):
                    continue
                if (aid, "") not in self._motion_vectors:
                    non_motion.append((aid, None))
        step_stride = compute_motion_stride(move_acts)
        sep_count = int(observation.facts.get("sep_count", 0) or 0)

        moving_features = {
            int(tr.feat)
            for tr in self._entity_tracker.tracks.values()
            if abs(tr.vel[0]) > 0.15 or abs(tr.vel[1]) > 0.15
        }
        # 1. Adjacent Probe Primitive: interact when already within one stride of an un-probed entity
        probe_hop = find_unprobed_adjacent_action(
            entities=entities,
            ego=(mr, mc),
            step_stride=step_stride,
            non_motion=non_motion,
            fatal_features=self._fatal_features,
            terminal_success_features=self._terminal_success_features,
            sep_count=sep_count,
            entity_probe_done=self._entity_probe_done,
            probed_entity_actions=self._probed_entity_actions,
            param_key_fn=canonical_param_key,
            moving_features=moving_features,
        )
        if probe_hop is not None:
            p_aid, p_prm, p_rid = probe_hop
            return self._build_stream_execution(
                [PlannedStep(action_id=p_aid, params=p_prm, rule_id=p_rid)],
                goal_id="entity_probe",
                branch="epistemic_entity_probe",
                confidence=0.75,
                workspace=workspace,
                services=services,
                execute_in_vm=execute_in_vm,
            )

        # 1b. Duplicate-vector slip recalibration on safe open interior cells
        if len(move_acts) >= 2 and self._recalibration_probes < 6:
            vec_groups: dict[tuple[int, int], list[tuple[str | int, dict[str, Any] | None]]] = {}
            for aid, prm, vec in move_acts:
                if prm is None:
                    vec_groups.setdefault((int(vec[0]), int(vec[1])), []).append((aid, prm))
            colliding = [grp for grp in vec_groups.values() if len(grp) >= 2]
            if colliding:
                recal_cands: list[tuple[int, str, str | int, dict[str, Any] | None]] = []
                sig_now = observation.resolved_signature()
                for grp in colliding:
                    max_grp_obs = max(
                        sum(self._motion_histograms.get((a, ""), {}).values()) for a, _ in grp
                    )
                    for aid, prm in grp:
                        if (
                            self._is_memory_blocked(observation.facts, aid)
                            or self.is_prefix_failed(sig_now, aid, prm)
                            or self._is_fatal_step(observation, aid, prm)
                        ):
                            continue
                        hist_a = self._motion_histograms.get((aid, ""), {})
                        n_obs = sum(hist_a.values())
                        sorted_counts = sorted(hist_a.values(), reverse=True)
                        is_ambiguous = (
                            len(sorted_counts) < 2
                            or (sorted_counts[0] - sorted_counts[1]) <= 1
                            or n_obs < max_grp_obs
                        )
                        if n_obs <= 4 and is_ambiguous:
                            recal_cands.append((n_obs, str(aid), aid, prm))
                if recal_cands:
                    caution_here: set[tuple[int, int]] = set(self._fatal_positions)
                    for ent in entities:
                        ef_c = int(ent.get("feat", -1))
                        if ef_c not in self._terminal_success_features:
                            caution_here.update(extract_entity_footprint(ent))
                    step_s = max(1, step_stride)
                    cardinals = (
                        (mr - step_s, mc),
                        (mr + step_s, mc),
                        (mr, mc - step_s),
                        (mr, mc + step_s),
                    )
                    no_caution_adj = all(pt not in caution_here for pt in cardinals)
                    open_nbrs = sum(
                        1
                        for rr, cc in cardinals
                        if 0 <= rr < H and 0 <= cc < W and (rr, cc) not in obstacles
                    )
                    if no_caution_adj and open_nbrs >= 3:
                        recal_cands.sort(key=lambda item: (item[0], item[1]))
                        _, _, r_aid, r_prm = recal_cands[0]
                        self._recalibration_probes += 1
                        return self._build_stream_execution(
                            [
                                PlannedStep(
                                    action_id=r_aid,
                                    params=r_prm,
                                    rule_id="recalibrate_slip_action",
                                )
                            ],
                            goal_id="slip_recalibration",
                            branch="slip_recalibration",
                            confidence=0.72,
                            workspace=workspace,
                            services=services,
                            execute_in_vm=execute_in_vm,
                        )

        # 2. Rank reachable candidate targets via Spelke priors & compose approach+interact synergies
        hard_fatal = self.current_context_hard_fatal_features()
        causal_boosts = resolve_causal_precondition_boosts(
            entities=entities,
            transition_kb=self.transition_kb,
            step_blocked_targets=self._step_blocked_targets,
            goal_features=self._terminal_success_features,
        )
        non_motion_avail = {aid for aid, _ in non_motion}
        for pre_f in self._causal_affordance.get_precondition_target_features(non_motion_avail):
            if pre_f not in hard_fatal:
                causal_boosts[pre_f] = min(causal_boosts.get(pre_f, 10), 3)
        for dep_f in self._causal_affordance.get_dependency_target_features(observation.facts):
            if dep_f not in hard_fatal:
                causal_boosts[dep_f] = min(causal_boosts.get(dep_f, 10), 4)
        cut_set_cells: set[tuple[int, int]] | None = None
        if sep_count > 0 and H * W <= 4096:
            unreachable_goals: list[tuple[int, int]] = []
            seen_ugoals: set[tuple[int, int]] = set()
            for ent in entities:
                if not ent.get("reachable"):
                    upos = (int(ent["pos"][0]), int(ent["pos"][1]))
                    if upos not in seen_ugoals:
                        seen_ugoals.add(upos)
                        unreachable_goals.append(upos)
                        if len(unreachable_goals) >= 4:
                            break
            if unreachable_goals:
                gate_probe_blocked = set(obstacles)
                passability_degrees: dict[tuple[int, int], float] = {}
                for ent in entities:
                    if not ent.get("reachable"):
                        continue
                    ef_ent = int(ent.get("feat", -1))
                    if ef_ent in self._terminal_success_features or int(ent.get("size", 1)) != 1:
                        continue
                    epos = (int(ent["pos"][0]), int(ent["pos"][1]))
                    if epos == (mr, mc):
                        continue
                    gate_probe_blocked.add(epos)
                    ev = self.transition_kb.evaluate_transition(ef_ent, locus=epos)
                    mu = float(ev.prior_pass)
                    if ev.mutates_state:
                        mu = min(1.0, mu + 0.35)
                    if (epos, ef_ent) in self._step_blocked_targets:
                        mu *= 0.5
                    passability_degrees[epos] = mu
                cut_union: set[tuple[int, int]] = set()
                for u_pos in unreachable_goals:
                    cut_res = TopologicalCutSetAnalyzer.analyze_cut_set(
                        start=(mr, mc),
                        goal=u_pos,
                        blocked_nodes=gate_probe_blocked,
                        grid_shape=(H, W),
                        step_size=step_stride,
                        passability_degrees=passability_degrees or None,
                    )
                    if cut_res.cut_set:
                        cut_union.update(cut_res.cut_set)
                cut_set_cells = cut_union
        candidates, fatal_cells = rank_pursuit_targets(
            entities=entities,
            move_acts=move_acts,
            non_motion=non_motion,
            fatal_features=self._fatal_features,
            fatal_shapes=self._fatal_shapes,
            terminal_success_features=self._terminal_success_features,
            terminal_success_shapes=self._terminal_success_shapes,
            fatal_positions=self._fatal_positions,
            step_blocked_targets=self._step_blocked_targets,
            entity_probe_done=self._entity_probe_done,
            probed_entity_actions=self._probed_entity_actions,
            separated_features=self._separated_features,
            coupled_features=self._coupled_features,
            sep_count=sep_count,
            param_key_fn=canonical_param_key,
            moving_features=moving_features,
            feature_risk_fn=self.feature_lethal_prob,
            feature_goal_fn=self.feature_goal_prob,
            hard_fatal_features=hard_fatal,
            feature_priority_boosts=causal_boosts,
            obstacles=obstacles,
            newly_unlocked_features=self._newly_unlocked_features,
            cut_set_cells=cut_set_cells,
            ego_pos=(mr, mc),
            repeatable_visits=self._affordance_map.repeatable_entity_visits,
        )
        # Prevent soft cross-seed suspects from self-poisoning Dijkstra when we chose to explore them
        candidate_feats = {int(ent.get("feat", -1)) for _, ent in candidates}
        if candidate_feats & (self._fatal_features - hard_fatal):
            fatal_cells = set(self._fatal_positions)
            for ent in entities:
                if is_entity_of_kind(ent, hard_fatal, self._fatal_shapes):
                    fatal_cells.update(extract_entity_footprint(ent))

        frontiers = list(pg.get("frontiers") or ()) or self._affordance_map.frontier_cells((mr, mc))
        has_param_opts = any(prm is not None for _, prm in observation.candidate_bindings)
        td_raw = observation.facts.get("template_diff")
        has_unmet_td = isinstance(td_raw, (int, float)) and td_raw > 0
        if (
            move_acts
            and all(v[0] == 0 for _, _, v in move_acts)
            and not (sep_count > 0 and has_param_opts and has_unmet_td)
        ):
            recent_cols = {
                t[6].get("ego_c")
                for t in self.episode_trajectory[-16:]
                if len(t) > 6 and isinstance(t[6], Mapping) and t[6].get("ego_r") == mr
            }
            row_f: list[tuple[int, int]] = []
            seen_f = {tuple(pt) for pt in frontiers}
            cand_cols = [int(ent["pos"][1]) for ent in entities]
            if not has_unmet_td:
                cand_cols.extend([0, W - 1])
            for col in cand_cols:
                pt = (mr, col)
                if (
                    pt != (mr, mc)
                    and 0 <= pt[1] < W
                    and pt[1] not in recent_cols
                    and pt not in obstacles
                    and pt not in fatal_cells
                    and pt not in seen_f
                ):
                    seen_f.add(pt)
                    row_f.append(pt)
            if row_f:
                frontiers = [*frontiers, *row_f]
        if not candidates and not frontiers:
            return None

        start_sig = observation.resolved_signature()
        walkable_entity_cells: set[tuple[int, int]] = set()
        all_entity_cells: set[tuple[int, int]] = set()
        moving_entity_cells: set[tuple[int, int]] = set()
        multi_entity_cells: set[tuple[int, int]] = set()
        cell_risk_map: dict[tuple[int, int], float] = {}
        for e in entities:
            footprint = extract_entity_footprint(e)
            epos_e = (int(e["pos"][0]), int(e["pos"][1]))
            ef_e = int(e.get("feat", -1))
            is_walked = (
                self._affordance_map.repeatable_entity_visits.get((epos_e, ef_e), 0) >= 1
                and (epos_e, ef_e) not in self._step_blocked_targets
                and ef_e not in self._fatal_features
                and ef_e not in hard_fatal
            )
            if is_walked:
                walkable_entity_cells.update(footprint)
            all_entity_cells.update(footprint)
            if ef_e in moving_features:
                moving_entity_cells.update(footprint)
            if (
                not is_walked
                and ef_e not in self._terminal_success_features
                and (int(e.get("count", 0)) >= 2 or int(e.get("size", 1)) >= 2)
            ):
                multi_entity_cells.update(footprint)
                for pt in footprint:
                    cell_risk_map[pt] = max(cell_risk_map.get(pt, 0.0), 1000.0)
            risk_val = self.feature_expected_risk(ef_e)
            if risk_val > 0.0 and not is_walked:
                for pt in footprint:
                    cell_risk_map[pt] = max(cell_risk_map.get(pt, 0.0), risk_val)

        slip_rate = self._empirical_slip_rate()
        neuromod = services.neuromodulation if services is not None else None
        caution_scale = (
            max(0.8, min(2.0, float(neuromod.get_threshold_factor())))
            if neuromod is not None
            else 1.0
        )
        if caution_scale != 1.0 and cell_risk_map:
            for pt in cell_risk_map:
                cell_risk_map[pt] *= caution_scale

        def _attach_pursuit_expected(steps_in: Sequence[PlannedStep]) -> list[PlannedStep]:
            cr, cc = mr, mc
            out: list[PlannedStep] = []
            for st in steps_in:
                exp_eff: dict[str, Any] = dict(st.expected_effects) if st.expected_effects else {}
                if (
                    st.rule_id in ("pursuit_hop", "spacetime_hop", "spacetime_evade")
                    and not exp_eff
                ):
                    vec = self._motion_vectors.get((st.action_id, canonical_param_key(st.params)))
                    if vec is not None:
                        cr, cc = cr + vec[0], cc + vec[1]
                        exp_eff = {"ego_r": cr, "ego_c": cc}
                elif st.rule_id == "spacetime_wait" and not exp_eff:
                    exp_eff = {"ego_r": cr, "ego_c": cc}
                out.append(
                    PlannedStep(
                        action_id=st.action_id,
                        params=st.params,
                        rule_id=st.rule_id,
                        expected_effects=exp_eff,
                    )
                )
            return out

        def _first_step_blocked(aid: str | int, prm: dict[str, Any] | None) -> bool:
            return self.is_prefix_failed(start_sig, aid, prm) or self._is_fatal_step(
                observation, aid, prm
            )

        seek_rep, rep_feats, rep_pos = self._causal_affordance.should_seek_replenish(
            observation.facts
        )
        if seek_rep:
            rep_targets: list[tuple[tuple[int, int], int, set[tuple[int, int]]]] = []
            for ent in entities:
                ef_r = int(ent.get("feat", -1))
                pos_r = (int(ent["pos"][0]), int(ent["pos"][1]))
                if (ef_r in rep_feats or pos_r in rep_pos) and ef_r not in hard_fatal:
                    rep_targets.append((pos_r, ef_r, extract_entity_footprint(ent) or {pos_r}))
            if not rep_targets:
                for pos_r in sorted(rep_pos):
                    rep_targets.append((pos_r, -3, {pos_r}))
            for r_pos, r_feat, r_cells in rep_targets:
                if r_pos == (mr, mc):
                    continue
                rep_hops = plan_geodesic_reach(
                    start=(mr, mc),
                    target_pos=r_pos,
                    target_feat=r_feat,
                    target_cells=r_cells,
                    shape=(H, W),
                    move_acts=move_acts,
                    obstacles=obstacles,
                    fatal_cells=fatal_cells,
                    other_entities=all_entity_cells - r_cells,
                    dir_blocked_targets=self._dir_blocked_targets,
                    first_step_blocked_fn=_first_step_blocked,
                    adj_only=False,
                    step_stride=step_stride,
                )
                if rep_hops:
                    rep_found = _attach_pursuit_expected(
                        [PlannedStep(action_id=a, params=p, rule_id=r) for a, p, r in rep_hops]
                    )
                    if not self._is_oscillating_partial_step(
                        start_sig, rep_found[0], reaches_top_goal=True
                    ):
                        return self._build_stream_execution(
                            rep_found,
                            goal_id="resource_replenish",
                            branch="resource_replenish_subgoal",
                            confidence=0.84,
                            workspace=workspace,
                            services=services,
                            execute_in_vm=execute_in_vm,
                        )

        for _, ent in candidates:
            tpos = (int(ent["pos"][0]), int(ent["pos"][1]))
            target_cells = extract_entity_footprint(ent) or {tpos}
            ef = int(ent["feat"])
            adj_only = (tpos, ef) in self._step_blocked_targets
            if adj_only and any(
                is_axial_adjacent((mr, mc), pt, step_stride) for pt in target_cells
            ):
                continue
            other_entities = all_entity_cells - target_cells - walkable_entity_cells

            reach_hops: list[tuple[str | int, dict[str, Any] | None, str]] | None = None
            used_spacetime = False
            if moving_features or has_dynamic_fatal:
                static_other = other_entities - moving_entity_cells
                reach_hops = plan_spacetime_reach(
                    start=(mr, mc),
                    target_cells=target_cells,
                    shape=(H, W),
                    move_acts=move_acts,
                    wait_action=non_motion[0] if non_motion else None,
                    obstacles=obstacles,
                    static_fatal_cells=fatal_cells,
                    static_other_entities=static_other,
                    tracks=self._entity_tracker.tracks,
                    intent_predictor=self._entity_tracker.intent_predictor,
                    fatal_features=self._fatal_features,
                    fatal_shapes=self._fatal_shapes,
                    first_step_blocked_fn=_first_step_blocked,
                    adj_only=adj_only,
                    step_stride=step_stride,
                    feature_risk_fn=self.feature_lethal_prob,
                )
                used_spacetime = reach_hops is not None

            used_ssp = False
            if reach_hops is None and slip_rate > 0.03:
                reach_hops = plan_stochastic_shortest_path(
                    start=(mr, mc),
                    target_cells=target_cells,
                    shape=(H, W),
                    move_acts=move_acts,
                    obstacles=obstacles,
                    other_entities=other_entities,
                    fatal_cells=fatal_cells,
                    cell_risk_map=cell_risk_map,
                    motion_histograms=self._motion_histograms,
                    global_slip_rate=slip_rate,
                    first_step_blocked_fn=_first_step_blocked,
                    param_key_fn=canonical_param_key,
                    adj_only=adj_only,
                    step_stride=step_stride,
                )
                used_ssp = reach_hops is not None

            if reach_hops is None:
                risk_sources = fatal_cells | (multi_entity_cells - target_cells)
                clearance_cells: set[tuple[int, int]] | None = None
                if risk_sources:
                    c_adj: set[tuple[int, int]] = set()
                    for rr, cc in risk_sources:
                        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                            pt = (rr + dr, cc + dc)
                            if (
                                0 <= pt[0] < H
                                and 0 <= pt[1] < W
                                and pt != (mr, mc)
                                and pt not in target_cells
                                and pt not in obstacles
                                and pt not in risk_sources
                            ):
                                c_adj.add(pt)
                    if c_adj:
                        clearance_cells = c_adj
                reach_hops = plan_geodesic_reach(
                    start=(mr, mc),
                    target_pos=tpos,
                    target_feat=ef,
                    target_cells=target_cells,
                    shape=(H, W),
                    move_acts=move_acts,
                    obstacles=obstacles,
                    fatal_cells=fatal_cells,
                    other_entities=other_entities,
                    dir_blocked_targets=self._dir_blocked_targets,
                    first_step_blocked_fn=_first_step_blocked,
                    adj_only=adj_only,
                    step_stride=step_stride,
                    slip_risk_cells=clearance_cells,
                    slip_risk_penalty=(80 if slip_rate > 0.0 else 4),
                )

            if used_spacetime and reach_hops:
                # Short closed-loop horizon under dynamic agents so velocities refresh continuously
                reach_hops = reach_hops[:2]

            found: list[PlannedStep] | None = (
                [
                    PlannedStep(action_id=aid, params=prm, rule_id=rid)
                    for aid, prm, rid in reach_hops
                ]
                if reach_hops
                else None
            )
            if found and has_dynamic_fatal and not used_spacetime:
                safe_hops = verify_or_evade_trajectory(
                    hops=[(st.action_id, st.params, st.rule_id) for st in found],
                    ego=(mr, mc),
                    shape=(H, W),
                    move_acts=move_acts,
                    non_motion=non_motion,
                    obstacles=obstacles,
                    fatal_cells=fatal_cells,
                    motion_vectors=self._motion_vectors,
                    param_key_fn=canonical_param_key,
                    is_trajectory_safe_fn=lambda shp, pts: (
                        self._entity_tracker.is_grid_trajectory_safe(
                            shp,
                            pts,
                            blocked_cells=obstacles,
                            fatal_features=self._fatal_features,
                            fatal_shapes=self._fatal_shapes,
                        )
                    ),
                    is_step_safe_fn=lambda shp, p0, p1: self._entity_tracker.is_grid_step_safe(
                        shp,
                        p0,
                        p1,
                        blocked_cells=obstacles,
                        fatal_features=self._fatal_features,
                        fatal_shapes=self._fatal_shapes,
                    ),
                )
                found = (
                    [PlannedStep(action_id=a, params=p, rule_id=r) for a, p, r in safe_hops]
                    if safe_hops
                    else None
                )
            if found:
                # Bind reach + probe into a coordinated Option synergy when approaching an un-probed target
                if found[0].rule_id == "pursuit_hop" and reach_hops is not None:
                    bound_hops = compose_reach_and_probe_synergy(
                        reach_hops=reach_hops,
                        target_pos=tpos,
                        target_feat=ef,
                        adj_only=adj_only,
                        non_motion=non_motion,
                        entity_probe_done=self._entity_probe_done,
                        probed_entity_actions=self._probed_entity_actions,
                        param_key_fn=canonical_param_key,
                    )
                    found = [
                        PlannedStep(action_id=aid, params=prm, rule_id=rid)
                        for aid, prm, rid in bound_hops
                    ]
                found = _attach_pursuit_expected(found)
                is_goal_feat = ef in self._terminal_success_features
                is_uniform_stride_slip = (
                    slip_rate > 0.03
                    and bool(self._motion_histograms)
                    and all(
                        (abs(dr) + abs(dc)) == step_stride
                        for hist in self._motion_histograms.values()
                        for dr, dc in hist
                    )
                )
                first_rec = self.experience_ledger.get(
                    (start_sig, found[0].action_id, canonical_param_key(found[0].params))
                )
                allow_ssp_retry = used_ssp and (
                    self._nondeterministic_transitions > 0
                    or is_uniform_stride_slip
                    or first_rec is None
                    or first_rec.attempts < 2
                )
                is_looping_pursuit = (
                    False
                    if (
                        allow_ssp_retry
                        or (
                            not used_spacetime
                            and len(found) >= 2
                            and (tpos, ef) not in self._probed_entity_actions
                            and (tpos, ef) not in self._step_blocked_targets
                            and not self._affordance_map.repeatable_entity_visits.get((tpos, ef))
                        )
                    )
                    else self._is_oscillating_partial_step(
                        start_sig, found[0], reaches_top_goal=is_goal_feat
                    )
                ) or (
                    (used_spacetime or has_param_opts)
                    and not is_goal_feat
                    and len(self.episode_trajectory) >= 8
                    and len({t[0] for t in self.episode_trajectory[-8:]})
                    <= (3 if used_spacetime else 4)
                )
                if is_looping_pursuit:
                    continue
                return self._build_stream_execution(
                    found,
                    goal_id=f"target_feat_{ef}",
                    branch="spacetime_pursuit" if used_spacetime else "topological_pursuit",
                    confidence=0.82,
                    workspace=workspace,
                    services=services,
                    execute_in_vm=execute_in_vm,
                )
            elif not adj_only and 1 <= abs(mr - tpos[0]) + abs(mc - tpos[1]) <= step_stride:
                self._step_blocked_targets.add((tpos, ef))

        for raw_pt in frontiers:
            fpos = (int(raw_pt[0]), int(raw_pt[1]))
            if fpos == (mr, mc) or fpos in obstacles or fpos in fatal_cells:
                continue
            frontier_hops = plan_geodesic_reach(
                start=(mr, mc),
                target_pos=fpos,
                target_feat=-2,
                target_cells={fpos},
                shape=(H, W),
                move_acts=move_acts,
                obstacles=obstacles,
                fatal_cells=fatal_cells,
                other_entities=all_entity_cells,
                dir_blocked_targets=self._dir_blocked_targets,
                first_step_blocked_fn=_first_step_blocked,
                adj_only=False,
                step_stride=step_stride,
            )
            if frontier_hops:
                f_steps = _attach_pursuit_expected(
                    [
                        PlannedStep(action_id=aid, params=prm, rule_id=rid)
                        for aid, prm, rid in frontier_hops
                    ]
                )
                return self._build_stream_execution(
                    f_steps,
                    goal_id="shroud_frontier",
                    branch="shroud_frontier",
                    confidence=0.72,
                    workspace=workspace,
                    services=services,
                    execute_in_vm=execute_in_vm,
                )
        return None

    def _resolve_continuous_goal_xy(
        self: UniversalSymbolicPlanner,
        observation: SymbolicObservation,
        pg: Mapping[str, Any] | None,
    ) -> tuple[float, float] | None:
        """Resolve a continuous target ``(gx, gy)`` from GoalSpecs, facts, or entities."""
        for g in list(observation.goals) + list(self.goals.values()):
            tf = getattr(g, "target_facts", None) or {}
            gx = tf.get("agent_x", tf.get("goal_x"))
            gy = tf.get("agent_y", tf.get("goal_y"))
            if isinstance(gx, (int, float)) and isinstance(gy, (int, float)):
                return float(gx), float(gy)
        fx = observation.facts.get("goal_x")
        fy = observation.facts.get("goal_y")
        if isinstance(fx, (int, float)) and isinstance(fy, (int, float)):
            return float(fx), float(fy)
        if isinstance(pg, Mapping):
            shape = pg.get("shape") or (10, 10)
            h_cells = int(shape[0])
            entities = [
                e
                for e in (pg.get("entities") or ())
                if int(e.get("feat", -1)) not in self._fatal_features
            ]
            entities.extend(self._entity_tracker.occluded_entities())
            targets = [e for e in entities if int(e.get("count", 0)) == 1 and e.get("reachable")]
            if not targets:
                targets = [
                    e for e in entities if int(e.get("feat", -1)) not in self._fatal_features
                ]
            if targets:
                tr, tc = tuple(targets[0]["pos"])
                return float(tc) + 0.5, (float(h_cells) - 0.5) - float(tr)
        return None

    def _plan_bilevel_tamp(
        self: UniversalSymbolicPlanner,
        observation: SymbolicObservation,
        pg: Mapping[str, Any] | None,
        pose: tuple[float, float, float | None, float],
        avail_set: set[str | int],
        *,
        workspace: Any | None = None,
        services: Any | None = None,
        execute_in_vm: bool = True,
    ) -> PlannedExecution | None:
        meta_obs = observation.metadata if isinstance(observation.metadata, Mapping) else {}
        if "continuous_obstacles" not in meta_obs and "symbolic_operators" not in meta_obs:
            return None
        geom = ContinuousWorkspaceGeometry.from_observation(observation, pg)
        tamp_cmd = self._tamp_planner.plan_task_and_motion(
            observation=observation, start_xy=(pose[0], pose[1]), geom=geom, avail_set=avail_set
        )
        if tamp_cmd is None:
            return None
        if tamp_cmd["mode"] == "symbolic_action":
            return self._build_stream_execution(
                [
                    PlannedStep(
                        action_id=tamp_cmd["action_id"],
                        params=tamp_cmd.get("params"),
                        rule_id="tamp_symbolic",
                    )
                ],
                goal_id="tamp_symbolic",
                branch=str(tamp_cmd.get("branch", "tamp_symbolic_action")),
                confidence=0.90,
                workspace=workspace,
                services=services,
                execute_in_vm=execute_in_vm,
            )
        if tamp_cmd["mode"] == "motion_waypoints" and self._actuator_bounds:
            b_hw, tamp_obs = extract_tamp_grid_obstacles(geom)
            wps = tuple(tamp_cmd["waypoints"])
            sg_xy = wps[-1] if len(wps) <= 2 else tuple(tamp_cmd["subgoal_xy"])
            tamp_threats = self._entity_tracker.continuous_threats(
                self._fatal_features,
                self._fatal_shapes,
                h_cells=b_hw[0],
                include_moving=bool(pg.get("continuous")) if isinstance(pg, Mapping) else False,
                goal_features=self._terminal_success_features,
            )
            synth_t = self._continuous_ctrl.synthesize_action(
                observation=observation,
                goal_xy=(float(sg_xy[0]), float(sg_xy[1])),
                obstacles=tamp_obs,
                bounds_hw=b_hw,
                dynamic_threats=tamp_threats,
                waypoints=wps,
            )
            if synth_t is not None and synth_t[0] in avail_set:
                return self._build_stream_execution(
                    [PlannedStep(action_id=synth_t[0], params=synth_t[1], rule_id="tamp_rrt_mpc")],
                    goal_id="tamp_rrt_mpc",
                    branch="tamp_bilevel_rrt_mpc",
                    confidence=0.88,
                    workspace=workspace,
                    services=services,
                    execute_in_vm=execute_in_vm,
                )
        return None

    def _plan_continuous_or_se2(
        self: UniversalSymbolicPlanner,
        observation: SymbolicObservation,
        pg: Mapping[str, Any] | None,
        avail_set: set[str | int],
        *,
        workspace: Any | None = None,
        services: Any | None = None,
        execute_in_vm: bool = True,
    ) -> PlannedExecution | None:
        pose = extract_continuous_pose(observation.facts)
        # 0. Stabilizing iLQR / SE(3) feedback control for unstable equilibria & 3D flight
        if self._actuator_bounds and prefers_ilqr_stabilization(
            observation, observation.facts, has_continuous_actuators=True
        ):
            ilqr_synth = self._ilqr_planner.synthesize_action(observation=observation)
            if ilqr_synth is not None and ilqr_synth[0] in avail_set:
                aid, p_dict = ilqr_synth
                return self._build_stream_execution(
                    [PlannedStep(action_id=aid, params=p_dict, rule_id="ilqr_stabilization")],
                    goal_id="ilqr_stabilization",
                    branch="ilqr_feedback_stabilization",
                    confidence=0.88,
                    workspace=workspace,
                    services=services,
                    execute_in_vm=execute_in_vm,
                )

        # 0b. Generalized R^n / R^m CEM+MPPI continuous optimizer when state_vec, non-pose, or holonomic m>=3
        if self._actuator_bounds and should_use_general_mpc(
            observation.facts, self._actuator_bounds
        ):
            b_hw_g, obs_g, incl_mv_g = extract_grid_obstacles_and_bounds(pg, default_shape=(32, 32))
            thr_g = self._entity_tracker.continuous_threats(
                self._fatal_features,
                self._fatal_shapes,
                h_cells=b_hw_g[0],
                include_moving=incl_mv_g,
                goal_features=self._terminal_success_features,
            )
            gen_synth = self._general_mpc.synthesize_action(
                observation=observation, obstacles=obs_g, bounds_hw=b_hw_g, dynamic_threats=thr_g
            )
            if gen_synth is not None and gen_synth[0] in avail_set:
                aid, p_dict = gen_synth
                return self._build_stream_execution(
                    [PlannedStep(action_id=aid, params=p_dict, rule_id="general_mppi_cem")],
                    goal_id="general_mppi_cem",
                    branch="general_mppi_cem_control",
                    confidence=0.86,
                    workspace=workspace,
                    services=services,
                    execute_in_vm=execute_in_vm,
                )

        if pose is None:
            return None

        # 0c. Bilevel TAMP + sampling RRT* corridor planning for hybrid symbolic/geometric worlds
        tamp_exec = self._plan_bilevel_tamp(
            observation,
            pg,
            pose,
            avail_set,
            workspace=workspace,
            services=services,
            execute_in_vm=execute_in_vm,
        )
        if tamp_exec is not None:
            return tamp_exec

        bounds_hw, obstacles, incl_mv = extract_grid_obstacles_and_bounds(
            pg, default_shape=(64, 64)
        )
        goal_xy = self._resolve_continuous_goal_xy(observation, pg)
        if goal_xy is None:
            return None
        threats = self._entity_tracker.continuous_threats(
            self._fatal_features,
            self._fatal_shapes,
            h_cells=bounds_hw[0],
            include_moving=incl_mv,
            goal_features=self._terminal_success_features,
        )

        # 1. Continuous Box-bounded actuators (steering/throttle/velocity MPC)
        if self._actuator_bounds:
            goal_theta, waypoints = extract_goal_heading_and_waypoints(
                list(observation.goals) + list(self.goals.values()),
                observation.metadata,
                pg,
            )
            synth = self._continuous_ctrl.synthesize_action(
                observation=observation,
                goal_xy=goal_xy,
                obstacles=obstacles,
                bounds_hw=bounds_hw,
                dynamic_threats=threats,
                goal_theta=goal_theta,
                waypoints=waypoints,
            )
            if synth is not None and synth[0] in avail_set:
                aid, p_dict = synth
                return self._build_stream_execution(
                    [PlannedStep(action_id=aid, params=p_dict, rule_id="continuous_mpc")],
                    goal_id="continuous_mpc",
                    branch="continuous_mpc_control",
                    confidence=0.86,
                    workspace=workspace,
                    services=services,
                    execute_in_vm=execute_in_vm,
                )

        # 2. Only delay SE(2) planning for un-probed actions if all learned actions currently decelerate
        if should_delay_se2_for_deceleration(
            actuator_bounds=self._actuator_bounds,
            se2_saw_heading=self._se2_model.saw_heading,
            se2_effects=self._se2_model.effects,
            trajectory_len=len(self.episode_trajectory),
            avail_set=avail_set,
            non_motion_actions=self._non_motion_actions,
            prefix_failed_fn=self.is_prefix_failed,
            state_sig=observation.resolved_signature(),
        ):
            return None

        # 3. Discrete SE(2) non-holonomic hybrid A* when heading/rotation dynamics are active
        if self._se2_model.is_active and pose[2] is not None:
            se2_path = self._se2_model.plan_hybrid_astar(
                start_pose=(pose[0], pose[1], pose[2], pose[3]),
                goal_xy=goal_xy,
                bounds_hw=bounds_hw,
                obstacles=obstacles,
                avail_set=avail_set,
                param_registry=self._param_registry,
                dynamic_threats=threats,
            )
            if se2_path:
                steps = [
                    PlannedStep(action_id=aid, params=prm, rule_id="se2_hybrid_astar")
                    for aid, prm, _ in se2_path[: (1 if threats else len(se2_path))]
                ]
                return self._build_stream_execution(
                    steps,
                    goal_id="se2_navigation",
                    branch="se2_hybrid_astar",
                    confidence=0.88,
                    workspace=workspace,
                    services=services,
                    execute_in_vm=execute_in_vm,
                )
        return None

    def _plan_perceptual_topology(
        self: UniversalSymbolicPlanner,
        observation: SymbolicObservation,
        avail_set: set[str | int],
        *,
        workspace: Any | None = None,
        services: Any | None = None,
        execute_in_vm: bool = True,
    ) -> PlannedExecution | None:
        pg = (
            observation.metadata.get("perceptual_graph")
            if isinstance(observation.metadata, Mapping)
            else None
        )
        if not isinstance(pg, Mapping):
            return None

        # Stage 0: Calibrate un-probed zero-parameter actions safely before topological pathing
        zero_param_bindings = {aid for aid, prm in observation.candidate_bindings if prm is None}
        has_point_bindings = any(prm is not None for _, prm in observation.candidate_bindings)
        uncalibrated_zero = [
            aid
            for aid in sorted(avail_set, key=str)
            if (not observation.candidate_bindings or aid in zero_param_bindings)
            and (aid, "") not in self._motion_vectors
            and (aid, "") not in self._metric_vectors
            and (aid, "") not in self._non_motion_actions
            and (aid, "") not in self._se2_model.effects
            and not self.is_prefix_failed(observation.resolved_signature(), aid, None)
        ]
        if uncalibrated_zero and len(self.episode_trajectory) < 10:
            return None

        if pg.get("continuous"):
            detour = self._plan_kinematic_detour(
                observation,
                pg,
                avail_set,
                workspace=workspace,
                services=services,
                execute_in_vm=execute_in_vm,
            )
            if detour is not None:
                return detour

        move_acts = [
            (aid, self._param_registry.get(pk), vec)
            for (aid, pk), vec in sorted(self._motion_vectors.items(), key=lambda x: str(x[0]))
            if aid in avail_set
        ]
        if not move_acts:
            return None

        coupled_exec = self._plan_coupled_transfer(
            pg,
            move_acts,
            workspace=workspace,
            services=services,
            execute_in_vm=execute_in_vm,
        )
        if coupled_exec is not None:
            return coupled_exec

        pursuit_exec = self._plan_entity_pursuit(
            observation,
            pg,
            avail_set,
            move_acts,
            workspace=workspace,
            services=services,
            execute_in_vm=execute_in_vm,
        )
        if pursuit_exec is not None:
            if has_point_bindings:
                if self._best_goal_dist < self._pursuit_last_best_dist - 1e-6:
                    self._pursuit_last_best_dist = self._best_goal_dist
                    self._pursuit_stagnation = 0
                else:
                    self._pursuit_stagnation += 1
                    if self._pursuit_stagnation >= 10:
                        self._pursuit_stagnation = 0
                        return None
            return pursuit_exec

        # Allow untried point-bindings (e.g., parameterized actuation) if entity pursuit exhausted
        if has_point_bindings:
            return None
        return None

    def _finalize_execution(
        self: UniversalSymbolicPlanner, execution: PlannedExecution
    ) -> PlannedExecution:
        if execution.steps:
            self._pending_expected_effects = dict(execution.steps[0].expected_effects)
        return execution

    def _plan_hierarchical_step(
        self: UniversalSymbolicPlanner,
        observation: SymbolicObservation,
        pg_here: Mapping[str, Any] | None,
        avail_ids: Sequence[str | int],
        avail_set: set[str | int],
        *,
        workspace: Any | None = None,
        services: Any | None = None,
        execute_in_vm: bool = True,
    ) -> PlannedExecution | None:
        """Dispatch hierarchical STN+MILP / multi-agent / TAMP coordinator decisions."""
        meta_plan = observation.metadata if isinstance(observation.metadata, Mapping) else {}
        if not has_hierarchical_metadata(meta_plan, self._hierarchical.shared_blackboard):
            return None
        pose_h = extract_continuous_pose(observation.facts)
        b_hw_h, _, incl_mv_h = extract_grid_obstacles_and_bounds(pg_here, default_shape=(32, 32))
        threats_h = self._entity_tracker.continuous_threats(
            self._fatal_features,
            self._fatal_shapes,
            h_cells=b_hw_h[0],
            include_moving=incl_mv_h,
            goal_features=self._terminal_success_features,
        )
        hier_dec = self._hierarchical.plan_step(
            observation=observation,
            pg=pg_here,
            pose=pose_h,
            avail_ids=list(avail_ids),
            avail_set=avail_set,
            has_continuous_actuators=bool(self._actuator_bounds),
            scheduler=self._scheduler,
            tamp_planner=self._tamp_planner,
            threats=tuple(threats_h),
            goal_xy=self._resolve_continuous_goal_xy(observation, pg_here),
            workspace=workspace,
        )
        if hier_dec is None:
            return None
        if (
            hier_dec.mode in ("schedule_only", "discrete_wait", "symbolic_action")
            and hier_dec.action_id in avail_set
        ):
            return self._build_stream_execution(
                [
                    PlannedStep(
                        action_id=hier_dec.action_id,
                        params=hier_dec.params,
                        rule_id=hier_dec.branch,
                    )
                ],
                goal_id=hier_dec.branch,
                branch=hier_dec.branch,
                confidence=hier_dec.confidence,
                workspace=workspace,
                services=services,
                execute_in_vm=execute_in_vm,
            )
        if (
            hier_dec.mode == "continuous_control"
            and hier_dec.goal_xy is not None
            and self._actuator_bounds
        ):
            synth_h = (
                self._general_mpc.synthesize_action(
                    observation=observation,
                    obstacles=hier_dec.obstacles,
                    bounds_hw=hier_dec.bounds_hw,
                    dynamic_threats=hier_dec.threats,
                    max_speed=hier_dec.speed_limit,
                )
                if should_use_general_mpc(observation.facts, self._actuator_bounds)
                else self._continuous_ctrl.synthesize_action(
                    observation=observation,
                    goal_xy=hier_dec.goal_xy,
                    obstacles=hier_dec.obstacles,
                    bounds_hw=hier_dec.bounds_hw,
                    dynamic_threats=hier_dec.threats,
                    waypoints=hier_dec.waypoints,
                    max_speed=hier_dec.speed_limit,
                )
            )
            if synth_h is not None and synth_h[0] in avail_set:
                return self._build_stream_execution(
                    [PlannedStep(action_id=synth_h[0], params=synth_h[1], rule_id=hier_dec.branch)],
                    goal_id=hier_dec.branch,
                    branch=hier_dec.branch,
                    confidence=hier_dec.confidence,
                    workspace=workspace,
                    services=services,
                    execute_in_vm=execute_in_vm,
                )
        return None

    def _plan_belief_mcts_step(
        self: UniversalSymbolicPlanner,
        observation: SymbolicObservation,
        state_sig: bytes,
        avail_ids: Sequence[str | int],
        avail_set: set[str | int],
        *,
        allow_voi_lookahead: bool = False,
        workspace: Any | None = None,
        services: Any | None = None,
        execute_in_vm: bool = True,
    ) -> PlannedExecution | None:
        """Run POMCP / MCTS belief-tree lookahead for stochastic branching or VOI ambiguity."""
        raw_parts = (
            observation.metadata.get("belief_particles")
            if isinstance(observation.metadata, Mapping)
            else None
        )
        particles = tuple(p for p in (raw_parts or ()) if isinstance(p, bytes))
        local_branching = any(
            k[0] == state_sig and len(b) >= 2 for k, b in self._belief_tree.model.outcomes.items()
        )
        wm = (
            observation.metadata.get("world_model_context")
            if isinstance(observation.metadata, Mapping)
            else None
        )
        has_wm_context = isinstance(wm, Mapping) and bool(
            wm.get("action_predictions")
            or wm.get("verified_mediators")
            or wm.get("epistemic_targets")
        )
        is_stochastic_mode = self._belief_tree.model.is_stochastic and (
            bool(particles) or local_branching
        )
        has_uncalibrated_zero = any(
            (
                not observation.candidate_bindings
                or any(a == aid and p is None for a, p in observation.candidate_bindings)
            )
            and (aid, "") not in self._motion_vectors
            and (aid, "") not in self._metric_vectors
            and (aid, "") not in self._non_motion_actions
            and (aid, "") not in self._se2_model.effects
            and not self.is_prefix_failed(state_sig, aid, None)
            for aid in avail_set
        )
        is_voi_mode = (
            allow_voi_lookahead
            and not has_uncalibrated_zero
            and len(self.episode_trajectory) >= 12
            and self._plan_composer.no_progress_streak >= 8
            and (has_wm_context and bool(self._belief_tree.model.outcomes))
        )
        if not ((is_stochastic_mode or is_voi_mode) and not self._actuator_bounds):
            return None
        mcts_cands = filter_stochastic_mcts_candidates(
            state_sig=state_sig,
            avail_ids=avail_ids,
            avail_set=avail_set,
            candidate_bindings=observation.candidate_bindings,
            edges_here=self.transition_graph.get(state_sig, {}),
            outcomes=self._belief_tree.model.outcomes,
            unsafe_fn=lambda sg, aid, prm: (
                self.is_dead_end(sg, aid, prm)
                or self.is_prefix_failed(sg, aid, prm)
                or self._is_memory_blocked(observation.facts, aid)
                or self._is_fatal_step(observation, aid, prm)
                or self._is_oscillating_partial_step(
                    sg, PlannedStep(action_id=aid, params=prm), reaches_top_goal=False
                )
            ),
            param_key_fn=canonical_param_key,
        )
        if not mcts_cands:
            return None
        g_list = list(observation.goals) or list(self.goals.values())
        g_eval = g_list[0].evaluate_distance if g_list else None
        has_param_mcts = any(prm is not None for _, prm in observation.candidate_bindings)
        if self._best_goal_dist < self._mcts_ref_best_dist - 1e-6:
            self._mcts_ref_best_dist = self._best_goal_dist
            self._mcts_calls_no_gain = 0
        else:
            self._mcts_calls_no_gain += 1
            if self._mcts_calls_no_gain >= (
                4 if (g_list and has_param_mcts) else (12 if g_list else 8)
            ):
                return None
        meta_map = observation.metadata if isinstance(observation.metadata, Mapping) else None
        action_priors = extract_belief_action_priors(meta_map, mcts_cands)
        for aid, prm, pk in mcts_cands:
            attr_sig = self._extract_binding_attr_sig(aid, prm, meta_map)
            if is_proven_inert_candidate(
                aid, meta_map, attr_sig, self._lifted_class_stats, self._causal_affordance, pk
            ):
                action_priors[(aid, pk)] = -1.5
            elif attr_sig is not None:
                lstats = self._lifted_class_stats.get((aid, attr_sig))
                if lstats is not None and lstats[1] > 0:
                    action_priors[(aid, pk)] = min(1.2, action_priors.get((aid, pk), 0.0) + 0.45)
        mcts_res = self._belief_tree.plan(
            state_sig=state_sig,
            candidates=mcts_cands,
            belief_particles=particles,
            goal_evaluator=g_eval,
            action_priors=action_priors or None,
        )
        if mcts_res is None:
            return None
        m_aid, m_prm, m_conf = mcts_res
        if self._is_oscillating_partial_step(
            state_sig, PlannedStep(action_id=m_aid, params=m_prm), reaches_top_goal=False
        ):
            return None
        return self._build_stream_execution(
            [PlannedStep(action_id=m_aid, params=m_prm, rule_id="belief_mcts_pomcp")],
            goal_id="belief_mcts_pomcp",
            branch="belief_mcts_pomcp",
            confidence=m_conf,
            workspace=workspace,
            services=services,
            execute_in_vm=execute_in_vm,
        )

    def _find_stalled_transform_hops(
        self: UniversalSymbolicPlanner,
        *,
        state_sig: bytes,
        candidates: Sequence[tuple[str | int, dict[str, Any] | None]],
        metadata: Mapping[str, Any] | None,
        is_blocked_fn: Any,
        is_oscillating_fn: Any,
    ) -> list[tuple[str | int, dict[str, Any] | None, str]] | None:
        if self._plan_composer.no_progress_streak < 3:
            return None

        def _is_inert(a: str | int, p: dict[str, Any] | None) -> bool:
            return is_proven_inert_candidate(
                a,
                metadata,
                self._extract_binding_attr_sig(a, p, metadata),
                self._lifted_class_stats,
                self._causal_affordance,
                canonical_param_key(p),
            )

        return find_stalled_state_transform_hop(
            start_sig=state_sig,
            candidates=candidates,
            edges_map=self.transition_graph,
            motion_vectors=self._motion_vectors,
            param_registry=self._param_registry,
            param_key_fn=canonical_param_key,
            is_blocked_fn=is_blocked_fn,
            is_oscillating_fn=is_oscillating_fn,
            is_inert_fn=_is_inert,
        )
