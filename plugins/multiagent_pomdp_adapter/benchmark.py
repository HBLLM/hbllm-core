"""CLI benchmark for Class-3 Stochastic POMDP (`FrozenLake`, `Blackjack`) & Multi-Agent (`mpe2`)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import gymnasium as gym
from mpe2 import simple_spread_v4, simple_tag_v4

_current_dir = Path(__file__).resolve().parent
_core_dir = _current_dir.parent.parent
if str(_core_dir) not in sys.path:
    sys.path.insert(0, str(_core_dir))

from plugins.multiagent_pomdp_adapter.agent import MultiAgentPOMDPHBLLMAgent
from plugins.multiagent_pomdp_adapter.perception import (
    MPE2PerceptionLifter,
    StochasticMDPPerceptionLifter,
)


def evaluate_stochastic_mdp(
    env_id: str = "FrozenLake-v1",
    *,
    episodes: int = 20,
    max_steps: int = 40,
    seed: int = 0,
) -> dict[str, Any]:
    """Run BeliefTreePlanner across slippery stochastic MDPs or POMDPs."""
    kwargs = {"is_slippery": True} if "frozenlake" in env_id.lower() else {}
    env = gym.make(env_id, **kwargs)
    agent = MultiAgentPOMDPHBLLMAgent(
        f"pomdp_{env_id}", StochasticMDPPerceptionLifter(env_id), seed=seed
    )
    wins = 0
    total_rew = 0.0
    branches: set[str] = set()
    t0 = time.perf_counter()

    try:
        for ep in range(episodes):
            obs, _info = env.reset(seed=seed + ep)
            agent.reset(retain_knowledge=(ep > 0))
            ep_rew = 0.0
            last_r = 0.0
            for _ in range(max_steps):
                act, meta = agent.act(env, obs, env.action_space, reward=last_r)
                branches.add(str(meta.get("branch")))
                obs, rew, term, trunc, _info = env.step(act)
                last_r = float(rew)
                ep_rew += last_r
                if term or trunc:
                    agent.act(
                        env,
                        obs,
                        env.action_space,
                        reward=last_r,
                        terminated=bool(term),
                        truncated=bool(trunc),
                    )
                    break
            total_rew += ep_rew
            if ep_rew > 0:
                wins += 1
    finally:
        env.close()

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "env_id": env_id,
        "episodes": episodes,
        "win_rate": round(wins / max(1, episodes), 3),
        "mean_reward": round(total_rew / max(1, episodes), 3),
        "total_ms": round(elapsed_ms, 1),
        "branches": sorted(branches),
    }


def evaluate_mpe2(
    env_name: str = "simple_spread_v4",
    *,
    episodes: int = 2,
    max_steps: int = 25,
    seed: int = 0,
    render: bool = False,
) -> dict[str, Any]:
    """Run multiple independent HBLLM Core agents concurrently inside PettingZoo MPE2."""
    render_mode = "human" if render else None
    cls = simple_spread_v4 if "spread" in env_name else simple_tag_v4
    env = cls.parallel_env(max_cycles=max_steps, continuous_actions=True, render_mode=render_mode)
    agents: dict[str, MultiAgentPOMDPHBLLMAgent] = {}
    total_rew = 0.0
    steps = 0
    t_acc = 0.0
    branches: set[str] = set()

    try:
        for ep in range(episodes):
            obs_dict, _infos = env.reset(seed=seed + ep)
            if not agents:
                for idx, aid in enumerate(env.possible_agents):
                    agents[aid] = MultiAgentPOMDPHBLLMAgent(
                        f"{env_name}_{aid}",
                        MPE2PerceptionLifter(env_name, aid),
                        seed=seed + idx,
                    )
            for ag in agents.values():
                ag.reset(retain_knowledge=(ep > 0))

            while env.agents:
                acts = {}
                t0 = time.perf_counter()
                for aid in env.agents:
                    act, meta = agents[aid].act(env, obs_dict[aid], env.action_space(aid))
                    acts[aid] = act
                    branches.add(str(meta.get("branch")))
                t_acc += time.perf_counter() - t0
                obs_dict, rew_dict, term_dict, trunc_dict, _infos = env.step(acts)
                total_rew += sum(float(v) for v in rew_dict.values()) / max(1, len(rew_dict))
                steps += 1
    finally:
        env.close()

    return {
        "env_id": env_name,
        "episodes": episodes,
        "mean_reward": round(total_rew / max(1, episodes), 3),
        "mean_step_ms": round((t_acc / max(1, steps)) * 1000.0, 2),
        "branches": sorted(branches),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate Class-3 Belief MCTS & Multi-Agent MPE2")
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args(argv)

    for eid in ("FrozenLake-v1", "Blackjack-v1"):
        res = evaluate_stochastic_mdp(eid, episodes=args.episodes)
        print(
            f"[StochasticMDP {res['env_id']}] win_rate={res['win_rate']:.2f} "
            f"reward={res['mean_reward']:.3f} total_ms={res['total_ms']:.1f} branches={res['branches']}"
        )
    for mpe_name in ("simple_spread_v4", "simple_tag_v4"):
        res = evaluate_mpe2(mpe_name, episodes=2, max_steps=25, render=args.render)
        print(
            f"[MultiAgent {res['env_id']}] reward={res['mean_reward']:.2f} "
            f"step_ms={res['mean_step_ms']:.2f} branches={res['branches']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
