"""CLI benchmark evaluating HBLLM Core (GeneralMPCPlanner) on MuJoCo & Gymnasium tasks."""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym

_current_dir = Path(__file__).resolve().parent
_core_dir = _current_dir.parent.parent
if str(_core_dir) not in sys.path:
    sys.path.insert(0, str(_core_dir))

from plugins.mujoco_adapter.agent import MujocoHBLLMAgent

DEFAULT_ENVS = (
    "Reacher-v5",
    "Pendulum-v1",
    "InvertedPendulum-v5",
    "Swimmer-v5",
    "HalfCheetah-v5",
)


@dataclass
class MujocoEpisodeMetrics:
    env_id: str
    seed: int
    steps: int
    total_reward: float
    mean_step_ms: float
    branches: list[str]


def evaluate_mujoco_env(
    env_id: str,
    *,
    episodes: int = 2,
    max_steps: int = 120,
    base_seed: int = 0,
    render: bool = False,
) -> dict[str, Any]:
    """Run closed-loop HBLLM GeneralMPCPlanner control on one continuous-control task."""
    render_mode = "human" if render else None
    env = gym.make(env_id, render_mode=render_mode)
    agent = MujocoHBLLMAgent(env_id, seed=base_seed)
    results: list[MujocoEpisodeMetrics] = []

    try:
        for ep in range(episodes):
            seed = base_seed + ep
            raw_obs, info = env.reset(seed=seed)
            agent.reset(retain_knowledge=(ep > 0))
            total_reward = 0.0
            steps = 0
            t_acc = 0.0
            branches: set[str] = set()

            for _ in range(max_steps):
                t0 = time.perf_counter()
                act, meta = agent.act(env, raw_obs, info=info)
                t_acc += time.perf_counter() - t0
                branches.add(str(meta.get("branch")))

                raw_obs, reward, terminated, truncated, info = env.step(act)
                total_reward += float(reward)
                steps += 1
                if terminated or truncated:
                    agent.act(
                        env,
                        raw_obs,
                        info=info,
                        terminated=bool(terminated),
                        truncated=bool(truncated),
                    )
                    break

            results.append(
                MujocoEpisodeMetrics(
                    env_id=env_id,
                    seed=seed,
                    steps=steps,
                    total_reward=round(total_reward, 3),
                    mean_step_ms=round((t_acc / max(1, steps)) * 1000.0, 3),
                    branches=sorted(branches),
                )
            )
    finally:
        env.close()

    n = max(1, len(results))
    return {
        "env_id": env_id,
        "episodes": len(results),
        "mean_reward": round(sum(r.total_reward for r in results) / n, 3),
        "mean_steps": round(sum(r.steps for r in results) / n, 1),
        "mean_step_ms": round(sum(r.mean_step_ms for r in results) / n, 3),
        "details": [asdict(r) for r in results],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate HBLLM Core on MuJoCo continuous control")
    parser.add_argument("--env", nargs="*", default=list(DEFAULT_ENVS))
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=120)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args(argv)

    for eid in args.env:
        summary = evaluate_mujoco_env(
            eid,
            episodes=args.episodes,
            max_steps=args.max_steps,
            base_seed=args.seed,
            render=args.render,
        )
        print(
            f"[MuJoCo env={summary['env_id']}] "
            f"reward={summary['mean_reward']:.2f} "
            f"steps={summary['mean_steps']:.1f} "
            f"step_ms={summary['mean_step_ms']:.2f} "
            f"branches={summary['details'][0]['branches']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
