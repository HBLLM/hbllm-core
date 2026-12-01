"""CLI benchmark evaluating HBLLM Core driving performance on `highway-env` scenarios."""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import highway_env  # noqa: F401  # Registers highway-env environments in gymnasium

_current_dir = Path(__file__).resolve().parent
_core_dir = _current_dir.parent.parent
if str(_core_dir) not in sys.path:
    sys.path.insert(0, str(_core_dir))

from plugins.highway_env_adapter.agent import HighwayHBLLMAgent

DEFAULT_ENVS = (
    "parking-v0",
    "highway-fast-v0",
    "racetrack-v1",
    "intersection-v1",
    "roundabout-v0",
)


@dataclass
class HighwayEpisodeMetrics:
    env_id: str
    seed: int
    steps: int
    total_reward: float
    crashed: bool
    is_success: bool
    on_road_ratio: float
    mean_step_ms: float
    branches: list[str]


def evaluate_highway_env(
    env_id: str,
    *,
    episodes: int = 3,
    max_steps: int = 120,
    base_seed: int = 0,
    render: bool = False,
) -> dict[str, Any]:
    """Run closed-loop HBLLM control on one `highway-env` scenario."""
    agent = HighwayHBLLMAgent(seed=base_seed)
    results: list[HighwayEpisodeMetrics] = []
    make_kwargs = {"render_mode": "human"} if render else {}

    for ep in range(episodes):
        seed = base_seed + ep
        manual_render = False
        try:
            env = gym.make(env_id, **make_kwargs)
        except TypeError:
            env = gym.make(env_id)
            manual_render = render
        obs, info = env.reset(seed=seed)
        agent.reset(env, retain_knowledge=(ep > 0))

        total_reward = 0.0
        crashed = False
        is_success = False
        on_road_steps = 0
        steps = 0
        t_acc = 0.0
        branches: set[str] = set()
        terminated = False
        truncated = False

        while steps < max_steps and not (terminated or truncated):
            if manual_render and hasattr(env, "render"):
                env.render()
            t0 = time.perf_counter()
            act, meta = agent.act(
                env,
                obs,
                info=info,
                terminated=terminated,
                truncated=truncated,
            )
            t_acc += (time.perf_counter() - t0) * 1000.0
            branches.add(str(meta.get("branch", "unknown")))

            obs, rew, terminated, truncated, info = env.step(act)
            total_reward += float(rew)
            steps += 1

            veh = env.unwrapped.vehicle
            if bool(getattr(veh, "on_road", True)):
                on_road_steps += 1
            if bool(getattr(veh, "crashed", False) or info.get("crashed", False)):
                crashed = True
            if bool(info.get("is_success", False)):
                is_success = True

        # Feed terminal state into core engine so failure/success learning updates
        agent.act(env, obs, info=info, terminated=terminated, truncated=truncated)
        env.close()

        results.append(
            HighwayEpisodeMetrics(
                env_id=env_id,
                seed=seed,
                steps=steps,
                total_reward=round(total_reward, 3),
                crashed=crashed,
                is_success=is_success,
                on_road_ratio=round(on_road_steps / max(1, steps), 3),
                mean_step_ms=round(t_acc / max(1, steps), 3),
                branches=sorted(branches),
            )
        )

    n = max(1, len(results))
    return {
        "env_id": env_id,
        "episodes": len(results),
        "success_rate": round(sum(1 for r in results if r.is_success) / n, 3),
        "crash_rate": round(sum(1 for r in results if r.crashed) / n, 3),
        "mean_reward": round(sum(r.total_reward for r in results) / n, 3),
        "mean_steps": round(sum(r.steps for r in results) / n, 1),
        "mean_on_road": round(sum(r.on_road_ratio for r in results) / n, 3),
        "mean_step_ms": round(sum(r.mean_step_ms for r in results) / n, 3),
        "details": [asdict(r) for r in results],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate HBLLM Core on highway-env scenarios")
    parser.add_argument("--env", nargs="*", default=list(DEFAULT_ENVS))
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=120)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args(argv)

    for eid in args.env:
        summary = evaluate_highway_env(
            eid,
            episodes=args.episodes,
            max_steps=args.max_steps,
            base_seed=args.seed,
            render=args.render,
        )
        print(
            f"[{summary['env_id']}] "
            f"success={summary['success_rate']:.2f} "
            f"crash={summary['crash_rate']:.2f} "
            f"on_road={summary['mean_on_road']:.2f} "
            f"reward={summary['mean_reward']:.2f} "
            f"steps={summary['mean_steps']:.1f} "
            f"step_ms={summary['mean_step_ms']:.2f} "
            f"branches={summary['details'][0]['branches']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
