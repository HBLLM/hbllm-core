"""CLI benchmark evaluating HBLLM Core driving performance on procedural MetaDrive 3D maps."""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from metadrive import MetaDriveEnv

_current_dir = Path(__file__).resolve().parent
_core_dir = _current_dir.parent.parent
if str(_core_dir) not in sys.path:
    sys.path.insert(0, str(_core_dir))

from plugins.metadrive_adapter.agent import MetaDriveHBLLMAgent


@dataclass
class MetaDriveEpisodeMetrics:
    map_spec: str
    seed: int
    steps: int
    total_reward: float
    arrive_dest: bool
    crashed: bool
    out_of_road: bool
    route_completion: float
    mean_step_ms: float


def evaluate_metadrive(
    map_spec: str = "SC",
    *,
    episodes: int = 3,
    max_steps: int = 150,
    traffic_density: float = 0.05,
    base_seed: int = 0,
    render: bool = False,
) -> dict[str, Any]:
    """Run closed-loop HBLLM control across procedural MetaDrive scenarios."""
    env = MetaDriveEnv(
        dict(
            use_render=render,
            map=map_spec,
            num_scenarios=max(2, episodes),
            start_seed=base_seed,
            traffic_density=traffic_density,
            horizon=max_steps,
        )
    )
    agent = MetaDriveHBLLMAgent(seed=base_seed)
    results: list[MetaDriveEpisodeMetrics] = []

    try:
        for ep in range(episodes):
            seed = base_seed + ep
            _obs, info = env.reset(seed=seed)
            agent.reset(env, retain_knowledge=(ep > 0))

            total_reward = 0.0
            crashed = False
            out_of_road = False
            arrive_dest = False
            route_comp = 0.0
            steps = 0
            t_acc = 0.0
            terminated = False
            truncated = False

            while steps < max_steps and not (terminated or truncated):
                t0 = time.perf_counter()
                act, _meta = agent.act(env, info=info, terminated=terminated, truncated=truncated)
                t_acc += (time.perf_counter() - t0) * 1000.0

                _obs, rew, terminated, truncated, info = env.step(act)
                total_reward += float(rew)
                steps += 1
                route_comp = max(route_comp, float(info.get("route_completion", 0.0)))
                if info.get("crash") or info.get("crash_vehicle") or info.get("crash_object"):
                    crashed = True
                if info.get("out_of_road"):
                    out_of_road = True
                if info.get("arrive_dest"):
                    arrive_dest = True

            agent.act(env, info=info, terminated=terminated, truncated=truncated)
            results.append(
                MetaDriveEpisodeMetrics(
                    map_spec=map_spec,
                    seed=seed,
                    steps=steps,
                    total_reward=round(total_reward, 3),
                    arrive_dest=arrive_dest,
                    crashed=crashed,
                    out_of_road=out_of_road,
                    route_completion=round(route_comp, 3),
                    mean_step_ms=round(t_acc / max(1, steps), 3),
                )
            )
    finally:
        env.close()

    n = max(1, len(results))
    return {
        "map_spec": map_spec,
        "episodes": len(results),
        "arrive_rate": round(sum(1 for r in results if r.arrive_dest) / n, 3),
        "crash_rate": round(sum(1 for r in results if r.crashed) / n, 3),
        "off_road_rate": round(sum(1 for r in results if r.out_of_road) / n, 3),
        "mean_route_completion": round(sum(r.route_completion for r in results) / n, 3),
        "mean_reward": round(sum(r.total_reward for r in results) / n, 3),
        "mean_steps": round(sum(r.steps for r in results) / n, 1),
        "mean_step_ms": round(sum(r.mean_step_ms for r in results) / n, 3),
        "details": [asdict(r) for r in results],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate HBLLM Core on MetaDrive 3D scenarios")
    parser.add_argument("--maps", nargs="*", default=["S", "SC", "SCr"])
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=150)
    parser.add_argument("--traffic", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args(argv)

    for mp in args.maps:
        summary = evaluate_metadrive(
            mp,
            episodes=args.episodes,
            max_steps=args.max_steps,
            traffic_density=args.traffic,
            base_seed=args.seed,
            render=args.render,
        )
        print(
            f"[MetaDrive map={summary['map_spec']}] "
            f"arrive={summary['arrive_rate']:.2f} "
            f"route={summary['mean_route_completion']:.3f} "
            f"crash={summary['crash_rate']:.2f} "
            f"off_road={summary['off_road_rate']:.2f} "
            f"reward={summary['mean_reward']:.2f} "
            f"steps={summary['mean_steps']:.1f} "
            f"step_ms={summary['mean_step_ms']:.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
