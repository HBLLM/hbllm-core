"""CLI benchmark evaluating HBLLM Core SE(3) iLQR on 6-DoF Quadrotor tasks."""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_current_dir = Path(__file__).resolve().parent
_core_dir = _current_dir.parent.parent
if str(_core_dir) not in sys.path:
    sys.path.insert(0, str(_core_dir))

from plugins.flight_3d_adapter.agent import Flight3DHBLLMAgent
from plugins.flight_3d_adapter.environment import Quadrotor3DSimulator


@dataclass
class FlightEpisodeMetrics:
    task: str
    seed: int
    steps: int
    total_reward: float
    success: bool
    crashed: bool
    final_dist: float
    mean_step_ms: float
    branches: list[str]


def evaluate_flight_3d(
    task: str = "waypoints",
    *,
    episodes: int = 2,
    max_steps: int = 160,
    base_seed: int = 0,
    render: bool = False,
) -> dict[str, Any]:
    env = Quadrotor3DSimulator(task=task, max_steps=max_steps)
    agent = Flight3DHBLLMAgent(seed=base_seed)
    results: list[FlightEpisodeMetrics] = []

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

        if render:
            try:
                import matplotlib.pyplot as plt

                pts = list(env.trajectory)
                fig = plt.figure(figsize=(6, 5))
                ax = fig.add_subplot(111, projection="3d")
                ax.plot(
                    [p[0] for p in pts], [p[1] for p in pts], [p[2] for p in pts], label="Drone"
                )
                wps = env.waypoints
                ax.scatter(
                    [w[0] for w in wps],
                    [w[1] for w in wps],
                    [w[2] for w in wps],
                    c="red",
                    s=60,
                    label="Waypoints",
                )
                ax.set_title(f"HBLLM SE(3) iLQR 3D Flight ({task}, ep={ep})")
                ax.legend()
                plt.show()
            except Exception:
                pass

        results.append(
            FlightEpisodeMetrics(
                task=task,
                seed=seed,
                steps=steps,
                total_reward=round(total_reward, 3),
                success=bool(info.get("success", False)),
                crashed=bool(info.get("crashed", False)),
                final_dist=round(float(info.get("goal_dist", 0.0)), 3),
                mean_step_ms=round((t_acc / max(1, steps)) * 1000.0, 3),
                branches=sorted(branches),
            )
        )

    n = max(1, len(results))
    return {
        "task": task,
        "episodes": len(results),
        "success_rate": round(sum(1 for r in results if r.success) / n, 3),
        "crash_rate": round(sum(1 for r in results if r.crashed) / n, 3),
        "mean_dist": round(sum(r.final_dist for r in results) / n, 3),
        "mean_reward": round(sum(r.total_reward for r in results) / n, 3),
        "mean_steps": round(sum(r.steps for r in results) / n, 1),
        "mean_step_ms": round(sum(r.mean_step_ms for r in results) / n, 3),
        "details": [asdict(r) for r in results],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate HBLLM Core SE(3) iLQR on 3D quadrotor tasks"
    )
    parser.add_argument("--task", nargs="*", default=["hover", "waypoints"])
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=160)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args(argv)

    for tsk in args.task:
        summary = evaluate_flight_3d(
            tsk,
            episodes=args.episodes,
            max_steps=args.max_steps,
            base_seed=args.seed,
            render=args.render,
        )
        print(
            f"[Flight3D task={summary['task']}] "
            f"success={summary['success_rate']:.2f} "
            f"crash={summary['crash_rate']:.2f} "
            f"dist={summary['mean_dist']:.2f} "
            f"reward={summary['mean_reward']:.2f} "
            f"steps={summary['mean_steps']:.1f} "
            f"step_ms={summary['mean_step_ms']:.2f} "
            f"branches={summary['details'][0]['branches']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
