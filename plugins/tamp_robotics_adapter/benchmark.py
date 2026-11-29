"""CLI benchmark evaluating HBLLM Bilevel TAMP + RRT* across multi-room robotics tiers."""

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

from plugins.tamp_robotics_adapter.agent import TampRoboticsHBLLMAgent
from plugins.tamp_robotics_adapter.environment import ClutteredMultiRoomTAMPEnv


@dataclass
class TampEpisodeMetrics:
    tier: int
    seed: int
    steps: int
    success: bool
    collisions: int
    mean_step_ms: float
    branches: list[str]


def evaluate_tamp_tier(
    tier: int = 1,
    *,
    episodes: int = 2,
    max_steps: int = 160,
    seed: int = 0,
    render: bool = False,
) -> dict[str, Any]:
    env = ClutteredMultiRoomTAMPEnv(tier=tier, max_steps=max_steps)
    agent = TampRoboticsHBLLMAgent(seed=seed)
    results: list[TampEpisodeMetrics] = []

    for ep in range(episodes):
        raw_obs, info = env.reset(seed=seed + ep)
        agent.reset(retain_knowledge=(ep > 0))
        steps = 0
        t_acc = 0.0
        branches: set[str] = set()

        for _ in range(max_steps):
            t0 = time.perf_counter()
            aid, prm, meta = agent.act(env, raw_obs)
            t_acc += time.perf_counter() - t0
            branches.add(str(meta.get("branch")))

            raw_obs, _rew, term, trunc, info = env.step(aid, prm)
            steps += 1
            if term or trunc:
                agent.act(env, raw_obs, terminated=bool(term), truncated=bool(trunc))
                break

        if render:
            try:
                import matplotlib.patches as patches
                import matplotlib.pyplot as plt

                fig, ax = plt.subplots(figsize=(6, 6))
                ax.set_xlim(0, 20)
                ax.set_ylim(0, 20)
                for bx0, by0, bx1, by1 in env.boxes:
                    ax.add_patch(patches.Rectangle((bx0, by0), bx1 - bx0, by1 - by0, color="gray"))
                for sx, sy, sr in env.spheres:
                    ax.add_patch(patches.Circle((sx, sy), sr, color="orange", alpha=0.8))
                xs, ys = zip(*env.trajectory, strict=False)
                ax.plot(xs, ys, "-b", label="HBLLM Trajectory")
                ax.scatter([env.drop_xy[0]], [env.drop_xy[1]], c="green", s=100, label="Receptacle")
                ax.set_title(f"HBLLM TAMP Tier {tier} (ep={ep}, success={info.get('success')})")
                ax.legend()
                plt.show()
            except Exception:
                pass

        results.append(
            TampEpisodeMetrics(
                tier=tier,
                seed=seed + ep,
                steps=steps,
                success=bool(info.get("success", False)),
                collisions=int(info.get("collisions", 0)),
                mean_step_ms=round((t_acc / max(1, steps)) * 1000.0, 2),
                branches=sorted(branches),
            )
        )

    n = max(1, len(results))
    return {
        "tier": tier,
        "episodes": len(results),
        "success_rate": round(sum(1 for r in results if r.success) / n, 3),
        "mean_collisions": round(sum(r.collisions for r in results) / n, 2),
        "mean_steps": round(sum(r.steps for r in results) / n, 1),
        "mean_step_ms": round(sum(r.mean_step_ms for r in results) / n, 2),
        "details": [asdict(r) for r in results],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate Class-4 Bilevel TAMP + RRT* Simulator")
    parser.add_argument("--tier", nargs="*", type=int, default=[1, 2, 3])
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=160)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args(argv)

    for tr in args.tier:
        res = evaluate_tamp_tier(
            tr,
            episodes=args.episodes,
            max_steps=args.max_steps,
            seed=args.seed,
            render=args.render,
        )
        print(
            f"[TAMP tier={res['tier']}] "
            f"success={res['success_rate']:.2f} "
            f"collisions={res['mean_collisions']:.2f} "
            f"steps={res['mean_steps']:.1f} "
            f"step_ms={res['mean_step_ms']:.2f} "
            f"branches={res['details'][0]['branches']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
