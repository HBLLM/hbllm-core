"""CLI benchmark evaluating HBLLM TemporalResourceScheduler (STN+MILP & LP flow)."""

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

from plugins.resource_scheduler_adapter.agent import ResourceSchedulerHBLLMAgent
from plugins.resource_scheduler_adapter.environment import MultiUnitDispatchFlowEnv


@dataclass
class SchedulerEpisodeMetrics:
    mode: str
    seed: int
    steps: int
    success: bool
    reward: float
    mean_step_ms: float
    branches: list[str]
    extra: dict[str, Any]


def evaluate_scheduler_mode(
    mode: str = "fleet_stn",
    *,
    episodes: int = 3,
    max_steps: int = 35,
    seed: int = 0,
    render: bool = False,
) -> dict[str, Any]:
    env = MultiUnitDispatchFlowEnv(mode=mode, max_steps=max_steps, seed=seed)
    agent = ResourceSchedulerHBLLMAgent(seed=seed)
    results: list[SchedulerEpisodeMetrics] = []

    for ep in range(episodes):
        raw_obs, info = env.reset(seed=seed + ep)
        agent.reset(retain_knowledge=(ep > 0))
        steps = 0
        total_reward = 0.0
        t_acc = 0.0
        branches: set[str] = set()

        for _ in range(max_steps):
            t0 = time.perf_counter()
            aid, prm, meta = agent.act(raw_obs)
            t_acc += time.perf_counter() - t0
            branches.add(str(meta.get("branch")))

            raw_obs, rew, term, trunc, info = env.step(aid, prm)
            total_reward += float(rew)
            steps += 1
            if term or trunc:
                agent.act(raw_obs, terminated=bool(term), truncated=bool(trunc))
                break

        if render and env.history:
            try:
                import matplotlib.pyplot as plt

                if mode == "energy_flow":
                    fig, ax = plt.subplots(figsize=(7, 4))
                    xs = [h["step"] for h in env.history]
                    ax.plot(xs, [h["load"] for h in env.history], "-k", label="Load")
                    ax.plot(xs, [h["solar"] for h in env.history], "-g", label="Solar")
                    ax.plot(xs, [h["gas"] for h in env.history], "-r", label="Gas")
                    ax.plot(xs, [h["grid"] for h in env.history], "-b", label="Grid")
                    ax.plot(xs, [h["soc"] for h in env.history], "--m", label="Battery SOC")
                    ax.set_title(f"HBLLM LP Flow Conservation (ep={ep})")
                    ax.legend()
                    plt.show()
                else:
                    fig, ax = plt.subplots(figsize=(6, 4))
                    xs = [h["time"] for h in env.history]
                    ax.step(
                        xs, [h["completed"] for h in env.history], where="post", label="Completed"
                    )
                    ax.step(xs, [h["missed"] for h in env.history], where="post", label="Missed")
                    ax.set_title(
                        f"HBLLM STN+MILP Dispatch (ep={ep}, success={info.get('success')})"
                    )
                    ax.legend()
                    plt.show()
            except Exception:
                pass

        extra = {k: v for k, v in info.items() if k not in {"mode", "success"}}
        results.append(
            SchedulerEpisodeMetrics(
                mode=mode,
                seed=seed + ep,
                steps=steps,
                success=bool(info.get("success", False)),
                reward=round(total_reward, 3),
                mean_step_ms=round((t_acc / max(1, steps)) * 1000.0, 2),
                branches=sorted(branches),
                extra=extra,
            )
        )

    n = max(1, len(results))
    return {
        "mode": mode,
        "episodes": len(results),
        "success_rate": round(sum(1 for r in results if r.success) / n, 3),
        "mean_reward": round(sum(r.reward for r in results) / n, 2),
        "mean_steps": round(sum(r.steps for r in results) / n, 1),
        "mean_step_ms": round(sum(r.mean_step_ms for r in results) / n, 2),
        "branches": sorted({b for r in results for b in r.branches}),
        "details": [asdict(r) for r in results],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="HBLLM Class-5 Resource Scheduler Benchmark")
    parser.add_argument(
        "--mode",
        nargs="+",
        default=["fleet_stn", "energy_flow"],
        help="Scheduler modes: fleet_stn, energy_flow",
    )
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=35)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args(argv)

    for m in args.mode:
        summary = evaluate_scheduler_mode(
            mode=m,
            episodes=args.episodes,
            max_steps=args.max_steps,
            seed=args.seed,
            render=args.render,
        )
        print(
            f"[ResourceScheduler mode={summary['mode']}] "
            f"success={summary['success_rate']:.2f} "
            f"reward={summary['mean_reward']:.2f} "
            f"steps={summary['mean_steps']:.1f} "
            f"step_ms={summary['mean_step_ms']:.2f} "
            f"branches={summary['branches']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
