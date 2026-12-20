"""
SNN Cognitive Benchmark — measures the active Pure-HCIR SNN subsystems.

Suites:
  - ReasoningNetwork: 3-layer spiking causal chain evaluation latency
  - PerceptionEnsemble: 5-channel LIF visual salience gating latency
  - MultilingualLanguageRuntime: instruction grounding latency
  - HCIRInterpreter: bytecode VM execution latency

Usage:
    Registered as 'cognitive' suite in runner.py
"""

from __future__ import annotations

import logging
import statistics
import time

from hbllm.benchmarks.runner import BenchmarkReport, BenchmarkResult

logger = logging.getLogger(__name__)


class CognitiveBenchmark:
    """Benchmark the active SNN and Pure-HCIR cognitive streams."""

    async def run(self) -> BenchmarkReport:
        report = BenchmarkReport(suite="cognitive")

        await self._bench_reasoning_network(report)
        await self._bench_perception_gating(report)
        await self._bench_thought_planner(report)
        await self._bench_expression_tiers(report)

        report.comparisons = [
            {
                "name": "SNN reasoning latency",
                "hbllm": f"{report.results[0].value:.3f}ms" if report.results else "N/A",
                "baseline": "unmeasured (no comparative run)",
                "delta": "absolute measurement only",
            },
            {
                "name": "Perception gating savings",
                "hbllm": "LIF spike-gated",
                "baseline": "unmeasured (no comparative run)",
                "delta": "requires ablation run",
            },
        ]

        return report

    async def _bench_reasoning_network(self, report: BenchmarkReport) -> None:
        """Benchmark the 3-layer SNN ReasoningNetwork.evaluate() latency."""
        try:
            from hbllm.hcir.snn.neuromodulation import NeuromodulationEngine
            from hbllm.hcir.snn.plasticity import STDPRule
            from hbllm.hcir.snn.reasoning import ReasoningNetwork

            neuromod = NeuromodulationEngine()
            net = ReasoningNetwork(
                stdp_rule=STDPRule(learning_rate=0.005),
                neuromodulation=neuromod,
            )
            features = {
                "chain_probability": 0.85,
                "chain_length": 0.77,
                "recency": 0.83,
                "diversity": 1.0,
            }
            for _ in range(5):
                net.evaluate(features)

            latencies = []
            for _ in range(100):
                t0 = time.perf_counter()
                net.evaluate(features)
                latencies.append((time.perf_counter() - t0) * 1000)

            report.add(
                BenchmarkResult(
                    name="ReasoningNetwork.evaluate() avg",
                    metric="reasoning_net_avg",
                    value=statistics.mean(latencies),
                    unit="ms",
                    metadata={"trials": 100, "stdp_updates": net.network.get_total_updates()},
                )
            )
        except Exception as e:
            logger.warning("ReasoningNetwork benchmark skipped: %s", e)
            report.add(
                BenchmarkResult(
                    name="ReasoningNetwork (skipped)",
                    metric="reasoning_net_avg",
                    value=0,
                    unit="ms",
                    metadata={"error": str(e)},
                )
            )

    async def _bench_perception_gating(self, report: BenchmarkReport) -> None:
        """Benchmark 5-channel visual SNN PerceptionEnsemble.step() latency."""
        try:
            from hbllm.hcir.snn.perception import PerceptionEnsemble
            from hbllm.hcir.snn.perception.visual_signals import VisualSignals

            ensemble = PerceptionEnsemble()
            sig = VisualSignals(motion=0.7, intensity=0.4, edge=0.5, color=0.2, texture=0.3)

            for i in range(5):
                ensemble.step(sig, frame_index=i)
            ensemble.reset()

            latencies = []
            for i in range(100):
                t0 = time.perf_counter()
                ensemble.step(sig, frame_index=i)
                latencies.append((time.perf_counter() - t0) * 1000)

            report.add(
                BenchmarkResult(
                    name="PerceptionEnsemble.step() avg",
                    metric="perception_gate_avg",
                    value=statistics.mean(latencies),
                    unit="ms",
                    metadata={"trials": 100},
                )
            )
        except Exception as e:
            logger.warning("PerceptionEnsemble benchmark skipped: %s", e)
            report.add(
                BenchmarkResult(
                    name="PerceptionEnsemble (skipped)",
                    metric="perception_gate_avg",
                    value=0,
                    unit="ms",
                    metadata={"error": str(e)},
                )
            )

    async def _bench_thought_planner(self, report: BenchmarkReport) -> None:
        """Benchmark MultilingualLanguageRuntime instruction grounding latency."""
        try:
            from hbllm.hcir.graph import CognitiveGraph
            from hbllm.hcir.language.runtime import MultilingualLanguageRuntime

            lang_runtime = MultilingualLanguageRuntime(graph=CognitiveGraph())
            latencies = []
            for _ in range(50):
                t0 = time.perf_counter()
                turn = lang_runtime.process_utterance("Move toward the green door")
                latencies.append((time.perf_counter() - t0) * 1000)

            report.add(
                BenchmarkResult(
                    name="MultilingualLanguageRuntime.process_utterance() avg",
                    metric="planner_avg",
                    value=statistics.mean(latencies),
                    unit="ms",
                    metadata={"parsed": bool(turn.is_success), "trials": 50},
                )
            )
        except Exception as e:
            logger.warning("MultilingualLanguageRuntime benchmark skipped: %s", e)
            report.add(
                BenchmarkResult(
                    name="MultilingualLanguageRuntime (skipped)",
                    metric="planner_avg",
                    value=0,
                    unit="ms",
                    metadata={"error": str(e)},
                )
            )

    async def _bench_expression_tiers(self, report: BenchmarkReport) -> None:
        """Benchmark HCIRInterpreter bytecode execution latency."""
        try:
            from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
            from hbllm.hcir.interpreter import HCIRInterpreter
            from hbllm.hcir.kernel.services import KernelServices
            from hbllm.hcir.workspace import HCIRWorkspaceState

            ws = HCIRWorkspaceState()
            services = KernelServices.create_default(workspace=ws)
            interp = HCIRInterpreter(services=services, workspace=ws)
            stream = InstructionStream(
                author="bench",
                instructions=[
                    Instruction(opcode=Opcode.QUERY, params={"node_type": "concept"}),
                    Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
                ],
            )
            t0 = time.perf_counter()
            res = await interp.execute(stream)
            elapsed_ms = (time.perf_counter() - t0) * 1000
            report.add(
                BenchmarkResult(
                    name="HCIRInterpreter VM execution",
                    metric="vm_exec_ms",
                    value=elapsed_ms,
                    unit="ms",
                    metadata={"success": res.success},
                )
            )
        except Exception as e:
            logger.warning("HCIRInterpreter benchmark skipped: %s", e)
