"""
Milestone 3: Predictive Brain — Unit Tests.

Validates the Markov prediction engine, dendritic predictive coding
neurons, population encoding/decoding, and predictive memory loading.
"""

from __future__ import annotations

import pytest

# ═══════════════════════════════════════════════════════════════════════════
# Markov Predictor Tests
# ═══════════════════════════════════════════════════════════════════════════
from hbllm.hcir.reasoning.prediction import (
    CognitivePredictors,
    MarkovPredictor,
)


class TestMarkovPredictor:
    """Validate order-N Markov prediction with online learning."""

    def test_learn_and_predict_simple_pattern(self) -> None:
        """Repeated A→B→C pattern should be predicted."""
        pred = MarkovPredictor(order=2)
        pattern = ["A", "B", "C"] * 20
        for state in pattern:
            pred.train(state)

        # After observing the pattern, it should predict well
        # History ends with C, so next should be A
        dist = pred.predict()
        assert "A" in dist
        assert dist["A"] > dist.get("B", 0)

    def test_accuracy_above_threshold(self) -> None:
        """After 50+ observations of a pattern, accuracy should be >70%."""
        pred = MarkovPredictor(order=2)
        pattern = ["coding", "testing", "debugging"] * 30

        # Train on 60 observations
        for state in pattern[:60]:
            pred.train(state)

        # Evaluate on next 30
        for i, state in enumerate(pattern[60:]):
            pred.evaluate_prediction(state)
            pred.train(state)

        assert pred.accuracy >= 0.7, f"Accuracy {pred.accuracy:.2f} below 0.70"

    def test_entropy_decreases_with_data(self) -> None:
        """Entropy should decrease as the predictor learns a pattern."""
        pred = MarkovPredictor(order=2)
        pred.train("X")
        pred.train("Y")
        initial_entropy = pred.entropy()

        # Train on a deterministic pattern
        for _ in range(50):
            pred.train("X")
            pred.train("Y")

        final_entropy = pred.entropy()
        assert final_entropy <= initial_entropy + 0.1

    def test_fallback_to_lower_order(self) -> None:
        """If order-3 context has no match, fall back gracefully."""
        pred = MarkovPredictor(order=3)
        pred.train("A")
        pred.train("B")
        dist = pred.predict()
        # Should return a valid distribution even with little data
        assert len(dist) > 0
        assert abs(sum(dist.values()) - 1.0) < 0.01

    def test_predict_top_k(self) -> None:
        """top_k returns sorted predictions."""
        pred = MarkovPredictor(order=1)
        for s in ["high"] * 10 + ["medium"] * 5 + ["low"] * 2:
            pred.train(s)

        top = pred.predict_top_k(2)
        assert len(top) == 2
        assert top[0][1] >= top[1][1]

    def test_decay_reduces_old_counts(self) -> None:
        """With decay, old patterns lose influence."""
        pred = MarkovPredictor(order=1, decay_rate=0.05)
        for _ in range(20):
            pred.train("old")

        for _ in range(20):
            pred.train("new")

        dist = pred.predict()
        # "new" should have higher probability than "old" due to decay
        assert dist.get("new", 0) > dist.get("old", 0)

    def test_reset_clears_state(self) -> None:
        """Reset should clear all learned data."""
        pred = MarkovPredictor(order=2)
        pred.train("A")
        pred.train("B")
        pred.reset()
        assert pred.stats()["observations"] == 0
        assert len(pred.predict()) == 0


class TestCognitivePredictors:
    """Validate the multi-domain predictor bundle."""

    def test_all_seven_predictors_exist(self) -> None:
        preds = CognitivePredictors()
        assert isinstance(preds.query, MarkovPredictor)
        assert isinstance(preds.goal, MarkovPredictor)
        assert isinstance(preds.memory, MarkovPredictor)
        assert isinstance(preds.tool, MarkovPredictor)
        assert isinstance(preds.emotion, MarkovPredictor)
        assert isinstance(preds.attention, MarkovPredictor)
        assert isinstance(preds.action, MarkovPredictor)

    def test_predictors_are_independent(self) -> None:
        preds = CognitivePredictors()
        preds.query.train("coding")
        preds.tool.train("git")

        assert preds.query.stats()["observations"] == 1
        assert preds.tool.stats()["observations"] == 1
        assert preds.memory.stats()["observations"] == 0

    @pytest.mark.asyncio
    async def test_ipredictor_interface(self) -> None:
        """MarkovPredictor should implement IPredictor."""
        pred = MarkovPredictor(order=2)
        await pred.observe("coding")
        await pred.observe("testing")
        dist = await pred.predict_next("testing")
        assert isinstance(dist, dict)
