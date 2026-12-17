from __future__ import annotations

import pytest

from hbllm.hcir.graph import CognitiveGraph
from hbllm.hcir.language.core.trace import (
    NativeExecutionAuditor,
    NativeModeViolationError,
    current_peak_rss_kb,
    redact_sensitive_content,
)
from hbllm.hcir.language.runtime import MultilingualLanguageRuntime
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system


def test_licc032_turn_trace_redaction_native_guard_and_retention() -> None:
    """LICC-032: TurnTrace records parse/grounding/evidence/RSS/zero-LLM and redacts secrets."""
    raw = "contact ops@example.com with Bearer secret_token_12345 and password=mySecret99 sk-abcdefghijklmnop"
    cleaned = redact_sensitive_content(raw)
    assert "ops@example.com" not in cleaned
    assert "secret_token_12345" not in cleaned
    assert "mySecret99" not in cleaned
    assert "sk-abcdefghijklmnop" not in cleaned
    assert "[EMAIL_REDACTED]" in cleaned
    assert "Bearer [REDACTED]" in cleaned
    assert "[SECRET_REDACTED]" in cleaned
    assert current_peak_rss_kb() > 0

    graph = CognitiveGraph()
    ws = HCIRWorkspaceState(graph=graph)
    rt = MultilingualLanguageRuntime(graph, workspace=ws)

    with NativeExecutionAuditor(strict=True).scope() as auditor:
        rt.process_utterance(
            "The key token=super_secret_pw is on the desk.",
            language="en",
            session_id="sess_a",
        )
        q_res = rt.process_utterance("Where is the desk?", language="en", session_id="sess_a")
        assert q_res.trace is not None
        assert q_res.trace.external_llm_calls == 0
        assert q_res.trace.input_language == "en"
        assert q_res.trace.peak_rss_kb > 0
        assert q_res.trace.latency_ms >= 0.0
        assert auditor.external_llm_calls == 0

        # Trying to record an external LLM call under strict scope raises immediately
        with pytest.raises(NativeModeViolationError):
            NativeExecutionAuditor.record_external_call("openai")

    traces_a = rt.get_turn_traces(session_id="sess_a")
    assert len(traces_a) == 2
    assert "super_secret_pw" not in traces_a[0].redacted_input

    # Retention / purge removes matching traces cleanly
    removed = rt.purge_turn_traces(session_id="sess_a")
    assert removed == 2
    assert rt.get_turn_traces(session_id="sess_a") == []


def test_licc032_dialogue_service_plan_and_generate_records_trace(tmp_path) -> None:
    """LICC-032: DialogueService records ResponsePlan, verifier status, & ClaimEvalOutcomes."""
    cfg = CognitiveSystemConfig(memory_dir=tmp_path / "mem", enable_brain_llm=False)
    sys = build_cognitive_system(cfg)
    try:
        sys.process_dialogue("Water boils at 100 degrees Celsius.", language="en", session_id="s1")
        realized = sys.dialogue_service.plan_and_generate_response(
            "Water boiling",
            output_format="prose",
            target_word_count=80,
            language="en",
        )
        assert realized.verification.passed is True
        traces = sys.dialogue_service.get_turn_traces(session_id="response_planner")
        assert traces
        last = traces[-1]
        assert last.response_plan_id == realized.plan.plan_id
        assert last.verifier_passed is True
        assert last.external_llm_calls == 0
        assert sys.dialogue_service.purge_turn_traces(session_id="response_planner") >= 1
    finally:
        sys.close()
