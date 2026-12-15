# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# SPDX-License-Identifier: MIT-0

"""Tests for the structural session signals read from the on-disk store.

Covers: which user-role records a person typed, how each run ended
(completed / infrastructure / stopped), timed-out sub-agents and the question
they were left waiting on, and how the extraction pipeline uses these facts
(turn grouping, the interrupted override, the intervention count).
"""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from conversation_analysis.extract.demux import load_demux
from conversation_analysis.extract.metrics import extract_metrics
from conversation_analysis.extract.models import (
    AgentResponse,
    InflectionCategory,
    PhaseEndReason,
    SessionEpisode,
)
from conversation_analysis.extract.session_extraction import _reconcile_agent_response
from conversation_analysis.extract.synthesis import _compute_stats
from conversation_analysis.transcript import load_transcript

T0 = datetime(2026, 10, 1, 8, 0, tzinfo=timezone.utc)


def _ts(seconds: float) -> str:
    return (T0 + timedelta(seconds=seconds)).isoformat().replace("+00:00", "Z")


@pytest.fixture
def write_session(tmp_path: Path):
    """Write payloads as messages.jsonl (and optional sub-agent files) into a session dir."""

    def _write(records, sub_executions=None):
        sdir = tmp_path / "sess_test"
        sdir.mkdir(exist_ok=True)
        with open(sdir / "messages.jsonl", "w") as fh:
            for n, (t, payload) in enumerate(records):
                fh.write(json.dumps({"id": f"r{n}", "timestamp": _ts(t), "payload": payload}) + "\n")
        for sub_id, sub_records in (sub_executions or {}).items():
            (sdir / "sub-executions").mkdir(exist_ok=True)
            with open(sdir / "sub-executions" / f"{sub_id}.jsonl", "w") as fh:
                for n, (t, payload) in enumerate(sub_records):
                    fh.write(json.dumps({"id": f"{sub_id}-{n}", "timestamp": _ts(t), "payload": payload}) + "\n")
        return sdir

    return _write


def typed(text):
    return {"type": "user", "content": text, "_meta": {"kiro": {"userMessageTag": "prompt_1"}}}


def steer(text):
    return {"type": "user", "content": text, "source": "steer", "_meta": {}}


def notification(text):
    return {"type": "user", "content": text, "_meta": {}}


def usage(exec_id, status, elapsed_ms, credits, requests=1):
    return {
        "type": "usage_summary",
        "executionId": exec_id,
        "status": status,
        "elapsedTime": elapsed_ms,
        "promptTurnSummaries": [{"usage": credits}],
        "requestIds": [f"q{i}" for i in range(requests)],
    }


def tool_result(exec_id, content):
    return {"type": "tool_result", "executionId": exec_id, "toolCallId": "t", "success": False, "content": content}


@pytest.mark.unit
class TestWhoTypedTheMessage:
    def test_only_tagged_messages_are_human(self, write_session):
        sdir = write_session([
            (0, typed("please fix the build")),
            (5, steer('{"method":"_kiro/workflow/run_start"}')),
            (6, notification("[WORKFLOW NOTIFICATION] step finished")),
            (7, steer("")),
            (60, typed("thanks, now commit")),
        ])
        tx = load_transcript(sdir)
        assert [t.is_human for t in tx.turns] == [True, False, False, False, True]  # nosec B101

    def test_untagged_session_treats_non_steer_text_as_human(self, write_session):
        sdir = write_session([
            (0, {"type": "user", "content": "hello"}),
            (5, steer("step output")),
            (9, {"type": "user", "content": "  "}),
        ])
        tx = load_transcript(sdir)
        assert [t.is_human for t in tx.turns] == [True, False, False]  # nosec B101


@pytest.mark.unit
class TestRunOutcome:
    def test_failed_run_is_infrastructure(self, write_session):
        sdir = write_session([(0, typed("go")), (10, usage("e1", "failed", 9_000, 4.0))])
        assert load_transcript(sdir).runs[0].outcome == "infrastructure"  # nosec B101

    def test_aborted_run_without_marker_is_stopped(self, write_session):
        sdir = write_session([(0, typed("go")), (10, usage("e1", "aborted", 9_000, 2.0))])
        assert load_transcript(sdir).runs[0].outcome == "stopped"  # nosec B101

    def test_aborted_run_with_interrupted_tool_is_infrastructure(self, write_session):
        # Given a run that lost its host process (reboot) mid-tool
        sdir = write_session([
            (0, typed("go")),
            (5, tool_result("e1", "This tool was interrupted before it reported a result, so it may not have taken effect.")),
            (10, usage("e1", "aborted", 9_000, 26.5)),
        ])
        # Then it is attributed to infrastructure, not to the person stopping it
        assert load_transcript(sdir).runs[0].outcome == "infrastructure"  # nosec B101

    def test_metrics_total_credits_by_outcome(self, write_session):
        sdir = write_session([
            (0, typed("a")), (10, usage("e1", "success", 9_000, 5.0)),
            (20, typed("b")), (30, usage("e2", "failed", 9_000, 7.0)),
            (40, typed("c")), (50, usage("e3", "aborted", 9_000, 1.5)),
        ])
        m = extract_metrics(sdir, "s")
        assert m.run_outcomes["completed"].credits == pytest.approx(5.0)  # nosec B101
        assert m.run_outcomes["infrastructure"].credits == pytest.approx(7.0)  # nosec B101
        assert m.run_outcomes["stopped"].runs == 1  # nosec B101
        assert [t.outcome for t in m.turn_timing] == ["completed", "infrastructure", "stopped"]  # nosec B101
        assert m.human_messages == 3  # nosec B101


def _subagent_session(write_session, *, answered: bool, response: str, status: str = "error"):
    records = [
        (0, typed("create the spec")),
        (2, {"type": "sub_agent_start", "subSessionId": "sub1", "parentExecutionId": "e1",
             "subAgentName": "spec", "prompt": "Create a spec"}),
        (200, {"type": "pending_interaction", "interactionType": "user_input", "toolCallId": "q1",
               "executionId": "e1", "question": "Which keys should the factory seed?"}),
    ]
    if answered:
        records.append((260, {"type": "interaction_resolved", "toolCallId": "q1", "executionId": "e1"}))
    records.append((3602, {"type": "sub_agent_complete", "subSessionId": "sub1", "parentExecutionId": "e1",
                           "status": status, "response": response}))
    subs = {"sub1": [(3, {"type": "tool_call", "toolName": "read_file", "toolCallId": "c1"}),
                     (180, {"type": "tool_result", "toolCallId": "c1", "success": True, "content": "ok"})]}
    return write_session(records, subs)


TIMEOUT = "Sub-agent 'spec' timed out after 3600000ms and was aborted."


@pytest.mark.unit
class TestSubAgentTimeout:
    def test_timeout_with_unanswered_question(self, write_session):
        sdir = _subagent_session(write_session, answered=False, response=TIMEOUT)
        row = extract_metrics(sdir, "s").sub_agents[0]
        assert row.timed_out and row.status == "timed out"  # nosec B101
        assert row.open_question == "Which keys should the factory seed?"  # nosec B101
        assert row.waited_on_question_ms == 3_402_000  # nosec B101
        # duration runs to the timeout, not to the sub-agent's last record
        assert row.duration_ms == 3_600_000  # nosec B101

    def test_timeout_with_answered_question_has_no_open_question(self, write_session):
        sdir = _subagent_session(write_session, answered=True, response=TIMEOUT)
        row = extract_metrics(sdir, "s").sub_agents[0]
        assert row.timed_out and row.open_question is None  # nosec B101

    def test_question_answered_after_the_timeout_was_open_at_timeout(self, write_session):
        # Given a question that is answered hours after the sub-agent timed out
        sdir = _subagent_session(write_session, answered=False, response=TIMEOUT)
        with open(sdir / "messages.jsonl", "a") as fh:
            fh.write(json.dumps({"id": "late", "timestamp": _ts(9000), "payload": {
                "type": "interaction_resolved", "toolCallId": "q1", "executionId": "e1"}}) + "\n")
        # Then the sub-agent still counts as blocked on that question
        row = extract_metrics(sdir, "s").sub_agents[0]
        assert row.open_question == "Which keys should the factory seed?"  # nosec B101

    def test_completed_sub_agent_mentioning_timeouts_is_not_a_timeout(self, write_session):
        sdir = _subagent_session(
            write_session, answered=True, status="success",
            response="Task complete: 3 integration tests timed out after 60s and were skipped.",
        )
        assert extract_metrics(sdir, "s").sub_agents[0].timed_out is False  # nosec B101


@pytest.mark.unit
class TestExtractionTurns:
    def test_system_events_fold_into_the_typed_turn(self, write_session):
        sdir = write_session([
            (0, typed("run the workflow")),
            (5, steer('{"method":"_kiro/workflow/node_complete"}')),
            (6, notification("A workflow you launched completed.")),
            (30, usage("e1", "failed", 25_000, 3.0)),
            (60, typed("try again")),
            (90, usage("e2", "success", 25_000, 4.0)),
        ])
        turns = load_demux(sdir, "s").turns
        assert [t.turn_index for t in turns] == [0, 3]  # nosec B101
        assert turns[0].system_events == 2  # nosec B101
        assert turns[0].run_outcomes == ["infrastructure"]  # nosec B101
        assert turns[1].run_outcomes == ["completed"]  # nosec B101

    def test_session_without_typed_messages_keeps_its_brief(self, write_session):
        sdir = write_session([(0, steer("<original_user_request> do X")), (9, steer(""))])
        turns = load_demux(sdir, "s").turns
        assert len(turns) == 1 and turns[0].is_human is False  # nosec B101


@pytest.mark.unit
class TestReconcileAgentResponse:
    def test_infrastructure_phase_is_interrupted(self):
        label, evidence = _reconcile_agent_response(
            AgentResponse.DEVIATED, "never read the file", ["infrastructure"]
        )
        assert label is AgentResponse.INTERRUPTED  # nosec B101
        assert "deviated" in evidence  # nosec B101

    def test_label_without_evidence_is_insufficient(self):
        label, _ = _reconcile_agent_response(AgentResponse.PARTIALLY_ADDRESSED, "  ", ["completed"])
        assert label is AgentResponse.INSUFFICIENT_EVIDENCE  # nosec B101

    def test_supported_label_is_kept(self):
        label, evidence = _reconcile_agent_response(
            AgentResponse.PARTIALLY_ADDRESSED, "committed only the staged half", ["completed", "infrastructure"]
        )
        assert label is AgentResponse.PARTIALLY_ADDRESSED and evidence  # nosec B101


def _episode(i, inflection, is_human=True):
    return SessionEpisode(
        episode_index=i, user_message_summary="m", user_intent="i",
        agent_response=AgentResponse.FOLLOWED_INSTRUCTION, is_human=is_human,
        inflection_category=inflection, phase_end_reason=PhaseEndReason.COMPLETED,
    )


@pytest.mark.unit
class TestInterventionCount:
    def test_counts_only_human_corrections(self):
        episodes = [
            _episode(0, None),
            _episode(1, InflectionCategory.NEW_GOAL),
            _episode(2, InflectionCategory.CORRECTION),
            _episode(3, InflectionCategory.CORRECTION, is_human=False),
            _episode(4, InflectionCategory.REFINEMENT),
        ]
        assert _compute_stats([], episodes)["intervention_count"] == 1  # nosec B101


class _FakeLLM:
    """Stands in for ExtractionLLM; returns a fixed label (or None) and records prompts."""

    def __init__(self, result):
        self.result = result
        self.prompts = []

    async def extract(self, prompt, output_model, timeout=60.0):
        self.prompts.append(prompt)
        return self.result


@pytest.mark.unit
class TestCorrections:
    def _session(self, write_session):
        return write_session([
            (0, typed("write the deploy script")),
            (5, {"type": "assistant", "content": "Done. I sourced .zshrc first."}),
            (10, usage("e1", "success", 9_000, 2.0)),
            (20, steer('{"method":"_kiro/workflow/run_start"}')),
            (30, typed("There is no need to source .zshrc.")),
            (40, usage("e2", "failed", 9_000, 1.0)),
            (50, typed("Try again. Network dropped.")),
            (60, usage("e3", "success", 9_000, 1.0)),
        ])

    def test_labels_typed_messages_and_retries_mechanically(self, write_session):
        import asyncio

        from conversation_analysis.extract.corrections import (
            MessageReactionExtraction,
            ReactionKind,
            classify_reactions,
            correction_rate,
        )

        # Given a fake model that calls every message it sees a correction
        llm = _FakeLLM(MessageReactionExtraction(kind="correction", target="sourced .zshrc", evidence="no need"))
        tx = load_transcript(self._session(write_session))
        # When the typed messages after the first are labelled
        reactions = asyncio.run(classify_reactions(tx, llm))
        # Then the system event is skipped, the retry after a failed run needs
        # no model call, and only the remaining message reached the model
        assert [r.turn_index for r in reactions] == [2, 3]  # nosec B101
        assert reactions[0].kind is ReactionKind.CORRECTION  # nosec B101
        assert "I sourced .zshrc first." in llm.prompts[0]  # nosec B101
        assert reactions[1].kind is ReactionKind.RETRY and reactions[1].source == "mechanical"  # nosec B101
        assert len(llm.prompts) == 1  # nosec B101
        assert correction_rate(reactions) == pytest.approx(0.5)  # nosec B101

    def test_failed_model_call_leaves_message_unlabelled(self, write_session):
        import asyncio

        from conversation_analysis.extract.corrections import classify_reactions, correction_rate

        tx = load_transcript(self._session(write_session))
        reactions = asyncio.run(classify_reactions(tx, _FakeLLM(None)))
        assert reactions[0].kind is None and reactions[0].source == "failed"  # nosec B101
        assert correction_rate(reactions) == 0.0  # only the mechanical retry is labelled  # nosec B101


@pytest.mark.unit
class TestInterruptedIsReservedForInfrastructure:
    def test_stopped_run_labelled_interrupted_becomes_insufficient(self):
        label, evidence = _reconcile_agent_response(
            AgentResponse.INTERRUPTED, "the run was stopped mid-build", ["stopped"]
        )
        assert label is AgentResponse.INSUFFICIENT_EVIDENCE  # nosec B101
        assert evidence.startswith("The person stopped the run")  # nosec B101
