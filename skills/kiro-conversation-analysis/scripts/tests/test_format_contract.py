# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# SPDX-License-Identifier: MIT-0

"""Format-contract tests.

These lock the reader (`session_store` + `transcript`), the metrics extractor,
and the snapshot analyzer to the on-disk Kiro session format via a checked-in
sample session directory. If a future Kiro storage change alters the format,
these tests fail loudly — surfacing the change instead of silently returning an
empty result (the failure mode that motivated this rewrite).

The fixture at ``tests/fixtures/sample-session`` deliberately exercises every
payload type the reader handles, including error and aborted paths, parallel
sub-agent overlap, a stuck loop, a tombstone, and multi-version snapshots.
"""

from collections import Counter
from pathlib import Path

import pytest

import conversation_analysis.extract.demux as demux_mod
from conversation_analysis import session_store, transcript
from conversation_analysis.extract import metrics, snapshots

FIXTURE = Path(__file__).parent / "fixtures" / "sample-session"
FIXTURE_SESSION_ID = "sess_contract-0000-1111-2222-333344445555"


@pytest.fixture
def tx():
    return transcript.load_transcript(FIXTURE, FIXTURE_SESSION_ID)


@pytest.mark.unit
class TestSessionStore:
    def test_discovers_fixture_session(self):
        # Given: a sessions root whose bucket contains the fixture session
        root = FIXTURE.parent.parent  # tests/fixtures/ acts as <root>/<bucket>?
        # The store expects <root>/<wsHash>/<sessionId>/session.json. Point it
        # at a synthetic layout by loading the meta directly instead.
        meta = session_store._load_session_meta(FIXTURE / "session.json")
        assert meta is not None  # nosec B101
        assert meta.session_id == FIXTURE_SESSION_ID  # nosec B101
        assert meta.title == "Contract Fixture — sample session"  # nosec B101
        assert meta.agent_mode == "spec"  # nosec B101
        assert meta.data_model_version == 1  # nosec B101
        assert meta.workspace == "/tmp/contract-workspace"  # nosec B101

    def test_select_by_title_substring(self):
        meta = session_store._load_session_meta(FIXTURE / "session.json")
        chosen = session_store.select_session([meta], "sample session")
        assert chosen.session_id == FIXTURE_SESSION_ID  # nosec B101

    def test_select_latest(self):
        meta = session_store._load_session_meta(FIXTURE / "session.json")
        assert session_store.select_session([meta], "latest") is meta  # nosec B101


@pytest.mark.unit
class TestTranscriptContract:
    def test_record_kind_distribution(self, tx):
        kinds = Counter(r.kind for r in tx.records)
        # These counts are the contract with the on-disk format.
        assert kinds["user"] == 2  # nosec B101
        assert kinds["assistant"] == 2  # nosec B101
        assert kinds["tool_call"] == 2  # nosec B101
        assert kinds["tool_result"] == 2  # nosec B101
        assert kinds["sub_agent_start"] == 2  # nosec B101
        assert kinds["sub_agent_complete"] == 2  # nosec B101
        assert kinds["usage_summary"] == 2  # nosec B101
        assert kinds["turn_start"] == 2  # nosec B101
        assert kinds["turn_end"] == 2  # nosec B101
        assert kinds["session_metadata"] == 2  # nosec B101
        assert kinds["steering_inclusion"] == 1  # nosec B101
        assert kinds["pending_interaction"] == 1  # nosec B101
        assert kinds["interaction_resolved"] == 1  # nosec B101
        assert kinds["hook_invoked"] == 1  # nosec B101
        assert kinds["session_event"] == 1  # nosec B101
        assert kinds["tombstone"] == 1  # nosec B101
        assert kinds["unknown"] == 0  # nosec B101

    def test_no_parse_failures(self, tx):
        assert tx.parse_failures == []  # nosec B101

    def test_turns_delimited_by_user_messages(self, tx):
        assert len(tx.turns) == 2  # nosec B101
        assert tx.turns[0].user_message == "Run the first task"  # nosec B101
        assert tx.turns[1].user_message == "Now run the second task"  # nosec B101

    def test_tombstone_captured(self, tx):
        assert len(tx.tombstones) == 1  # nosec B101
        assert tx.tombstones[0].extra["tombstone_kind"] == "summarization"  # nosec B101
        assert tx.tombstones[0].extra["metadata"]["truncatedMessageCount"] == 5  # nosec B101

    def test_timestamps_from_wrapper(self, tx):
        # First record wrapper timestamp is 2026-08-01T10:00:00Z
        assert tx.records[0].timestamp_ms == 1785578400000  # nosec B101

    def test_error_detection_orchestrator(self, tx):
        errors = [r for r in tx.records if r.is_error]
        # One failing tool_result (tc-3) and one aborted sub_agent_complete
        assert len(errors) == 2  # nosec B101
        kinds = {r.kind for r in errors}
        assert kinds == {"tool_result", "sub_agent_complete"}  # nosec B101

    def test_sub_execution_linkage_and_status(self, tx):
        by_id = tx.sub_executions_by_id
        assert set(by_id) == {"sub-good", "sub-bad"}  # nosec B101

        good = by_id["sub-good"]
        assert good.status == "completed"  # nosec B101
        assert good.sub_agent_name == "spec-task-execution"  # nosec B101
        assert good.dispatch_prompt == "Task 1.1: Do the good thing"  # nosec B101
        assert good.response == "Task 1.1 complete. Did the good thing."  # nosec B101
        assert good.error_message is None  # nosec B101
        assert len(good.records) == 5  # nosec B101

        bad = by_id["sub-bad"]
        assert bad.status == "aborted"  # nosec B101
        assert bad.error_message is not None  # nosec B101
        assert "timed out" in bad.error_message  # nosec B101
        assert len(bad.records) == 7  # nosec B101

    def test_sub_execution_overlap_detection(self, tx):
        by_id = tx.sub_executions_by_id
        # good spans 10:00:11–10:00:30, bad spans 10:00:22–10:00:34 → overlap
        assert "sub-bad" in by_id["sub-good"].overlapping_sub_session_ids  # nosec B101
        assert "sub-good" in by_id["sub-bad"].overlapping_sub_session_ids  # nosec B101

    def test_sub_execution_error_results(self, tx):
        bad = tx.sub_executions_by_id["sub-bad"]
        error_results = [r for r in bad.records if r.is_error]
        assert len(error_results) == 3  # nosec B101  # three failing execute_bash results


@pytest.mark.unit
class TestDemuxAdapter:
    def test_single_execution_with_two_subagents(self, tx):
        result = demux_mod.demux_transcript(tx)
        assert len(result.executions) == 1  # nosec B101
        ex = result.executions[0]
        assert ex.execution_id == FIXTURE_SESSION_ID  # nosec B101
        assert len(ex.sub_agents) == 2  # nosec B101
        assert len(result.turns) == 2  # nosec B101

    def test_stuck_loop_detected_in_bad_subagent(self, tx):
        result = demux_mod.demux_transcript(tx)
        bad = next(
            s for s in result.executions[0].sub_agents if s.subagent_id == "sub-bad"
        )
        loops = demux_mod.detect_stuck_loops(bad.records)
        # Three consecutive failing execute_bash tool calls → one stuck loop
        assert len(loops) == 1  # nosec B101
        assert loops[0].tool_name == "execute_bash"  # nosec B101
        assert loops[0].count == 3  # nosec B101

    def test_subagent_status_mapped(self, tx):
        result = demux_mod.demux_transcript(tx)
        statuses = {s.subagent_id: s.status for s in result.executions[0].sub_agents}
        assert statuses == {"sub-good": "completed", "sub-bad": "aborted"}  # nosec B101


@pytest.mark.unit
class TestMetricsContract:
    def test_credits_and_requests(self, tx):
        m = metrics.extract_metrics_from_transcript(tx)
        # usage_summary credits: 100.5 + 50.25
        assert m.total_credits == pytest.approx(150.75)  # nosec B101
        # requestIds: ["r1"] + ["r2"] → two model requests across the two turns
        assert m.total_model_requests == 2  # nosec B101

    def test_total_assistant_texts(self, tx):
        m = metrics.extract_metrics_from_transcript(tx)
        # assistant-prose records: orchestrator 2 + sub-good 2 + sub-bad 1 = 5
        assert m.total_assistant_texts == 5  # nosec B101

    def test_peak_context_usage(self, tx):
        m = metrics.extract_metrics_from_transcript(tx)
        assert m.max_context_usage_percentage == pytest.approx(47.8)  # nosec B101

    def test_tool_usage_counts(self, tx):
        m = metrics.extract_metrics_from_transcript(tx)
        counts = {t.tool_name: t.call_count for t in m.tool_usage}
        # orchestrator: task_status, execute_bash; good: read_file; bad: 3x execute_bash
        assert counts["execute_bash"] == 4  # nosec B101
        assert counts["read_file"] == 1  # nosec B101
        assert counts["task_status"] == 1  # nosec B101

    def test_per_subagent_assistant_texts(self, tx):
        m = metrics.extract_metrics_from_transcript(tx)
        texts = {s.subagent_id: s.assistant_texts for s in m.sub_agents}
        assert texts["sub-good"] == 2  # nosec B101  # g2, g5 assistant records
        assert texts["sub-bad"] == 1  # nosec B101  # b1 assistant record

    def test_per_subagent_tool_calls(self, tx):
        # The activity-table "tool_calls" column: tool_call records per sub-agent,
        # counted independently of assistant-text turns. A sub-agent that stalled
        # after a tool result — assistant texts 0 but tool calls > 0 — must still
        # report its tool calls here (the bug this guards: a mid-work abort that
        # showed a bare 0 because only assistant texts were surfaced).
        m = metrics.extract_metrics_from_transcript(tx)
        tool_calls = {s.subagent_id: s.tool_calls for s in m.sub_agents}
        assert tool_calls["sub-good"] == 1  # nosec B101  # g3 tool_call record
        assert tool_calls["sub-bad"] == 3  # nosec B101  # b2, b3, b4 tool_call records

    def test_per_subagent_tool_results(self, tx):
        # tool_result records per sub-agent (results returned to the sub-agent).
        m = metrics.extract_metrics_from_transcript(tx)
        tool_results = {s.subagent_id: s.tool_results for s in m.sub_agents}
        assert tool_results["sub-good"] == 1  # nosec B101  # g4 tool_result record
        assert tool_results["sub-bad"] == 3  # nosec B101  # b5, b6, b7 tool_result records


@pytest.mark.unit
class TestSignals:
    def test_count_edits(self, tx):
        from conversation_analysis.extract.signals import count_edits

        result = demux_mod.demux_transcript(tx)
        by_id = {s.subagent_id: s for s in result.executions[0].sub_agents}
        # sub-good does one read_file (no edits); sub-bad does execute_bash only
        assert count_edits(by_id["sub-good"]) == 0  # nosec B101
        assert count_edits(by_id["sub-bad"]) == 0  # nosec B101

    def test_intent_mismatch_rule(self):
        from conversation_analysis.extract.models import SubAgentIntent
        from conversation_analysis.extract.signals import is_intent_mismatch

        V, D, C = SubAgentIntent.VERIFY, SubAgentIntent.DEPLOY, SubAgentIntent.CHECKPOINT
        I, TA, F = SubAgentIntent.IMPLEMENT, SubAgentIntent.TEST_ADAPT, SubAgentIntent.FIX

        # Read-oriented intents with many edits → mismatch
        assert is_intent_mismatch([V], 40) is True  # nosec B101
        assert is_intent_mismatch([D], 10) is True  # nosec B101
        assert is_intent_mismatch([C], 5) is True  # nosec B101
        # Read-oriented with only incidental edits → no mismatch
        assert is_intent_mismatch([V], 1) is False  # nosec B101
        assert is_intent_mismatch([V], 2) is False  # nosec B101
        # Write-oriented intents never mismatch regardless of edit count
        assert is_intent_mismatch([I], 40) is False  # nosec B101
        assert is_intent_mismatch([TA], 40) is False  # nosec B101
        assert is_intent_mismatch([F], 40) is False  # nosec B101
        # Empty / unknown → no mismatch
        assert is_intent_mismatch([], 40) is False  # nosec B101
        # MULTI-LABEL: a bundled verify+fix gate is flagged because verify is present
        assert is_intent_mismatch([V, F], 40) is True  # nosec B101
        assert is_intent_mismatch([F, V], 33) is True  # nosec B101
        # Multi-label with only write-oriented labels → no mismatch
        assert is_intent_mismatch([I, TA], 40) is False  # nosec B101

    def test_edit_action_types_recognized(self):
        from conversation_analysis.extract.signals import count_edits
        from conversation_analysis.extract.demux import DemuxedSubAgent
        from conversation_analysis.transcript import Record

        def call(tool: str) -> Record:
            return Record(
                record_id=tool,
                timestamp_ms=0,
                kind="tool_call",
                raw_type="tool_call",
                tool_name=tool,
            )

        subagent = DemuxedSubAgent(
            subagent_id="t",
            dispatch_prompt=None,
            records=[
                call("str_replace"),
                call("fs_write"),
                call("delete_file"),
                call("read_file"),
                call("execute_bash"),
            ],
            status="completed",
            first_timestamp=None,
            last_timestamp=None,
        )
        assert count_edits(subagent) == 3  # nosec B101


@pytest.mark.unit
class TestSnapshotContract:
    def test_snapshot_history(self):
        summary = snapshots.analyze_snapshots(FIXTURE)
        assert summary.total_snapshots == 2  # nosec B101
        assert summary.files_touched == 1  # nosec B101
        hist = summary.files[0]
        assert hist.relative_path == "a.py"  # nosec B101
        assert len(hist.versions) == 2  # nosec B101
        assert hist.distinct_content_count == 2  # nosec B101
        assert hist.change_count == 1  # nosec B101  # v1 → v2

    def test_diff_between_versions(self):
        summary = snapshots.analyze_snapshots(FIXTURE)
        hist = summary.files[0]
        diff = snapshots.diff_versions(hist.versions[0], hist.versions[1])
        assert "-print('v1')" in diff  # nosec B101
        assert "+print('v2')" in diff  # nosec B101
