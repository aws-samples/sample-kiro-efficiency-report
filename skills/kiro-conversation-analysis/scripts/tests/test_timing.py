# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# SPDX-License-Identifier: MIT-0

"""Tests for the mechanical timing metrics.

Only two timing signals are reported, because they are the only ones Kiro's
storage actually records:
  - per-turn elapsed time (reported ``usage_summary.elapsedTime``, else the
    wall-clock gap between consecutive user messages)
  - per-sub-agent duration — the record-span of a sub-execution, which ranks the
    per-sub-agent table so a long-running sub-agent surfaces at the top

Per-command / per-tool-call timing is deliberately NOT computed (a tool call
and its result share a timestamp, and ``durationMs`` is absent for real tools),
so there are no tool-timing assertions here — the corresponding fields no
longer exist on the metrics objects.
"""

from pathlib import Path

import pytest

from conversation_analysis.extract.metrics import (
    extract_metrics,
    extract_metrics_from_transcript,
    extract_subagent_metrics,
)
from conversation_analysis.transcript import Record, Transcript, Turn

FIXTURE = Path(__file__).parent / "fixtures" / "sample-session"


@pytest.mark.unit
class TestPerTurnTiming:
    """Per-turn elapsed time against the bundled fixture.

    Two usage_summary records carry elapsedTime 37000 and 6000 ms.
    """

    def test_uses_reported_elapsed_time(self):
        m = extract_metrics(FIXTURE, "sample-session")
        assert len(m.turn_timing) == 2  # nosec B101
        assert m.turn_timing[0].elapsed_ms == 37000  # nosec B101
        assert m.turn_timing[0].elapsed_source == "reported"  # nosec B101
        assert m.turn_timing[1].elapsed_ms == 6000  # nosec B101
        assert m.turn_timing[1].elapsed_source == "reported"  # nosec B101

    def test_wall_clock_gap_fallback_between_user_messages(self):
        # Two user turns 90s apart, no usage_summary records at all.
        turns = [
            Turn("first", timestamp_ms=0, record_start_index=0, record_end_index=1),
            Turn(
                "second",
                timestamp_ms=90_000,
                record_start_index=1,
                record_end_index=2,
            ),
        ]
        tx = Transcript(
            session_id="s",
            records=[
                Record("u0", 0, "user", "user", text="first"),
                Record("u1", 90_000, "user", "user", text="second"),
            ],
            sub_executions=[],
            turns=turns,
        )
        m = extract_metrics_from_transcript(tx)
        assert m.turn_timing[0].elapsed_ms == 90_000  # nosec B101
        assert m.turn_timing[0].elapsed_source == "wall_clock"  # nosec B101
        # The final turn has no successor → no elapsed.
        assert m.turn_timing[1].elapsed_ms is None  # nosec B101
        assert m.turn_timing[1].elapsed_source == "none"  # nosec B101


def _usage(rid, ts_ms, elapsed_ms, credits):
    """A usage_summary record closing a run that took ``elapsed_ms``."""
    return Record(
        rid,
        ts_ms,
        "usage_summary",
        "usage_summary",
        extra={
            "prompt_turn_summaries": [{"usage": credits}],
            "elapsed_time": elapsed_ms,
        },
    )


@pytest.mark.unit
class TestRunAttribution:
    """A run's time and credits belong to the user message that STARTED it.

    A usage record is written when its run ends, and the run can absorb later
    user-role messages (workflow notifications). So the n-th usage record is not
    the n-th user message, and the turn a record physically sits in is not
    necessarily the one that started the run.
    """

    def test_run_that_absorbs_a_notification_is_shown_on_the_message_that_started_it(self):
        # Message 0 starts a 120s run. A notification (message 1) arrives at 60s,
        # during the run. The usage record is written at 120s, inside message 1.
        records = [
            Record("u0", 0, "user", "user", text="start"),
            Record("u1", 60_000, "user", "user", text="notification"),
            _usage("s0", 120_000, 120_000, 4.5),
        ]
        turns = [Turn("start", 0, 0, 1), Turn("notification", 60_000, 1, 3)]
        m = extract_metrics_from_transcript(
            Transcript(session_id="s", records=records, sub_executions=[], turns=turns)
        )
        assert m.turn_timing[0].credits == 4.5  # nosec B101
        assert m.turn_timing[0].elapsed_ms == 120_000  # nosec B101
        assert m.turn_timing[0].elapsed_source == "reported"  # nosec B101
        # The notification started no run, so it shows nothing and no wall-clock guess.
        assert m.turn_timing[1].credits is None  # nosec B101
        assert m.turn_timing[1].elapsed_ms is None  # nosec B101
        assert m.turn_timing[1].elapsed_source == "none"  # nosec B101

    def test_later_runs_land_on_the_later_messages_not_the_nth_message(self):
        # Four messages but only two runs: runs start at messages 0 and 3.
        records = [
            Record("u0", 0, "user", "user", text="a"),
            Record("u1", 10_000, "user", "user", text="note"),
            Record("u2", 20_000, "user", "user", text="note"),
            _usage("s0", 30_000, 30_000, 1.0),
            Record("u3", 1_000_000, "user", "user", text="b"),
            _usage("s1", 1_060_000, 60_000, 2.0),
        ]
        turns = [
            Turn("a", 0, 0, 1), Turn("note", 10_000, 1, 2), Turn("note", 20_000, 2, 4),
            Turn("b", 1_000_000, 4, 6),
        ]  # fmt: skip
        m = extract_metrics_from_transcript(
            Transcript(session_id="s", records=records, sub_executions=[], turns=turns)
        )
        credits = [t.credits for t in m.turn_timing]
        assert credits == [1.0, None, None, 2.0]  # nosec B101

    def test_turn_credits_always_add_up_to_the_session_total(self):
        records = [
            Record("u0", 0, "user", "user", text="a"),
            Record("u1", 5_000, "user", "user", text="note"),
            _usage("s0", 10_000, 10_000, 3.0),
            Record("u2", 100_000, "user", "user", text="b"),
            _usage("s1", 150_000, 50_000, 7.0),
        ]
        turns = [Turn("a", 0, 0, 1), Turn("note", 5_000, 1, 3), Turn("b", 100_000, 3, 5)]
        m = extract_metrics_from_transcript(
            Transcript(session_id="s", records=records, sub_executions=[], turns=turns)
        )
        assert sum(t.credits or 0 for t in m.turn_timing) == pytest.approx(m.total_credits)  # nosec B101

    def test_missing_elapsed_falls_back_to_the_message_holding_the_record(self):
        records = [
            Record("u0", 0, "user", "user", text="a"),
            Record(
                "s0", 5_000, "usage_summary", "usage_summary",
                extra={"prompt_turn_summaries": [{"usage": 2.0}]},
            ),
        ]  # fmt: skip
        turns = [Turn("a", 0, 0, 2)]
        m = extract_metrics_from_transcript(
            Transcript(session_id="s", records=records, sub_executions=[], turns=turns)
        )
        assert m.turn_timing[0].credits == 2.0  # nosec B101
        assert m.turn_timing[0].elapsed_ms is None  # nosec B101

    def test_active_time_is_the_sum_of_reported_runs_never_wall_clock_gaps(self):
        # Two runs of 10s and 20s separated by a long idle gap between messages.
        records = [
            Record("u0", 0, "user", "user", text="a"),
            _usage("s0", 10_000, 10_000, 1.0),
            Record("u1", 90_000_000, "user", "user", text="b"),
            _usage("s1", 90_020_000, 20_000, 1.0),
        ]
        turns = [Turn("a", 0, 0, 2), Turn("b", 90_000_000, 2, 4)]
        m = extract_metrics_from_transcript(
            Transcript(session_id="s", records=records, sub_executions=[], turns=turns)
        )
        assert m.total_active_ms == 30_000  # nosec B101

    def test_wall_clock_is_not_used_for_a_message_without_a_run_when_runs_exist(self):
        records = [
            Record("u0", 0, "user", "user", text="a"),
            _usage("s0", 10_000, 10_000, 1.0),
            Record("u1", 5_000_000, "user", "user", text="late notification"),
            Record("u2", 9_000_000, "user", "user", text="another"),
        ]
        turns = [Turn("a", 0, 0, 2), Turn("n", 5_000_000, 2, 3), Turn("x", 9_000_000, 3, 4)]
        m = extract_metrics_from_transcript(
            Transcript(session_id="s", records=records, sub_executions=[], turns=turns)
        )
        assert [t.elapsed_source for t in m.turn_timing] == ["reported", "none", "none"]  # nosec B101


@pytest.mark.unit
class TestPerSubAgentDuration:
    """Per-sub-agent duration and the duration-ranked per-sub-agent table.

    Fixture spans: sub-good 10:00:11 → 10:00:30 = 19000 ms;
    sub-bad 10:00:22 → 10:00:34 = 12000 ms.
    """

    def test_subagent_rows_carry_duration(self):
        m = extract_metrics(FIXTURE, "sample-session")
        by_id = {s.subagent_id: s for s in m.sub_agents}
        assert by_id["sub-good"].duration_ms == 19000  # nosec B101
        assert by_id["sub-bad"].duration_ms == 12000  # nosec B101

    def test_table_ranked_by_duration_slowest_first(self):
        m = extract_metrics(FIXTURE, "sample-session")
        # sub-good (19s) outranks sub-bad (12s) even though it isn't first
        # alphabetically and both are low-activity.
        assert [s.subagent_id for s in m.sub_agents] == ["sub-good", "sub-bad"]  # nosec B101

    def test_subagent_view_duration_matches_table(self):
        tm = extract_subagent_metrics(FIXTURE, "sub-bad", "sample-session")
        assert tm.duration_ms == 12000  # nosec B101
        assert tm.duration_minutes == pytest.approx(0.2)  # nosec B101

    def test_unknown_duration_sorts_last(self):
        # A sub-agent with no timestamps (duration None) must sort below any
        # timed sub-agent, regardless of its assistant-text count.
        from conversation_analysis.transcript import SubExecution

        def _sub(sid, first, last, n_assistant):
            recs = [
                Record(f"{sid}{i}", (first or 0) + i, "assistant", "assistant")
                for i in range(n_assistant)
            ]
            return SubExecution(
                sub_session_id=sid,
                sub_agent_name=None,
                dispatch_prompt=f"Task: {sid}",
                parent_execution_id=None,
                status="completed",
                response=None,
                error_message=None,
                records=recs,
                first_timestamp_ms=first,
                last_timestamp_ms=last,
            )

        timed = _sub("timed", 1000, 4000, n_assistant=1)  # 3000 ms
        untimed = _sub("untimed", None, None, n_assistant=99)  # no duration
        tx = Transcript(
            session_id="s",
            records=[Record("u", 0, "user", "user", text="go")],
            sub_executions=[untimed, timed],
            turns=[Turn("go", 0, 0, 1)],
        )
        m = extract_metrics_from_transcript(tx)
        # Timed sub-agent first despite the untimed one having far more texts.
        assert [s.subagent_id for s in m.sub_agents] == ["timed", "untimed"]  # nosec B101
        assert m.sub_agents[0].duration_ms == 3000  # nosec B101
        assert m.sub_agents[1].duration_ms is None  # nosec B101


@pytest.mark.unit
class TestToolTimingRemoved:
    """The misleading per-tool-call timing surface is gone — guard against a
    silent reintroduction."""

    def test_session_metrics_has_no_tool_timing_fields(self):
        m = extract_metrics(FIXTURE, "sample-session")
        assert not hasattr(m, "tool_timing")  # nosec B101
        assert not hasattr(m, "slowest_tool_calls")  # nosec B101
        assert not hasattr(m, "total_tool_ms")  # nosec B101

    def test_subagent_metrics_has_no_tool_timing_fields(self):
        tm = extract_subagent_metrics(FIXTURE, "sub-good", "sample-session")
        assert not hasattr(tm, "tool_timing")  # nosec B101
        assert not hasattr(tm, "slowest_tool_calls")  # nosec B101
