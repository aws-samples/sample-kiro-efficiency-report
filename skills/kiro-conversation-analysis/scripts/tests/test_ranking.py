# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# SPDX-License-Identifier: MIT-0
"""Tests for cross-session ranking: grouping, sorting, output formats, and the
`list --sort/--group-by/--top/--format` command.

Grouping reports numbers only: a "root" group is a conversation plus the sessions
whose ``rootConversationId`` points at it, with the root's own numbers separate.
"""
import csv
import io
import json
from datetime import datetime
from pathlib import Path

import pytest

from conversation_analysis import cli, ranking, session_store
from conversation_analysis.extract.metrics import extract_metrics
from conversation_analysis.ranking import SessionStats

FIXTURE = Path(__file__).parent / "fixtures" / "sample-session"


def _stats(sid, *, credits=0.0, active=0, root=None, wf=None, wf_name="", title=None,
           workspace="/ws", model="auto", created=1_000, modified=2_000, tools=0,
           subs=0, ctx=None, usage=True, readable=True, runs=None):
    return SessionStats(
        session_id=sid, title=title or sid, workspace=workspace, model_id=model,
        root_id=root, workflow_id=wf, workflow_name=wf_name, created_ms=created,
        modified_ms=modified, credits=credits, active_ms=active, tool_calls=tools,
        sub_agents=subs, peak_context_pct=ctx, has_usage=usage, readable=readable,
        runs=runs or [],
    )  # fmt: skip


def _local_ms(*args):
    """Epoch ms of a local datetime (month grouping uses local calendar months)."""
    return int(datetime(*args).timestamp() * 1000)


@pytest.mark.unit
class TestMonthGrouping:
    def test_a_session_spanning_two_months_is_split_by_run_end(self):
        # Given: one session with a run ending in October and two in November
        oct_end, nov_a, nov_b = _local_ms(2026, 10, 31, 23, 0), _local_ms(2026, 11, 1, 1), _local_ms(2026, 11, 2)
        s = _stats("sess_a", credits=10.0, tools=9, subs=2, ctx=50.0,
                   runs=[(oct_end, 4.0, 1_000), (nov_a, 5.0, 2_000), (nov_b, 1.0, 500)])  # fmt: skip

        # When: grouped by month
        rows = {g.key: g.to_row() for g in ranking.group_sessions([s], "month")[0]}

        # Then: each month holds its own runs' credits and active time
        assert set(rows) == {"2026-10", "2026-11"}  # nosec B101
        assert rows["2026-10"]["credits"] == 4.0  # nosec B101
        assert rows["2026-11"]["credits"] == 6.0  # nosec B101
        assert rows["2026-11"]["active_ms_sum"] == 2_500  # nosec B101
        assert rows["2026-10"]["sessions"] == rows["2026-11"]["sessions"] == 1  # nosec B101
        # Per-session counts are not split by month.
        assert rows["2026-11"]["tool_calls"] is None  # nosec B101
        assert rows["2026-11"]["sub_agents"] is None  # nosec B101
        assert rows["2026-11"]["peak_context_pct"] is None  # nosec B101

    def test_month_totals_add_up_to_the_session_totals(self):
        runs = [(_local_ms(2026, m, 15), float(m), 10) for m in (7, 8, 8, 9)]
        s = _stats("sess_a", credits=sum(c for _, c, _ in runs), runs=runs)
        rows = [g.to_row() for g in ranking.group_sessions([s], "month")[0]]
        assert sum(r["credits"] for r in rows) == pytest.approx(s.credits)  # nosec B101

    def test_session_without_runs_counts_in_its_last_modified_month(self):
        s = _stats("sess_a", usage=False, modified=_local_ms(2026, 9, 3))
        row = ranking.group_sessions([s], "month")[0][0].to_row()
        assert row["key"] == "2026-09"  # nosec B101
        assert row["credits"] == 0  # nosec B101
        assert row["sessions_without_usage"] == 1  # nosec B101

    def test_month_rows_default_to_calendar_order(self, monkeypatch, capsys):
        metas = [_meta("sess_a"), _meta("sess_b")]
        numbers = {
            "sess_a": _stats("sess_a", runs=[(_local_ms(2026, 11, 2), 1.0, 0)]),
            "sess_b": _stats("sess_b", runs=[(_local_ms(2026, 8, 2), 9.0, 0)]),
        }
        monkeypatch.setattr(session_store, "list_all_sessions", lambda *a, **k: metas)
        monkeypatch.setattr(ranking, "collect_stats", lambda m: numbers[m.session_id])

        assert cli._cmd_list(group_by="month", fmt="json") == 0  # nosec B101
        doc = json.loads(capsys.readouterr().out)
        assert [r["key"] for r in doc["rows"]] == ["2026-08", "2026-11"]  # nosec B101
        assert doc["sort"] == "month"  # nosec B101

    def test_runs_carry_their_end_time(self):
        m = extract_metrics(FIXTURE, "sample-session")
        assert m.executions  # nosec B101
        assert all(e.ended_ms for e in m.executions)  # nosec B101


def _root_family():
    """A root conversation, two workflow steps pointing at it, and one loner."""
    return [
        _stats("sess_root", credits=10.0, active=5_000, created=1_000, modified=9_000),
        _stats("sess_s1", credits=4.0, active=2_000, root="sess_root", wf="wf_a",
               wf_name="build", created=2_000, modified=4_000),
        _stats("sess_s2", credits=1.5, active=1_000, root="sess_root", wf="wf_a",
               wf_name="build", created=3_000, modified=12_000),
        _stats("sess_alone", credits=7.0, active=700),
    ]  # fmt: skip


@pytest.mark.unit
class TestGrouping:
    def test_root_group_totals_include_the_root_and_split_own_from_linked(self):
        groups, skipped = ranking.group_sessions(
            _root_family(), "root", {"sess_root": "Root title"}
        )
        by_key = {g.key: g.to_row() for g in groups}
        row = by_key["sess_root"]
        assert skipped == 0  # nosec B101
        assert row["label"] == "Root title"  # nosec B101
        assert row["sessions"] == 3  # nosec B101
        assert row["credits"] == 15.5  # nosec B101
        assert row["credits_own"] == 10.0  # nosec B101
        assert row["credits_linked"] == 5.5  # nosec B101
        assert row["active_ms_own"] == 5_000  # nosec B101
        assert row["active_ms_linked"] == 3_000  # nosec B101
        # Span is wall clock first created -> last modified, not a sum.
        assert row["span_ms"] == 12_000 - 1_000  # nosec B101

    def test_session_with_no_root_is_its_own_group(self):
        groups, _ = ranking.group_sessions(_root_family(), "root")
        keys = {g.key for g in groups}
        assert "sess_alone" in keys  # nosec B101
        assert len(groups) == 2  # nosec B101

    def test_root_missing_from_the_selection_is_still_grouped(self):
        # Filtered selection holds only the steps; the root is not in it.
        steps = [s for s in _root_family() if s.root_id]
        groups, _ = ranking.group_sessions(steps, "root", {"sess_root": "Root title"})
        row = groups[0].to_row()
        assert row["label"] == "Root title"  # nosec B101
        assert row["sessions"] == 2  # nosec B101
        assert row["credits_own"] == 0  # nosec B101
        assert row["credits_linked"] == 5.5  # nosec B101

    def test_root_label_when_root_session_is_not_in_the_store(self):
        steps = [s for s in _root_family() if s.root_id]
        groups, _ = ranking.group_sessions(steps, "root", {})
        assert "not in store" in groups[0].label  # nosec B101

    def test_workflow_grouping_skips_sessions_that_are_not_steps(self):
        groups, skipped = ranking.group_sessions(_root_family(), "workflow")
        assert [g.key for g in groups] == ["wf_a"]  # nosec B101
        assert groups[0].label == "build"  # nosec B101
        assert groups[0].to_row()["credits"] == 5.5  # nosec B101
        assert skipped == 2  # nosec B101  # the root and the loner

    def test_workspace_and_model_grouping_aggregate_by_field(self):
        stats = [
            _stats("a", credits=1, workspace="/x", model="m1"),
            _stats("b", credits=2, workspace="/x", model="m2"),
            _stats("c", credits=4, workspace="/y", model="m1"),
        ]
        by_ws = {g.key: g.to_row()["credits"] for g in ranking.group_sessions(stats, "workspace")[0]}
        by_model = {g.key: g.to_row()["credits"] for g in ranking.group_sessions(stats, "model")[0]}
        assert by_ws == {"/x": 3, "/y": 4}  # nosec B101
        assert by_model == {"m1": 5, "m2": 2}  # nosec B101

    def test_sessions_without_usage_and_unreadable_are_counted_not_dropped(self):
        stats = [
            _stats("a", credits=3),
            _stats("b", usage=False),
            _stats("c", usage=False, readable=False),
        ]
        row = ranking.group_sessions(stats, "workspace")[0][0].to_row()
        assert row["sessions"] == 3  # nosec B101
        assert row["sessions_without_usage"] == 1  # nosec B101
        assert row["sessions_unreadable"] == 1  # nosec B101


@pytest.mark.unit
class TestSorting:
    def test_largest_first_for_each_metric(self):
        rows = [
            {"credits": 1, "active_ms_sum": 30, "span_ms": 5, "tool_calls": 9, "sub_agents": 0, "peak_context_pct": 10.0},
            {"credits": 3, "active_ms_sum": 10, "span_ms": 50, "tool_calls": 1, "sub_agents": 4, "peak_context_pct": 90.0},
            {"credits": 2, "active_ms_sum": 20, "span_ms": 25, "tool_calls": 5, "sub_agents": 2, "peak_context_pct": 50.0},
        ]  # fmt: skip
        expected = {
            "credits": [3, 2, 1],
            "active-time": [30, 20, 10],
            "span": [50, 25, 5],
            "tool-calls": [9, 5, 1],
            "sub-agents": [4, 2, 0],
        }
        field = {"credits": "credits", "active-time": "active_ms_sum", "span": "span_ms",
                 "tool-calls": "tool_calls", "sub-agents": "sub_agents"}  # fmt: skip
        for sort, order in expected.items():
            assert [r[field[sort]] for r in ranking.sort_rows(rows, sort)] == order  # nosec B101

    def test_rows_without_a_value_sort_last(self):
        rows = [
            {"peak_context_pct": None},
            {"peak_context_pct": 20.0},
            {"peak_context_pct": 80.0},
        ]
        got = [r["peak_context_pct"] for r in ranking.sort_rows(rows, "context")]
        assert got == [80.0, 20.0, None]  # nosec B101


@pytest.mark.unit
class TestOutputFormats:
    def _rows(self):
        groups, _ = ranking.group_sessions(_root_family(), "root", {"sess_root": 'Root, "quoted"'})
        return [g.to_row() for g in groups]

    def test_csv_has_stable_header_and_blanks_for_inapplicable_fields(self):
        parsed = list(csv.DictReader(io.StringIO(ranking.rows_to_csv(self._rows()))))
        assert list(parsed[0].keys()) == list(ranking.ROW_FIELDS)  # nosec B101
        alone = next(r for r in parsed if r["key"] == "sess_alone")
        assert alone["credits"] == "7.0"  # nosec B101
        root = next(r for r in parsed if r["key"] == "sess_root")
        assert root["label"] == 'Root, "quoted"'  # nosec B101  # quoting survives

    def test_non_root_rows_leave_own_and_linked_empty_in_csv(self):
        groups, _ = ranking.group_sessions([_stats("a", credits=1)], "workspace")
        parsed = list(csv.DictReader(io.StringIO(ranking.rows_to_csv([g.to_row() for g in groups]))))
        assert parsed[0]["credits_own"] == ""  # nosec B101

    def test_json_has_rows_and_summary(self):
        doc = json.loads(
            ranking.rows_to_json(self._rows(), group_by="root", sort="credits", summary={"groups": 2})
        )
        assert doc["group_by"] == "root"  # nosec B101
        assert doc["summary"] == {"groups": 2}  # nosec B101
        assert len(doc["rows"]) == 2  # nosec B101


def _meta(sid, *, title="t", workspace="/ws", modified=2_000, raw=None):
    return session_store.SessionMeta(
        session_id=sid, title=title, agent_mode="vibe", workspace=workspace,
        created_at_ms=1_000, last_modified_ms=modified, model_id="auto", status="idle",
        description="", schema_version="1.0.0", data_model_version=1,
        session_dir=Path("/nonexistent") / sid, workspace_hash="h", raw=raw or {},
    )  # fmt: skip


@pytest.mark.unit
class TestLinkHelpers:
    def test_root_conversation_id_and_workflow_ref_read_session_json_fields(self):
        meta = _meta("s", raw={
            "rootConversationId": "sess_root",
            "_meta": {"kiro": {"workflow": {"workflowId": "wf_1", "workflowName": "build", "nodeId": "code"}}},
        })  # fmt: skip
        assert session_store.root_conversation_id(meta) == "sess_root"  # nosec B101
        ref = session_store.workflow_ref(meta)
        assert (ref.workflow_id, ref.workflow_name, ref.node_id) == ("wf_1", "build", "code")  # nosec B101

    def test_plain_session_has_no_links(self):
        meta = _meta("s", raw={"_meta": {"kiro": {"policyPreset": ["x"]}}})
        assert session_store.root_conversation_id(meta) is None  # nosec B101
        assert session_store.workflow_ref(meta) is None  # nosec B101

    def test_malformed_meta_does_not_raise(self):
        meta = _meta("s", raw={"rootConversationId": 5, "_meta": {"kiro": "oops"}})
        assert session_store.root_conversation_id(meta) is None  # nosec B101
        assert session_store.workflow_ref(meta) is None  # nosec B101


@pytest.mark.unit
class TestListRankingCommand:
    @pytest.fixture
    def store(self, monkeypatch):
        """Three sessions (root + step in /ws-a, loner in /ws-b) with fixed numbers."""
        metas = [
            _meta("sess_root", title="Root", workspace="/ws-a", modified=9_000),
            _meta("sess_step", title="build \u00b7 code", workspace="/ws-a", modified=8_000),
            _meta("sess_alone", title="Alone", workspace="/ws-b", modified=7_000),
        ]
        numbers = {
            "sess_root": _stats("sess_root", credits=10.0, workspace="/ws-a"),
            "sess_step": _stats("sess_step", credits=4.0, root="sess_root", wf="wf_a",
                                wf_name="build", workspace="/ws-a"),
            "sess_alone": _stats("sess_alone", credits=7.0, workspace="/ws-b"),
        }  # fmt: skip
        monkeypatch.setattr(session_store, "list_all_sessions", lambda *a, **k: metas)
        monkeypatch.setattr(ranking, "collect_stats", lambda m: numbers[m.session_id])
        return metas

    def test_json_ranking_groups_by_root_and_sorts_by_credits(self, store, capsys):
        assert cli._cmd_list(group_by="root", sort_by="credits", fmt="json") == 0  # nosec B101
        doc = json.loads(capsys.readouterr().out)
        assert [r["key"] for r in doc["rows"]] == ["sess_root", "sess_alone"]  # nosec B101
        assert doc["rows"][0]["credits"] == 14.0  # nosec B101  # 10 own + 4 linked
        assert doc["summary"]["filters_applied"] is False  # nosec B101

    def test_top_limits_rows_but_summary_counts_all_groups(self, store, capsys):
        cli._cmd_list(group_by="root", top=1, fmt="json")
        doc = json.loads(capsys.readouterr().out)
        assert len(doc["rows"]) == 1  # nosec B101
        assert doc["summary"]["groups"] == 2  # nosec B101
        assert doc["summary"]["groups_shown"] == 1  # nosec B101

    def test_filters_narrow_the_sessions_before_grouping_and_are_reported(self, store, capsys):
        cli._cmd_list(workspace_substring="ws-a", group_by="workspace", fmt="json")
        doc = json.loads(capsys.readouterr().out)
        assert [r["key"] for r in doc["rows"]] == ["/ws-a"]  # nosec B101
        assert doc["summary"]["filters_applied"] is True  # nosec B101

    def test_table_output_is_all_stdout_and_warns_when_filtered(self, store, capsys):
        assert cli._cmd_list(workspace_substring="ws-a", sort_by="credits") == 0  # nosec B101
        captured = capsys.readouterr()
        assert captured.err == ""  # nosec B101
        assert "Grouped by session, sorted by credits" in captured.out  # nosec B101
        assert "before grouping" in captured.out  # nosec B101

    def test_plain_list_is_unchanged_without_ranking_flags(self, store, capsys):
        assert cli._cmd_list() == 0  # nosec B101
        out = capsys.readouterr().out
        assert "Grouped by" not in out  # nosec B101
        assert "sess_" not in out  # nosec B101  # rows use the short id
        assert "Root" in out  # nosec B101

    def test_workflow_grouping_with_no_steps_explains_itself(self, store, capsys):
        cli._cmd_list(workspace_substring="ws-b", group_by="workflow")
        out = capsys.readouterr().out
        assert "None of the 1 selected session(s) are workflow steps" in out  # nosec B101

    def test_prompt_flag_cannot_be_combined_with_ranking(self, store, capsys):
        assert cli._cmd_list(prompt_chars=50, sort_by="credits") == 2  # nosec B101
        assert "cannot be combined" in capsys.readouterr().err  # nosec B101

    def test_top_must_be_positive(self, store, capsys):
        assert cli._cmd_list(top=0, sort_by="credits") == 2  # nosec B101
        assert "--top" in capsys.readouterr().err  # nosec B101


@pytest.mark.unit
class TestTableAlignment:
    @pytest.mark.parametrize("group_by", ranking.GROUP_BY_CHOICES)
    def test_every_row_has_the_same_width_even_with_long_titles(self, group_by, capsys):
        long_title = "A very long conversation title that must be cut to fit " * 3
        stats = [
            _stats("sess_a", credits=1234.5, title=long_title, workspace=long_title, model=long_title),
            _stats("sess_b", credits=2.0, title="short", workspace="/w", model="m"),
            _stats("sess_c", credits=0.5, title="exactly-" + "x" * 60, root="sess_a"),
        ]  # fmt: skip
        groups, _ = ranking.group_sessions(stats, group_by, {"sess_a": long_title})
        rows = [g.to_row() for g in groups]
        cli._print_ranking_table(rows, group_by)
        lines = [ln for ln in capsys.readouterr().out.splitlines() if ln]
        assert len({len(ln) for ln in lines}) == 1, [len(ln) for ln in lines]  # nosec B101

    def test_label_with_a_newline_stays_on_one_line(self, capsys):
        stats = [_stats("sess_a", title="first line\nsecond line")]
        rows = [g.to_row() for g in ranking.group_sessions(stats, "session")[0]]
        cli._print_ranking_table(rows, "session")
        assert len(capsys.readouterr().out.splitlines()) == 3  # nosec B101  # header, rule, row


@pytest.mark.unit
class TestPerTurnCredits:
    def test_turn_credits_add_up_to_the_session_total(self):
        m = extract_metrics(FIXTURE, "sample-session")
        assert all(t.credits is not None for t in m.turn_timing)  # nosec B101
        assert sum(t.credits for t in m.turn_timing) == pytest.approx(m.total_credits)  # nosec B101
