# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# SPDX-License-Identifier: MIT-0

"""Tests for label extraction and the scoped-extraction selection resolver.

Note: ``extract_task_label`` keeps its name deliberately — it parses spec-task
headings like "Task 3.9:" from a dispatch prompt, which are genuinely *tasks*
(the spec's unit of work), distinct from the *sub-agent* that executes them.
"""

from pathlib import Path

import pytest

from conversation_analysis.extract.demux import DemuxedSubAgent
from conversation_analysis.extract.labels import extract_task_label
from conversation_analysis.extract.selection import SubAgentSelection, resolve_selection
from conversation_analysis.session_store import SessionMeta, select_session
from conversation_analysis.transcript import Record


def _rec(kind: str, tool: str | None = None) -> Record:
    return Record(
        record_id="r",
        timestamp_ms=0,
        kind=kind,  # type: ignore[arg-type]
        raw_type=kind,
        tool_name=tool,
    )


def _subagent(
    subagent_id: str, prompt: str, n_assistant: int = 0, n_edits: int = 0
) -> DemuxedSubAgent:
    records = [_rec("assistant") for _ in range(n_assistant)]
    records += [_rec("tool_call", "str_replace") for _ in range(n_edits)]
    return DemuxedSubAgent(
        subagent_id=subagent_id,
        dispatch_prompt=prompt,
        records=records,
        status="completed",
        first_timestamp=None,
        last_timestamp=None,
    )


@pytest.mark.unit
class TestLabelExtraction:
    def test_spec_task_heading(self):
        p = (
            "Execute this single spec task and nothing more. Phase P1 verification gate.\n"
            "Spec path: /x/y\n"
            "Task 3.9: Run the runtime and agent unit suites to confirm green (Req 6.1)."
        )
        assert extract_task_label(p).startswith("3.9: Run the runtime and agent unit suites")  # nosec B101

    def test_quoted_task_heading(self):
        p = 'Execute Task "11.1 Record the end timestamp and calculate duration" from the spec.'
        assert extract_task_label(p) == "11.1: Record the end timestamp and calculate duration"  # nosec B101

    def test_does_not_match_possessive_or_paren_in_prose(self):
        # "Task 9.1's" and "task 5.4)" must NOT be treated as the heading.
        p = (
            "Execute this single spec task and nothing more. Phase P2 test-adaptation task.\n"
            "Spec path: /x\n"
            "This adapts the tests that Task 9.1's run surfaced and that task 5.4) touched."
        )
        # Falls back to the Phase descriptor, not a bogus "9.1:"/"5.4:" label.
        assert extract_task_label(p) == "Phase P2 test-adaptation task"  # nosec B101

    def test_phase_descriptor_fallback(self):
        p = "Execute this single spec task and nothing more. Phase P3 consumer rewire.\nSpec path: /x"
        assert extract_task_label(p) == "Phase P3 consumer rewire"  # nosec B101

    def test_first_line_fallback(self):
        p = "Execute this task and nothing more: re-verify the affected suites, then REDEPLOY."
        label = extract_task_label(p)
        assert label.startswith("re-verify the affected suites")  # nosec B101

    def test_empty(self):
        assert extract_task_label(None) == ""  # nosec B101
        assert extract_task_label("") == ""  # nosec B101

    def test_truncation(self):
        p = "Task 1.1: " + "x" * 500
        assert len(extract_task_label(p, max_len=40)) == 40  # nosec B101


@pytest.mark.unit
class TestSubAgentMetrics:
    FIXTURE = (
        __import__("pathlib").Path(__file__).parent
        / "fixtures"
        / "sample-session"
    )

    def test_resolve_by_id_prefix_and_fields(self):
        from conversation_analysis.extract.metrics import extract_subagent_metrics

        tm = extract_subagent_metrics(self.FIXTURE, "sub-bad")
        assert tm.subagent_id == "sub-bad"  # nosec B101
        assert tm.status == "aborted"  # nosec B101
        assert tm.errors == 3  # nosec B101  # three failing execute_bash results
        assert tm.error_message is not None  # nosec B101
        # sub-bad ran 3 execute_bash calls, no edits
        tools = {t.tool_name: t.call_count for t in tm.tool_usage}
        assert tools.get("execute_bash") == 3  # nosec B101
        assert tm.edits == 0  # nosec B101
        assert tm.tool_calls == 3  # nosec B101
        assert tm.tool_results == 3  # nosec B101

    def test_good_subagent_fields(self):
        from conversation_analysis.extract.metrics import extract_subagent_metrics

        tm = extract_subagent_metrics(self.FIXTURE, "sub-good")
        assert tm.status == "completed"  # nosec B101
        assert tm.assistant_texts == 2  # nosec B101  # g2, g5 assistant records
        assert tm.tool_calls == 1  # nosec B101  # g3 tool_call record
        assert tm.tool_results == 1  # nosec B101  # g4 tool_result record
        assert tm.errors == 0  # nosec B101

    def test_unknown_subagent_raises(self):
        from conversation_analysis.extract.metrics import extract_subagent_metrics

        with pytest.raises(SystemExit):
            extract_subagent_metrics(self.FIXTURE, "nope")


@pytest.mark.unit
class TestSelectionResolver:
    def _subagents(self):
        return [
            _subagent("aaaa1111", "Task 1: a", n_assistant=100, n_edits=40),  # big, edits
            _subagent("bbbb2222", "Task 2: b", n_assistant=50, n_edits=0),
            _subagent("cccc3333", "Task 3: c", n_assistant=5, n_edits=1),
        ]

    async def test_empty_selection_returns_all(self):
        subagents = self._subagents()
        out = await resolve_selection(subagents, SubAgentSelection())
        assert [s.subagent_id for s in out] == [s.subagent_id for s in subagents]  # nosec B101

    async def test_prefix_selection(self):
        subagents = self._subagents()
        out = await resolve_selection(
            subagents, SubAgentSelection(subagent_prefixes=("bbbb",))
        )
        assert [s.subagent_id for s in out] == ["bbbb2222"]  # nosec B101

    async def test_top_n_by_activity(self):
        subagents = self._subagents()
        out = await resolve_selection(subagents, SubAgentSelection(top=2))
        # top 2 by assistant-record count = aaaa(100), bbbb(50); order preserved
        assert {s.subagent_id for s in out} == {"aaaa1111", "bbbb2222"}  # nosec B101

    async def test_min_actions(self):
        subagents = self._subagents()
        # actions = assistant + edits: aaaa=140, bbbb=50, cccc=6
        out = await resolve_selection(subagents, SubAgentSelection(min_actions=50))
        assert {s.subagent_id for s in out} == {"aaaa1111", "bbbb2222"}  # nosec B101

    async def test_union_of_criteria(self):
        subagents = self._subagents()
        out = await resolve_selection(
            subagents, SubAgentSelection(subagent_prefixes=("cccc",), top=1)
        )
        # cccc (prefix) ∪ aaaa (top 1) = both
        assert {s.subagent_id for s in out} == {"aaaa1111", "cccc3333"}  # nosec B101

    async def test_order_preserved(self):
        subagents = self._subagents()
        out = await resolve_selection(subagents, SubAgentSelection(top=3))
        assert [s.subagent_id for s in out] == [s.subagent_id for s in subagents]  # nosec B101

    async def test_mismatches_only_requires_classifier(self):
        subagents = self._subagents()
        with pytest.raises(ValueError):
            await resolve_selection(subagents, SubAgentSelection(mismatches_only=True))


def _meta(session_id: str, title: str = "", created_at_ms: int = 0) -> SessionMeta:
    """Minimal SessionMeta for exercising the session selector."""
    return SessionMeta(
        session_id=session_id,
        title=title,
        agent_mode="vibe",
        workspace="/ws",
        created_at_ms=created_at_ms,
        last_modified_ms=created_at_ms,
        model_id="",
        status="",
        description="",
        schema_version="",
        data_model_version=1,
        session_dir=Path("/tmp/x"),
        workspace_hash="ws",
    )


@pytest.mark.unit
class TestSessionSelector:
    """`select_session` — the id/title resolver used by the CLI subcommands."""

    def _sessions(self):
        # `list` prints created oldest-first; select_session mirrors that order.
        return [
            _meta("sess_2307f2aa-1f6c-4c2f-a1ea-ace8041dfedb", "Implement 0018", 1),
            _meta("sess_137a9c2a-0000-0000-0000-000000000000", "Spec 14.1", 2),
        ]

    def test_short_id_from_list_round_trips(self):
        # The 8-char token `list` prints (sess_ stripped + [:8]) must resolve.
        got = select_session(self._sessions(), "2307f2aa")
        assert got.session_id == "sess_2307f2aa-1f6c-4c2f-a1ea-ace8041dfedb"  # nosec B101

    def test_full_id_prefix_still_matches(self):
        got = select_session(self._sessions(), "sess_2307f2aa")
        assert got.session_id == "sess_2307f2aa-1f6c-4c2f-a1ea-ace8041dfedb"  # nosec B101

    def test_exact_id_matches(self):
        got = select_session(
            self._sessions(), "sess_137a9c2a-0000-0000-0000-000000000000"
        )
        assert got.title == "Spec 14.1"  # nosec B101

    def test_latest_is_most_recent(self):
        assert select_session(self._sessions(), "latest").title == "Spec 14.1"  # nosec B101

    def test_title_substring_fallback(self):
        assert select_session(self._sessions(), "Spec 14").title == "Spec 14.1"  # nosec B101

    def test_no_match_raises(self):
        with pytest.raises(SystemExit):
            select_session(self._sessions(), "deadbeef")
