# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# SPDX-License-Identifier: MIT-0
"""Tests for model-switch and starting-context metrics.

``model_route`` records become ModelSwitch rows; ``session_start`` records become
ContextAtStart rows sized in characters. Both are orchestrator-level only.
"""
import pytest

from conversation_analysis.extract.metrics import extract_metrics_from_transcript
from conversation_analysis.transcript import Record, Transcript, Turn


def _transcript(records, turns=()):
    return Transcript(
        session_id="s", records=list(records), sub_executions=[], turns=list(turns)
    )


@pytest.mark.unit
class TestModelSwitches:
    def test_model_route_becomes_a_switch_with_its_turn(self):
        route = Record(
            "r1",
            120_000,
            "model_route",
            "model_route",
            payload={
                "fromModel": "auto-balanced",
                "toModel": "auto-smart",
                "reason": "classifier",
                "handoffMode": "compacted",
            },
        )
        turns = [
            Turn("first", 0, 0, 1),
            Turn("second", 100_000, 1, 2),
            Turn("third", 200_000, 2, 3),
        ]
        m = extract_metrics_from_transcript(_transcript([route], turns))
        assert len(m.model_switches) == 1  # nosec B101
        switch = m.model_switches[0]
        assert (switch.from_model, switch.to_model) == (  # nosec B101
            "auto-balanced",
            "auto-smart",
        )
        assert switch.reason == "classifier"  # nosec B101
        assert switch.handoff_mode == "compacted"  # nosec B101
        # 120s falls inside the second turn (began at 100s, next at 200s).
        assert switch.turn_index == 1  # nosec B101

    def test_switch_before_first_user_message_has_no_turn(self):
        route = Record("r1", 1, "model_route", "model_route", payload={})
        turns = [Turn("first", 500, 0, 1)]
        m = extract_metrics_from_transcript(_transcript([route], turns))
        assert m.model_switches[0].turn_index is None  # nosec B101
        assert m.model_switches[0].from_model == "?"  # nosec B101

    def test_no_model_route_means_no_switches(self):
        m = extract_metrics_from_transcript(_transcript([]))
        assert m.model_switches == []  # nosec B101


def _start(**payload):
    return Record("s1", 0, "session_start", "session_start", payload=payload)


@pytest.mark.unit
class TestContextAtStart:
    def test_sizes_are_character_counts_and_steering_is_listed_largest_first(self):
        start = _start(
            agentType="spec",
            content="x" * 1000,
            steeringDocuments=[
                {"displayName": "small", "scope": "global", "id": "file:///a", "content": "a" * 10},
                {"displayName": "big", "scope": "workspace", "id": "file:///b", "content": "b" * 500},
                {"displayName": "medium", "scope": "global", "id": "file:///c", "content": "c" * 50},
                {"displayName": "tiny", "scope": "global", "id": "file:///d", "content": "d" * 1},
            ],
        )
        ctx = extract_metrics_from_transcript(_transcript([start])).context_at_start[0]
        assert ctx.agent_type == "spec"  # nosec B101
        assert ctx.prompt_chars == 1000  # nosec B101
        assert ctx.steering_docs == 4  # nosec B101
        assert ctx.steering_chars == 561  # nosec B101
        assert ctx.total_chars == 1561  # nosec B101
        assert [(d.name, d.chars) for d in ctx.steering] == [  # nosec B101
            ("big", 500), ("medium", 50), ("small", 10), ("tiny", 1),
        ]  # fmt: skip
        assert ctx.steering[0].scope == "workspace"  # nosec B101

    def test_prompt_sections_are_top_level_tags_and_add_up_to_the_prompt(self):
        prompt = "intro " + "<memories>" + "m" * 100 + "</memories>" + " <file_tree>" + "f" * 40 + "</file_tree> tail"
        ctx = extract_metrics_from_transcript(_transcript([_start(content=prompt)])).context_at_start[0]
        by_name = {s.name: s.chars for s in ctx.prompt_sections}
        assert by_name["memories"] == len("<memories>" + "m" * 100 + "</memories>")  # nosec B101
        assert by_name["file_tree"] == len("<file_tree>" + "f" * 40 + "</file_tree>")  # nosec B101
        assert sum(by_name.values()) == len(prompt)  # nosec B101  # nothing lost
        assert ctx.prompt_sections[0].name == "memories"  # nosec B101  # largest first
        assert "(text outside tags)" in by_name  # nosec B101

    def test_same_tag_name_used_twice_is_added_together(self):
        prompt = "<a>" + "1" * 10 + "</a><b>" + "2" * 5 + "</b><a>" + "3" * 10 + "</a>"
        ctx = extract_metrics_from_transcript(_transcript([_start(content=prompt)])).context_at_start[0]
        by_name = {s.name: s.chars for s in ctx.prompt_sections}
        assert by_name["a"] == 2 * len("<a>" + "1" * 10 + "</a>")  # nosec B101

    def test_nested_tags_count_once_in_the_outer_block(self):
        prompt = "<outer>" + "<inner>" + "x" * 20 + "</inner>" + "</outer>"
        ctx = extract_metrics_from_transcript(_transcript([_start(content=prompt)])).context_at_start[0]
        assert [s.name for s in ctx.prompt_sections] == ["outer"]  # nosec B101
        assert ctx.prompt_sections[0].chars == len(prompt)  # nosec B101

    def test_identical_documents_are_marked_against_the_first_and_counted(self):
        text = "same rules " * 20
        start = _start(
            steeringDocuments=[
                {"displayName": "first", "scope": "global", "id": "file:///1", "content": text},
                {"displayName": "other", "scope": "global", "id": "file:///2", "content": "different"},
                {"displayName": "copy", "scope": "workspace", "id": "file:///3", "content": text},
            ]
        )
        ctx = extract_metrics_from_transcript(_transcript([start])).context_at_start[0]
        marks = {d.name: d.identical_to for d in ctx.steering}
        assert marks == {"first": None, "other": None, "copy": "first"}  # nosec B101
        assert ctx.duplicate_chars == len(text)  # nosec B101

    def test_empty_documents_are_never_called_identical(self):
        start = _start(
            steeringDocuments=[
                {"displayName": "a", "id": "file:///1", "content": ""},
                {"displayName": "b", "id": "file:///2", "content": ""},
            ]
        )
        ctx = extract_metrics_from_transcript(_transcript([start])).context_at_start[0]
        assert ctx.duplicate_chars == 0  # nosec B101

    def test_source_is_a_readable_path_with_home_shown_as_tilde(self):
        from pathlib import Path

        home = str(Path.home())
        start = _start(
            steeringDocuments=[
                {"displayName": "x", "id": f"file://{home}/.kiro/steering/my%20rule.md", "content": "z"},
            ]
        )
        ctx = extract_metrics_from_transcript(_transcript([start])).context_at_start[0]
        assert ctx.steering[0].source == "~/.kiro/steering/my rule.md"  # nosec B101

    def test_missing_fields_do_not_raise(self):
        ctx = extract_metrics_from_transcript(_transcript([_start()])).context_at_start[0]
        assert (ctx.prompt_chars, ctx.steering_docs, ctx.steering_chars) == (0, 0, 0)  # nosec B101
        assert ctx.agent_type == "?"  # nosec B101
        assert ctx.prompt_sections == [] and ctx.steering == []  # nosec B101  # fmt: skip

    def test_non_dict_steering_entries_are_ignored(self):
        start = _start(steeringDocuments=["junk", None, {"displayName": "ok", "content": "zz"}])
        ctx = extract_metrics_from_transcript(_transcript([start])).context_at_start[0]
        assert ctx.steering_docs == 1  # nosec B101
        assert ctx.steering_chars == 2  # nosec B101


def _context(*, prompt="", docs=()):
    from conversation_analysis import cli  # noqa: F401  (import check only)

    start = _start(
        agentType="vibe",
        content=prompt,
        steeringDocuments=[
            {"displayName": n, "scope": sc, "id": f"file:///{n}", "content": c} for n, sc, c in docs
        ],
    )
    return extract_metrics_from_transcript(_transcript([start])).context_at_start


@pytest.mark.unit
class TestContextAtStartTable:
    def test_shows_every_section_and_document_with_shares_of_the_total(self, capsys):
        from conversation_analysis import cli

        prompt = "<memories>" + "m" * 990 + "</memories>"  # 1,011 chars
        ctxs = _context(prompt=prompt, docs=[("rule-a", "global", "a" * 1000), ("tiny", "workspace", "t" * 3)])
        cli._print_context_at_start(ctxs)
        out = capsys.readouterr().out
        total = ctxs[0].total_chars
        assert f"{total:,} characters = prompt 1,011 + steering documents 1,003" in out  # nosec B101
        assert "memories" in out and "rule-a" in out and "tiny" in out  # nosec B101
        assert "workspace" in out  # nosec B101  # scope column
        assert "<1%" in out  # nosec B101  # the 3-character document

    def test_identical_copies_are_marked_and_summed_below_the_table(self, capsys):
        from conversation_analysis import cli

        cli._print_context_at_start(_context(docs=[("orig", "global", "x" * 500), ("copy", "global", "x" * 500)]))
        out = capsys.readouterr().out
        assert "same text as orig" in out  # nosec B101
        assert "500 characters" in out and "identical to an earlier one" in out  # nosec B101

    def test_long_document_lists_are_capped_but_counted(self, capsys):
        from conversation_analysis import cli

        docs = [(f"doc-{i:02d}", "global", "d" * (100 + i)) for i in range(35)]
        cli._print_context_at_start(_context(docs=docs))
        out = capsys.readouterr().out
        assert "Steering document (35)" in out  # nosec B101
        assert "(5 more documents; all are in --format json)" in out  # nosec B101
        assert "doc-34" in out and "doc-00" not in out  # nosec B101  # largest shown, smallest folded

    def test_no_steering_documents_says_so(self, capsys):
        from conversation_analysis import cli

        cli._print_context_at_start(_context(prompt="<a>x</a>"))
        assert "No steering documents were loaded." in capsys.readouterr().out  # nosec B101

    def test_one_block_per_agent_run(self, capsys):
        from conversation_analysis import cli

        both = _context(prompt="<a>x</a>") + _context(prompt="<b>yy</b>")
        cli._print_context_at_start(both)
        out = capsys.readouterr().out
        assert "Agent run 1 of 2" in out and "Agent run 2 of 2" in out  # nosec B101
