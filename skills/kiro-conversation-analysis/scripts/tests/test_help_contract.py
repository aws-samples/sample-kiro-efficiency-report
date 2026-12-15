# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# SPDX-License-Identifier: MIT-0
"""Tests that the CLI help matches the behaviour it describes.

The help is the only documentation an agent reads before using the tool, so these
tests fail when a documented option, output field or exit code stops being true.
"""
import json
from pathlib import Path

import pytest

from conversation_analysis import cli, ranking, session_store

FIXTURE = Path(__file__).parent / "fixtures" / "sample-session"


def _help(capsys, *argv):
    with pytest.raises(SystemExit) as exc:
        cli.main([*argv, "--help"])
    assert exc.value.code == 0  # nosec B101
    return capsys.readouterr().out


@pytest.fixture
def fixture_session(monkeypatch):
    meta = session_store._load_session_meta(FIXTURE / "session.json")
    assert meta is not None  # nosec B101
    monkeypatch.setattr(cli, "_resolve", lambda selector: meta)
    return meta


@pytest.mark.unit
class TestMachineReadableFlag:
    def test_metrics_and_validate_use_format_not_json(self, fixture_session, capsys):
        for command in ("metrics", "validate"):
            with pytest.raises(SystemExit) as exc:
                cli.main([command, "x", "--json"])
            assert exc.value.code == 2  # nosec B101  # unknown option
            capsys.readouterr()

    def test_metrics_format_json_prints_one_json_document(self, fixture_session, capsys):
        assert cli.main(["metrics", "x", "--format", "json"]) == 0  # nosec B101
        assert json.loads(capsys.readouterr().out)["session_id"]  # nosec B101

    def test_validate_format_json_reports_ok(self, fixture_session, capsys):
        assert cli.main(["validate", "x", "--format", "json"]) == 0  # nosec B101
        assert json.loads(capsys.readouterr().out)["ok"] is True  # nosec B101

    def test_format_choices_differ_by_command(self, capsys):
        for command, bad in (("metrics", "csv"), ("validate", "csv"), ("list", "xml")):
            with pytest.raises(SystemExit) as exc:
                cli.main([command, "x", "--format", bad] if command != "list" else [command, "--format", bad])
            assert exc.value.code == 2  # nosec B101
            capsys.readouterr()


@pytest.mark.unit
class TestDocumentedFieldsExist:
    def test_every_metrics_json_key_is_named_in_the_help(self, fixture_session, capsys):
        cli.main(["metrics", "x", "--format", "json"])
        keys = json.loads(capsys.readouterr().out).keys()
        text = _help(capsys, "metrics")
        missing = [k for k in keys if k not in text]
        assert missing == []  # nosec B101

    def test_every_validate_json_key_is_named_in_the_help(self, fixture_session, capsys):
        cli.main(["validate", "x", "--format", "json"])
        keys = json.loads(capsys.readouterr().out).keys()
        text = _help(capsys, "validate")
        assert [k for k in keys if k not in text] == []  # nosec B101

    def test_every_nested_json_field_of_context_and_model_switches_is_named_in_the_help(self, monkeypatch, capsys):
        from conversation_analysis.extract import metrics as metrics_module
        from conversation_analysis.transcript import Record, Transcript

        start = Record(
            "s1", 0, "session_start", "session_start",
            payload={
                "agentType": "vibe",
                "content": "<memories>m</memories>",
                "steeringDocuments": [{"displayName": "d", "scope": "global", "id": "file:///d", "content": "c"}],
            },
        )  # fmt: skip
        route = Record(
            "r1", 1, "model_route", "model_route",
            payload={"fromModel": "a", "toModel": "b", "reason": "classifier", "handoffMode": "compacted"},
        )  # fmt: skip
        sm = metrics_module.extract_metrics_from_transcript(
            Transcript(session_id="s", records=[start, route], sub_executions=[], turns=[])
        )
        monkeypatch.setattr(metrics_module, "extract_metrics", lambda *a, **k: sm)
        meta = session_store._load_session_meta(FIXTURE / "session.json")
        monkeypatch.setattr(cli, "_resolve", lambda selector: meta)
        cli.main(["metrics", "x", "--format", "json"])
        doc = json.loads(capsys.readouterr().out)
        ctx = doc["context_at_start"][0]
        names = [
            *ctx.keys(),
            *ctx["prompt_sections"][0].keys(),
            *ctx["steering"][0].keys(),
            *doc["model_switches"][0].keys(),
        ]
        text = _help(capsys, "metrics")
        assert [n for n in names if n not in text] == []  # nosec B101

    def test_every_ranking_row_field_is_named_in_the_list_help(self, capsys):
        text = _help(capsys, "list")
        assert [f for f in ranking.ROW_FIELDS if f not in text] == []  # nosec B101

    def test_every_documented_sort_and_group_choice_is_in_the_help(self, capsys):
        text = _help(capsys, "list")
        for choice in (*ranking.SORT_CHOICES, *ranking.GROUP_BY_CHOICES):
            assert choice in text  # nosec B101


@pytest.mark.unit
class TestTopLevelHelp:
    def test_each_command_is_listed_once(self, capsys):
        text = _help(capsys)
        for command in ("list", "repo", "transcript", "metrics", "validate", "dump", "extract"):
            # argparse's command list is the only place a command is introduced
            # with its one-line summary.
            assert text.count(f"\n    {command} ") == 1, command  # nosec B101

    def test_intro_sentence_is_not_repeated(self, capsys):
        text = _help(capsys)
        assert text.count("Conversation analysis") == 1  # nosec B101

    def test_explains_terms_output_streams_and_exit_codes(self, capsys):
        text = _help(capsys)
        for needle in ("TERMS", "workflow step", "OUTPUT AND EXIT CODES", "stdout", "stderr", "Exit status"):
            assert needle in text, needle  # nosec B101


@pytest.mark.unit
class TestDocumentedExitCodes:
    def test_invalid_time_value_exits_2(self, capsys):
        assert cli._cmd_list(since="not-a-time") == 2  # nosec B101

    def test_ambiguous_selector_exits_1(self, monkeypatch, capsys):
        def metas(*_a, **_k):
            m = session_store._load_session_meta(FIXTURE / "session.json")
            return [m, m]

        monkeypatch.setattr(session_store, "list_all_sessions", metas)
        title_start = session_store._load_session_meta(FIXTURE / "session.json").title[:3]
        with pytest.raises(SystemExit) as exc:
            cli._resolve(title_start)
        # SystemExit with a message string exits with status 1.
        assert isinstance(exc.value.code, str)  # nosec B101
        assert "multiple" in exc.value.code  # nosec B101
