# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# SPDX-License-Identifier: MIT-0
"""Tests that command output goes to a single stream (stdout).

Headers, tables, and legends are all stdout. ``--format json`` output is the JSON
document only, so it stays parseable. Only error/warning diagnostics use stderr.
"""
import json
from pathlib import Path

import pytest

from conversation_analysis import cli, session_store

FIXTURE = Path(__file__).parent / "fixtures" / "sample-session"


@pytest.fixture
def fixture_session(monkeypatch):
    meta = session_store._load_session_meta(FIXTURE / "session.json")
    assert meta is not None  # nosec B101
    monkeypatch.setattr(cli, "_resolve", lambda selector: meta)
    return meta


@pytest.mark.unit
class TestMetricsStreams:
    def test_table_output_is_all_stdout(self, fixture_session, capsys):
        assert cli._cmd_metrics("x", json_output=False) == 0  # nosec B101
        captured = capsys.readouterr()
        assert captured.err == ""  # nosec B101
        assert f"Session: {fixture_session.session_id}" in captured.out  # nosec B101
        assert "Columns:" in captured.out  # nosec B101  # legend is on stdout

    def test_json_output_is_only_the_json_document(self, fixture_session, capsys):
        assert cli._cmd_metrics("x", json_output=True) == 0  # nosec B101
        captured = capsys.readouterr()
        assert captured.err == ""  # nosec B101
        data = json.loads(captured.out)  # whole stdout must parse
        assert data["session_id"] == fixture_session.session_id  # nosec B101
        assert "model_switches" in data  # nosec B101
        assert "context_at_start" in data  # nosec B101

    def test_json_output_has_no_human_header(self, fixture_session, capsys):
        cli._cmd_metrics("x", json_output=True)
        assert "Session:" not in capsys.readouterr().out.split("{", 1)[0]  # nosec B101


@pytest.mark.unit
class TestErrorsStayOnStderr:
    def test_invalid_time_spec_reports_error_on_stderr(self, capsys):
        assert cli._cmd_list(since="not-a-time") == 2  # nosec B101
        captured = capsys.readouterr()
        assert "Error:" in captured.err  # nosec B101
        assert "Error:" not in captured.out  # nosec B101
