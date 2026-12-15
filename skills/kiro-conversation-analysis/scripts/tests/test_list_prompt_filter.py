# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# SPDX-License-Identifier: MIT-0

"""Tests for `first_user_prompt` and the `list --prompt` / `list --filter` flags.

The list-command tests build a synthetic sessions root on disk (two workspaces,
three sessions) and drive `cli._cmd_list` directly, capturing stdout — so they
exercise the real grouping, filtering, snippet rendering, and the guarantee that
the default (flagless) output is unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from conversation_analysis import cli, session_store
from conversation_analysis.session_store import (
    SessionMeta,
    first_user_prompt,
    parse_time_spec,
    sub_agent_dispatches,
    sub_execution_count,
)

FIXTURE = Path(__file__).parent / "fixtures" / "sample-session"


@pytest.mark.unit
class TestFirstUserPrompt:
    def test_reads_first_user_message_from_fixture(self):
        meta = session_store._load_session_meta(FIXTURE / "session.json")
        assert first_user_prompt(meta) == "Run the first task"  # nosec B101

    def test_missing_messages_file_returns_empty(self, tmp_path):
        meta = _meta(tmp_path, "sess_x", "T")  # dir has no messages.jsonl
        assert first_user_prompt(meta) == ""  # nosec B101

    def test_no_user_record_returns_empty(self, tmp_path):
        _write_messages(
            tmp_path,
            [{"payload": {"type": "assistant", "content": "hi"}}],
        )
        meta = _meta(tmp_path, "sess_x", "T")
        assert first_user_prompt(meta) == ""  # nosec B101

    def test_whitespace_and_newlines_collapsed(self, tmp_path):
        _write_messages(
            tmp_path,
            [{"payload": {"type": "user", "content": "line one\n\n  line   two\t"}}],
        )
        meta = _meta(tmp_path, "sess_x", "T")
        assert first_user_prompt(meta) == "line one line two"  # nosec B101

    def test_list_of_content_blocks_flattened(self, tmp_path):
        _write_messages(
            tmp_path,
            [
                {
                    "payload": {
                        "type": "user",
                        "content": [{"text": "part A "}, {"text": "part B"}],
                    }
                }
            ],
        )
        meta = _meta(tmp_path, "sess_x", "T")
        assert first_user_prompt(meta) == "part A part B"  # nosec B101

    def test_malformed_line_skipped_then_user_found(self, tmp_path):
        (tmp_path / "messages.jsonl").write_text(
            "not json\n"
            + json.dumps({"payload": {"type": "user", "content": "real prompt"}})
            + "\n",
            encoding="utf-8",
        )
        meta = _meta(tmp_path, "sess_x", "T")
        assert first_user_prompt(meta) == "real prompt"  # nosec B101

    def test_returns_first_user_not_later_ones(self, tmp_path):
        _write_messages(
            tmp_path,
            [
                {"payload": {"type": "user", "content": "first"}},
                {"payload": {"type": "user", "content": "second"}},
            ],
        )
        meta = _meta(tmp_path, "sess_x", "T")
        assert first_user_prompt(meta) == "first"  # nosec B101


@pytest.mark.unit
class TestParseTimeSpec:
    NOW = 1_000_000_000_000  # fixed epoch-ms "now" for determinism

    def test_relative_minutes(self):
        assert parse_time_spec("30m", now_ms=self.NOW) == self.NOW - 30 * 60_000  # nosec B101

    def test_relative_hours(self):
        assert parse_time_spec("2h", now_ms=self.NOW) == self.NOW - 2 * 3_600_000  # nosec B101

    def test_relative_days(self):
        assert parse_time_spec("3d", now_ms=self.NOW) == self.NOW - 3 * 86_400_000  # nosec B101

    def test_relative_weeks(self):
        assert parse_time_spec("1w", now_ms=self.NOW) == self.NOW - 604_800_000  # nosec B101

    def test_relative_is_case_insensitive_and_tolerates_spaces(self):
        assert parse_time_spec(" 2H ", now_ms=self.NOW) == self.NOW - 2 * 3_600_000  # nosec B101

    def test_absolute_date_local(self):
        # A naive date is interpreted as local midnight → epoch ms round-trips.
        from datetime import datetime

        expected = int(datetime(2026, 9, 13).astimezone().timestamp() * 1000)
        assert parse_time_spec("2026-09-13") == expected  # nosec B101

    def test_absolute_datetime_with_z_is_utc(self):
        # A trailing Z is honored as UTC (not reinterpreted as local time).
        from datetime import datetime, timezone

        expected = int(
            datetime(2026, 9, 13, 22, 0, tzinfo=timezone.utc).timestamp() * 1000
        )
        assert parse_time_spec("2026-09-13T22:00:00Z") == expected  # nosec B101

    def test_bare_number_rejected(self):
        with pytest.raises(ValueError):
            parse_time_spec("45")

    def test_unknown_unit_rejected(self):
        with pytest.raises(ValueError):
            parse_time_spec("3y")

    def test_empty_rejected(self):
        with pytest.raises(ValueError):
            parse_time_spec("")


@pytest.mark.unit
class TestListCommand:
    """Drive cli._cmd_list against a synthetic on-disk store, capturing stdout."""

    def _store_root(self, tmp_path: Path):
        """Build <root>/<wsHash>/<sessionId>/ dirs for three sessions.

        ws-a: two sessions (one useful title, one 'New Session' with a telling
              prompt); ws-b: one session. Returns the patched SESSIONS_ROOT.
        """
        root = tmp_path / "sessions"
        # Distinct lastModifiedAt so sort/time-bound tests are deterministic:
        # aaaa (Sep 2) < bbbb (Sep 5) < cccc (Sep 9). createdAt is intentionally
        # NOT in this order, so tests prove the sort keys on last-modified.
        specs = [
            ("wsA", "sess_aaaa1111", "/ws/alpha", "Fix the deploy pipeline",
             "The deploy keeps failing on CodeBuild", "2026-09-02T10:00:00Z"),
            ("wsA", "sess_bbbb2222", "/ws/alpha", "New Session",
             "Please restructure the monorepo into feature folders",
             "2026-09-05T10:00:00Z"),
            ("wsB", "sess_cccc3333", "/ws/beta", "Explain LSP",
             "What is the language server protocol", "2026-09-09T10:00:00Z"),
        ]
        for ws_hash, sid, ws_path, title, prompt, modified in specs:
            sdir = root / ws_hash / sid
            sdir.mkdir(parents=True)
            (sdir / "session.json").write_text(
                json.dumps(
                    {
                        "id": sid,
                        "title": title,
                        "agentMode": "vibe",
                        "workspacePaths": [ws_path],
                        "createdAt": "2026-09-01T10:00:00Z",
                        "lastModifiedAt": modified,
                        "dataModelVersion": 1,
                    }
                ),
                encoding="utf-8",
            )
            (sdir / "messages.jsonl").write_text(
                json.dumps({"payload": {"type": "user", "content": prompt}}) + "\n",
                encoding="utf-8",
            )
        return root

    def test_default_output_unchanged_no_snippet_lines(
        self, tmp_path, monkeypatch, capsys
    ):
        root = self._store_root(tmp_path)
        monkeypatch.setattr(session_store, "SESSIONS_ROOT", root)
        assert cli._cmd_list() == 0  # nosec B101
        out = capsys.readouterr().out
        # Three session rows, workspace headers, and NO snippet lines.
        assert "aaaa1111" in out and "bbbb2222" in out and "cccc3333" in out  # nosec B101
        assert "/ws/alpha" in out and "/ws/beta" in out  # nosec B101
        assert "↳" not in out  # nosec B101
        # Row format is exactly the original "  <sid>  <ts>  [mode]  <title>".
        assert "] " in out  # nosec B101  # mode bracket present

    def test_prompt_flag_adds_indented_snippet(self, tmp_path, monkeypatch, capsys):
        root = self._store_root(tmp_path)
        monkeypatch.setattr(session_store, "SESSIONS_ROOT", root)
        assert cli._cmd_list(prompt_chars=120) == 0  # nosec B101
        out = capsys.readouterr().out
        assert "↳ Please restructure the monorepo into feature folders" in out  # nosec B101
        assert "↳ The deploy keeps failing on CodeBuild" in out  # nosec B101
        # One snippet per session row.
        assert out.count("↳") == 3  # nosec B101

    def test_prompt_truncates_to_n_chars(self, tmp_path, monkeypatch, capsys):
        root = self._store_root(tmp_path)
        monkeypatch.setattr(session_store, "SESSIONS_ROOT", root)
        assert cli._cmd_list(prompt_chars=10) == 0  # nosec B101
        out = capsys.readouterr().out
        # "Please restructure..." → first 10 chars + ellipsis
        assert "↳ Please res…" in out  # nosec B101

    def test_filter_matches_prompt_when_title_is_generic(
        self, tmp_path, monkeypatch, capsys
    ):
        root = self._store_root(tmp_path)
        monkeypatch.setattr(session_store, "SESSIONS_ROOT", root)
        # "monorepo" appears only in the 'New Session' opening prompt.
        assert cli._cmd_list(filter_substring="monorepo") == 0  # nosec B101
        out = capsys.readouterr().out
        assert "bbbb2222" in out  # nosec B101
        assert "aaaa1111" not in out and "cccc3333" not in out  # nosec B101

    def test_filter_matches_title(self, tmp_path, monkeypatch, capsys):
        root = self._store_root(tmp_path)
        monkeypatch.setattr(session_store, "SESSIONS_ROOT", root)
        assert cli._cmd_list(filter_substring="LSP") == 0  # nosec B101
        out = capsys.readouterr().out
        assert "cccc3333" in out  # nosec B101
        assert "aaaa1111" not in out and "bbbb2222" not in out  # nosec B101

    def test_filter_is_case_insensitive(self, tmp_path, monkeypatch, capsys):
        root = self._store_root(tmp_path)
        monkeypatch.setattr(session_store, "SESSIONS_ROOT", root)
        assert cli._cmd_list(filter_substring="DEPLOY") == 0  # nosec B101
        out = capsys.readouterr().out
        assert "aaaa1111" in out  # nosec B101

    def test_filter_no_match_reports_and_lists_nothing(
        self, tmp_path, monkeypatch, capsys
    ):
        root = self._store_root(tmp_path)
        monkeypatch.setattr(session_store, "SESSIONS_ROOT", root)
        assert cli._cmd_list(filter_substring="zzznope") == 0  # nosec B101
        out = capsys.readouterr().out
        assert "No sessions match filter" in out  # nosec B101
        assert "aaaa1111" not in out  # nosec B101

    def test_filter_and_prompt_combined(self, tmp_path, monkeypatch, capsys):
        root = self._store_root(tmp_path)
        monkeypatch.setattr(session_store, "SESSIONS_ROOT", root)
        assert cli._cmd_list(prompt_chars=200, filter_substring="deploy") == 0  # nosec B101
        out = capsys.readouterr().out
        assert "aaaa1111" in out  # nosec B101
        assert "↳ The deploy keeps failing on CodeBuild" in out  # nosec B101
        assert out.count("↳") == 1  # nosec B101  # only the matched session

    def test_sorted_by_last_modified_oldest_first(
        self, tmp_path, monkeypatch, capsys
    ):
        root = self._store_root(tmp_path)
        monkeypatch.setattr(session_store, "SESSIONS_ROOT", root)
        assert cli._cmd_list() == 0  # nosec B101
        out = capsys.readouterr().out
        # last-modified order: aaaa (Sep2) < bbbb (Sep5) < cccc (Sep9).
        pos_a = out.index("aaaa1111")
        pos_b = out.index("bbbb2222")
        pos_c = out.index("cccc3333")
        assert pos_a < pos_b < pos_c  # nosec B101
        # The printed timestamp is last-modified, not createdAt (Sep 1).
        assert "2026-09-02" in out and "2026-09-05" in out and "2026-09-09" in out  # nosec B101
        assert "2026-09-01" not in out  # nosec B101

    def test_since_absolute_lower_bound(self, tmp_path, monkeypatch, capsys):
        root = self._store_root(tmp_path)
        monkeypatch.setattr(session_store, "SESSIONS_ROOT", root)
        # Only sessions last-modified on/after Sep 4 → bbbb (Sep5), cccc (Sep9).
        assert cli._cmd_list(since="2026-09-04") == 0  # nosec B101
        out = capsys.readouterr().out
        assert "aaaa1111" not in out  # nosec B101
        assert "bbbb2222" in out and "cccc3333" in out  # nosec B101

    def test_until_absolute_upper_bound(self, tmp_path, monkeypatch, capsys):
        root = self._store_root(tmp_path)
        monkeypatch.setattr(session_store, "SESSIONS_ROOT", root)
        # On/before Sep 6 → aaaa (Sep2), bbbb (Sep5).
        assert cli._cmd_list(until="2026-09-06") == 0  # nosec B101
        out = capsys.readouterr().out
        assert "aaaa1111" in out and "bbbb2222" in out  # nosec B101
        assert "cccc3333" not in out  # nosec B101

    def test_since_until_range(self, tmp_path, monkeypatch, capsys):
        root = self._store_root(tmp_path)
        monkeypatch.setattr(session_store, "SESSIONS_ROOT", root)
        assert cli._cmd_list(since="2026-09-04", until="2026-09-06") == 0  # nosec B101
        out = capsys.readouterr().out
        assert "bbbb2222" in out  # nosec B101
        assert "aaaa1111" not in out and "cccc3333" not in out  # nosec B101

    def test_since_relative_duration(self, tmp_path, monkeypatch, capsys):
        root = self._store_root(tmp_path)
        monkeypatch.setattr(session_store, "SESSIONS_ROOT", root)
        # Pin "now" so the relative window is deterministic. Sessions are
        # modified Sep 2 / Sep 5 / Sep 9. With now = Sep 10, "--since 3d" sets a
        # lower bound of Sep 7, so only cccc (Sep 9) qualifies.
        real_parse = session_store.parse_time_spec
        fixed_now = real_parse("2026-09-10T00:00:00Z")
        monkeypatch.setattr(
            session_store,
            "parse_time_spec",
            lambda spec, now_ms=fixed_now: real_parse(spec, now_ms=now_ms),
        )
        assert cli._cmd_list(since="3d") == 0  # nosec B101
        out = capsys.readouterr().out
        assert "cccc3333" in out  # nosec B101
        assert "aaaa1111" not in out and "bbbb2222" not in out  # nosec B101

    def test_since_no_match_reports(self, tmp_path, monkeypatch, capsys):
        root = self._store_root(tmp_path)
        monkeypatch.setattr(session_store, "SESSIONS_ROOT", root)
        assert cli._cmd_list(since="2026-12-01") == 0  # nosec B101
        out = capsys.readouterr().out
        assert "No sessions last modified since" in out  # nosec B101
        assert "aaaa1111" not in out  # nosec B101

    def test_bad_time_spec_returns_error_code(self, tmp_path, monkeypatch, capsys):
        root = self._store_root(tmp_path)
        monkeypatch.setattr(session_store, "SESSIONS_ROOT", root)
        assert cli._cmd_list(since="not-a-time") == 2  # nosec B101
        err = capsys.readouterr().err
        assert "unrecognized time spec" in err  # nosec B101

    def test_workspace_scopes_listing(self, tmp_path, monkeypatch, capsys):
        root = self._store_root(tmp_path)
        monkeypatch.setattr(session_store, "SESSIONS_ROOT", root)
        # wsA sessions live under /ws/alpha; wsB under /ws/beta.
        assert cli._cmd_list(workspace_substring="alpha") == 0  # nosec B101
        out = capsys.readouterr().out
        assert "aaaa1111" in out and "bbbb2222" in out  # nosec B101
        assert "cccc3333" not in out  # nosec B101
        assert "/ws/beta" not in out  # nosec B101

    def test_workspace_is_case_insensitive(self, tmp_path, monkeypatch, capsys):
        root = self._store_root(tmp_path)
        monkeypatch.setattr(session_store, "SESSIONS_ROOT", root)
        assert cli._cmd_list(workspace_substring="BETA") == 0  # nosec B101
        out = capsys.readouterr().out
        assert "cccc3333" in out  # nosec B101
        assert "aaaa1111" not in out  # nosec B101

    def test_workspace_no_match_reports(self, tmp_path, monkeypatch, capsys):
        root = self._store_root(tmp_path)
        monkeypatch.setattr(session_store, "SESSIONS_ROOT", root)
        assert cli._cmd_list(workspace_substring="gamma") == 0  # nosec B101
        out = capsys.readouterr().out
        assert "No sessions in a workspace matching" in out  # nosec B101
        assert "aaaa1111" not in out  # nosec B101

    def test_workspace_and_filter_combined(self, tmp_path, monkeypatch, capsys):
        root = self._store_root(tmp_path)
        monkeypatch.setattr(session_store, "SESSIONS_ROOT", root)
        # 'deploy' is in aaaa1111's title AND it's in the alpha workspace.
        assert (  # nosec B101
            cli._cmd_list(workspace_substring="alpha", filter_substring="deploy") == 0
        )
        out = capsys.readouterr().out
        assert "aaaa1111" in out  # nosec B101
        assert "bbbb2222" not in out and "cccc3333" not in out  # nosec B101

    def test_workspace_and_filter_no_overlap_lists_nothing(
        self, tmp_path, monkeypatch, capsys
    ):
        root = self._store_root(tmp_path)
        monkeypatch.setattr(session_store, "SESSIONS_ROOT", root)
        # 'LSP' matches cccc3333 (beta), but we scope to alpha → filter empties.
        assert cli._cmd_list(workspace_substring="alpha", filter_substring="LSP") == 0  # nosec B101
        out = capsys.readouterr().out
        assert "No sessions match filter" in out  # nosec B101
        assert "cccc3333" not in out  # nosec B101


@pytest.mark.unit
class TestSubAgentHelpers:
    def test_count_from_fixture(self):
        meta = session_store._load_session_meta(FIXTURE / "session.json")
        # Fixture has sub-executions/{sub-good,sub-bad}.jsonl
        assert sub_execution_count(meta) == 2  # nosec B101

    def test_count_zero_when_no_dir(self, tmp_path):
        meta = _meta(tmp_path, "sess_x", "T")
        assert sub_execution_count(meta) == 0  # nosec B101

    def test_dispatches_from_fixture(self):
        meta = session_store._load_session_meta(FIXTURE / "session.json")
        ds = sub_agent_dispatches(meta)
        assert [d.sub_session_id for d in ds] == ["sub-good", "sub-bad"]  # nosec B101
        assert ds[0].sub_agent_name == "spec-task-execution"  # nosec B101
        assert ds[0].prompt == "Task 1.1: Do the good thing"  # nosec B101
        assert ds[1].prompt == "Task 1.2: Do the risky thing"  # nosec B101

    def test_dispatches_empty_when_no_subagents(self, tmp_path):
        _write_messages(
            tmp_path,
            [{"payload": {"type": "user", "content": "just a chat"}}],
        )
        meta = _meta(tmp_path, "sess_x", "T")
        assert sub_agent_dispatches(meta) == []  # nosec B101

    def test_dispatch_prompt_whitespace_collapsed(self, tmp_path):
        _write_messages(
            tmp_path,
            [
                {
                    "payload": {
                        "type": "sub_agent_start",
                        "subSessionId": "s1",
                        "subAgentName": "worker",
                        "prompt": "do   this\nand\tthat",
                    }
                }
            ],
        )
        meta = _meta(tmp_path, "sess_x", "T")
        ds = sub_agent_dispatches(meta)
        assert ds[0].prompt == "do this and that"  # nosec B101


@pytest.mark.unit
class TestListSubAgents:
    """`list` sub-agent count marker + --subagent-prompts, against a store with
    a session that dispatches sub-agents (built from the checked-in fixture)."""

    def _store_root_with_subagents(self, tmp_path: Path) -> Path:
        import shutil

        root = tmp_path / "sessions"
        # A plain session (no sub-agents).
        plain = root / "wsA" / "sess_plain000"
        plain.mkdir(parents=True)
        (plain / "session.json").write_text(
            json.dumps(
                {
                    "id": "sess_plain000",
                    "title": "Plain chat",
                    "agentMode": "vibe",
                    "workspacePaths": ["/ws/a"],
                    "createdAt": "2026-09-01T10:00:00Z",
                    "dataModelVersion": 1,
                }
            ),
            encoding="utf-8",
        )
        (plain / "messages.jsonl").write_text(
            json.dumps({"payload": {"type": "user", "content": "hello"}}) + "\n",
            encoding="utf-8",
        )
        # A session WITH sub-agents: copy the fixture (has 2 sub-executions +
        # sub_agent_start records), created later so it sorts after 'plain'.
        withsub = root / "wsA" / "sess_withsub01"
        shutil.copytree(FIXTURE, withsub)
        sj = json.loads((withsub / "session.json").read_text())
        sj["id"] = "sess_withsub01"
        sj["title"] = "Has sub-agents"
        sj["workspacePaths"] = ["/ws/a"]
        sj["createdAt"] = "2026-09-02T10:00:00Z"
        (withsub / "session.json").write_text(json.dumps(sj), encoding="utf-8")
        return root

    def test_count_marker_shown_only_when_present(
        self, tmp_path, monkeypatch, capsys
    ):
        root = self._store_root_with_subagents(tmp_path)
        monkeypatch.setattr(session_store, "SESSIONS_ROOT", root)
        assert cli._cmd_list() == 0  # nosec B101
        lines = capsys.readouterr().out.splitlines()
        plain_row = next(ln for ln in lines if "plain000" in ln)
        sub_row = next(ln for ln in lines if "withsub0" in ln)
        assert "sub-agent" not in plain_row  # nosec B101  # no marker for a plain session
        assert "· 2 sub-agents" in sub_row  # nosec B101  # pluralized marker

    def test_subagent_prompts_flag_lists_dispatches(
        self, tmp_path, monkeypatch, capsys
    ):
        root = self._store_root_with_subagents(tmp_path)
        monkeypatch.setattr(session_store, "SESSIONS_ROOT", root)
        assert cli._cmd_list(subagent_prompt_chars=120) == 0  # nosec B101
        out = capsys.readouterr().out
        assert "⤷ [spec-task-execution] Task 1.1: Do the good thing" in out  # nosec B101
        assert "⤷ [spec-task-execution] Task 1.2: Do the risky thing" in out  # nosec B101
        # Plain session contributes no dispatch lines.
        assert out.count("⤷") == 2  # nosec B101

    def test_subagent_prompts_truncate(self, tmp_path, monkeypatch, capsys):
        root = self._store_root_with_subagents(tmp_path)
        monkeypatch.setattr(session_store, "SESSIONS_ROOT", root)
        assert cli._cmd_list(subagent_prompt_chars=8) == 0  # nosec B101
        out = capsys.readouterr().out
        # "Task 1.1: Do the good thing" → first 8 chars + ellipsis
        assert "⤷ [spec-task-execution] Task 1.1…" in out  # nosec B101

    def test_default_still_has_no_dispatch_lines(
        self, tmp_path, monkeypatch, capsys
    ):
        root = self._store_root_with_subagents(tmp_path)
        monkeypatch.setattr(session_store, "SESSIONS_ROOT", root)
        assert cli._cmd_list() == 0  # nosec B101
        out = capsys.readouterr().out
        assert "⤷" not in out  # nosec B101  # dispatch lines only with the flag


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def _meta(session_dir: Path, session_id: str, title: str) -> SessionMeta:
    return SessionMeta(
        session_id=session_id,
        title=title,
        agent_mode="vibe",
        workspace="/ws",
        created_at_ms=0,
        last_modified_ms=0,
        model_id="",
        status="",
        description="",
        schema_version="",
        data_model_version=1,
        session_dir=session_dir,
        workspace_hash="ws",
    )


def _write_messages(session_dir: Path, records: list[dict]) -> None:
    lines = [json.dumps(r) for r in records]
    (session_dir / "messages.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
