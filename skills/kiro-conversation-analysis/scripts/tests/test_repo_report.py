# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# SPDX-License-Identifier: MIT-0
"""Tests for the `repo` report: Kiro credits against one repository's commits.

Covers reading commits (types, distinct changes, lines without lock files and
projen-generated files), linking commits to sessions (direct and by time),
splitting a conversation's credits over its commits by lines, which sessions
belong to the project, and the CLI contract (formats, help, exit codes).
Git runs for real in a temporary repository; sessions are small synthetic
session directories in the on-disk format the reader consumes.
"""
import json
import os
import subprocess  # nosec B404
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from conversation_analysis import cli, repo_report, session_store
from conversation_analysis.repo_report import NO_COMMIT, NOT_CONVENTIONAL, Change

T0 = 1_790_000_000  # epoch seconds, a fixed point in time
EMAIL = "dev@example.com"


# ---------------------------------------------------------------------------
# Fixtures: a real git repository and synthetic sessions
# ---------------------------------------------------------------------------


def _run_git(repo: Path, *args: str, at: int | None = None) -> str:
    env = {**os.environ, "GIT_CONFIG_NOSYSTEM": "1", "HOME": str(repo.parent)}
    if at is not None:
        env["GIT_AUTHOR_DATE"] = env["GIT_COMMITTER_DATE"] = f"@{at} +0000"
    done = subprocess.run(  # nosec B603 B607
        ["git", "-C", str(repo), *args], capture_output=True, text=True, env=env, check=True
    )
    return done.stdout.strip()


@pytest.fixture
def git_repo(tmp_path):
    """An empty repository with a configured author, and a commit helper."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _run_git(repo, "init", "-q", "-b", "main")
    _run_git(repo, "config", "user.email", EMAIL)
    _run_git(repo, "config", "user.name", "Dev")
    _run_git(repo, "config", "commit.gpgsign", "false")

    def commit(subject: str, files: dict[str, str], at: int, *extra: str) -> str:
        for rel, text in files.items():
            path = repo / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
            _run_git(repo, "add", rel)
        _run_git(repo, "commit", "-q", *extra, "-m", subject, at=at)
        return _run_git(repo, "rev-parse", "HEAD")

    return repo, commit


def _lines(n: int) -> str:
    return "".join(f"line {i}\n" for i in range(n))


@pytest.fixture
def store(tmp_path):
    """Write synthetic sessions; returns (make_session, metas())."""
    root = tmp_path / "sessions" / "wshash"
    root.mkdir(parents=True)

    def make_session(sid, paths, records, *, root_id=None, created=T0 * 1000):
        d = root / sid
        d.mkdir()
        meta = {
            "schemaVersion": "1.0.0", "dataModelVersion": 1, "id": sid, "title": sid,
            "agentMode": "vibe", "workspacePaths": [str(p) for p in paths],
            "createdAt": created, "lastModifiedAt": created + 3_600_000, "modelId": "auto",
        }  # fmt: skip
        if root_id:
            meta["rootConversationId"] = root_id
        (d / "session.json").write_text(json.dumps(meta))
        with (d / "messages.jsonl").open("w") as fh:
            for i, (ts, payload) in enumerate(records):
                fh.write(json.dumps({"id": f"{sid}-{i}", "timestamp": ts, "payload": payload}) + "\n")

    def metas():
        return [session_store._load_session_meta(p) for p in sorted(root.glob("*/session.json"))]

    return make_session, metas


def user(ts):
    return ts, {"type": "user", "content": "do the thing", "executionId": "e"}


def run(end_ts, elapsed_ms, credits):
    return end_ts, {
        "type": "usage_summary", "promptTurnSummaries": [{"usage": credits}],
        "elapsedTime": elapsed_ms, "status": "success", "executionId": "e",
    }  # fmt: skip


def shell(ts, call_id, command, output):
    return [
        (ts, {"type": "tool_call", "toolCallId": call_id, "toolName": "execute_bash",
              "args": {"command": command}, "status": "completed", "executionId": "e"}),
        (ts, {"type": "tool_result", "toolCallId": call_id, "content": output,
              "success": True, "executionId": "e"}),
    ]  # fmt: skip


def ms(seconds: int) -> int:
    return seconds * 1000


# ---------------------------------------------------------------------------
# Commits
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestCommitParsing:
    @pytest.mark.parametrize(
        "subject, expected",
        [
            ("feat: add a thing", "feat"),
            ("fix(api): handle empty body", "fix"),
            ("refactor(core,api)!: rename the client", "refactor"),
            ("Initial import", NOT_CONVENTIONAL),
            ("docs+workflow: plan", NOT_CONVENTIONAL),
            ("feat:no space", NOT_CONVENTIONAL),
        ],
    )
    def test_commit_type(self, subject, expected):
        assert repo_report.commit_type(subject) == expected  # nosec B101

    @pytest.mark.parametrize(
        "raw, expected",
        [
            ("src/a.py", "src/a.py"),
            ("old.txt => new.txt", "new.txt"),
            ("pkg/{old => new}/a.py", "pkg/new/a.py"),
            ("pkg/{ => sub}/a.py", "pkg/sub/a.py"),
        ],
    )
    def test_numstat_path_resolves_renames(self, raw, expected):
        assert repo_report.numstat_path(raw) == expected  # nosec B101

    def test_parse_log_skips_lock_files_generated_files_and_binaries(self):
        log = (
            "\x1eabc123\t1790000000\tchore: bump deps\n\n"
            "10\t2\tsrc/a.py\n"
            "900\t800\tpnpm-lock.yaml\n"
            "50\t0\tpackages/x/uv.lock\n"
            "30\t30\tpackage.json\n"
            "-\t-\tlogo.png\n"
        )
        [change] = repo_report.parse_log(log, generated={"package.json"})
        assert change.lines == 12  # nosec B101
        assert change.type == "chore"  # nosec B101

    def test_copies_with_same_author_time_and_subject_count_once(self):
        log = (
            "\x1eaaa\t1790000000\tfeat: x\n\n1\t0\ta\n"
            "\x1ebbb\t1790000000\tfeat: x\n\n1\t0\ta\n"
            "\x1eccc\t1790000100\tfeat: x\n\n1\t0\ta\n"
        )
        changes = repo_report.parse_log(log, generated=set())
        assert len(changes) == 2  # nosec B101
        assert sorted(len(c.hashes) for c in changes) == [1, 2]  # nosec B101


@pytest.mark.unit
class TestReadingCommits:
    def test_reads_distinct_changes_with_counted_lines(self, git_repo):
        repo, commit = git_repo
        commit("feat: add module", {"src/a.py": _lines(10), "pnpm-lock.yaml": _lines(500)}, T0)
        commit("chore: projen", {".projen/files.json": json.dumps({"files": ["package.json"]}),
                                 "package.json": _lines(40)}, T0 + 60)  # fmt: skip

        changes = repo_report.read_changes(repo, EMAIL, ms(T0 - 1))

        by_type = {c.type: c for c in changes}
        assert set(by_type) == {"feat", "chore"}  # nosec B101
        assert by_type["feat"].lines == 10  # nosec B101  # lock file not counted
        # files.json itself is listed by projen, so neither file counts.
        assert by_type["chore"].lines == 1  # nosec B101  # .projen/files.json is not self-listed

    def test_cherry_pick_onto_another_branch_counts_once(self, git_repo):
        repo, commit = git_repo
        commit("chore: init", {"README.md": "x\n"}, T0)
        _run_git(repo, "checkout", "-q", "-b", "side")
        sha = commit("fix: on side", {"b.py": _lines(3)}, T0 + 60)
        _run_git(repo, "checkout", "-q", "main")
        _run_git(repo, "cherry-pick", sha, at=T0 + 120)

        changes = repo_report.read_changes(repo, EMAIL, ms(T0 - 1))

        fixes = [c for c in changes if c.type == "fix"]
        assert len(fixes) == 1  # nosec B101
        assert len(fixes[0].hashes) == 2  # nosec B101

    def test_since_and_author_filter(self, git_repo):
        repo, commit = git_repo
        commit("feat: old", {"a": "1\n"}, T0 - 86_400 * 30)
        commit("feat: new", {"b": "1\n"}, T0)
        _run_git(repo, "config", "user.email", "someone@example.com")
        commit("feat: theirs", {"c": "1\n"}, T0 + 60)

        changes = repo_report.read_changes(repo, EMAIL, ms(T0 - 1))

        assert [c.subject for c in changes] == ["feat: new"]  # nosec B101

    def test_not_a_repository_raises(self, tmp_path):
        with pytest.raises(repo_report.RepoError):
            repo_report.repo_root(tmp_path)


# ---------------------------------------------------------------------------
# Linking
# ---------------------------------------------------------------------------


def _scan(store, sid, records, paths=("/r",)):
    make, metas = store
    make(sid, paths, records)
    meta = next(m for m in metas() if m.session_id == sid)
    return repo_report.scan_session(meta)


def _change(subject, at_s, *hashes, lines=1):
    return Change(ms(at_s), subject, repo_report.commit_type(subject), lines, list(hashes))


@pytest.mark.unit
class TestLinking:
    def test_direct_link_by_printed_hash(self, store):
        change = _change("feat: x", T0, "abcdef1234567890")
        scan = _scan(store, "s1", [
            user(ms(T0 - 60)),
            *shell(ms(T0), "c1", 'git commit -m "feat: x"', "[main abcdef1] feat: x\n 1 file changed"),
            run(ms(T0 + 10), 70_000, 2.0),
        ])  # fmt: skip

        repo_report.link_changes([change], [scan])

        assert (change.session_id, change.link) == ("s1", "direct")  # nosec B101

    def test_direct_link_by_subject_after_the_hash_was_rewritten(self, store):
        change = _change("fix: y", T0 + 300, "1111111aaaa")
        scan = _scan(store, "s1", [
            user(ms(T0 - 60)),
            *shell(ms(T0), "c1", "git commit -m 'fix: y'", "[main 9999999] fix: y"),
            run(ms(T0 + 10), 70_000, 1.0),
        ])  # fmt: skip

        repo_report.link_changes([change], [scan])

        assert change.link == "direct"  # nosec B101

    def test_time_link_when_the_commit_output_was_hidden(self, store):
        change = _change("docs: z", T0 + 30, "2222222bbbb")
        scan = _scan(store, "s1", [
            user(ms(T0 - 600)),
            *shell(ms(T0 + 29), "c1", "cd /r\ngit add -A\ngit commit -q -F msg.txt", ""),
            run(ms(T0 + 60), 660_000, 3.0),
        ])  # fmt: skip

        repo_report.link_changes([change], [scan])

        assert (change.session_id, change.link) == ("s1", "time")  # nosec B101

    @pytest.mark.parametrize(
        "command",
        [
            'G="git -C /r/.worktrees/w"; $G add a.py && $G commit -q -F msg.txt',
            'G="git -C /r"; "${G}" commit -qm "docs: z"',
            "bash -c 'git commit -F msg.txt; echo rc=$?'",
        ],
    )
    def test_time_link_when_git_is_kept_in_a_shell_variable(self, store, command):
        change = _change("docs: z", T0 + 30, "3333333cccc")
        scan = _scan(store, "s1", [
            user(ms(T0 - 600)),
            *shell(ms(T0 + 29), "c1", command, "exit=0"),
            run(ms(T0 + 60), 660_000, 3.0),
        ])  # fmt: skip

        repo_report.link_changes([change], [scan])

        assert change.link == "time"  # nosec B101

    @pytest.mark.parametrize(
        "command",
        [
            "git log --oneline -1 # commit check",
            "git show HEAD --stat  # last commit",
            "echo commit; grep commit notes.md",
            'git commit --dry-run -m "x"; echo "$MSG" commit',
        ],
    )
    def test_only_commit_commands_count(self, command):
        hit = repo_report._REAL_COMMIT.search(command)
        assert (hit is not None) == command.startswith("git commit")  # nosec B101

    def test_no_link_inside_a_run_without_a_commit_command(self, store):
        change = _change("docs: z", T0 + 30, "2222222bbbb")
        scan = _scan(store, "s1", [
            user(ms(T0 - 600)),
            *shell(ms(T0 + 29), "c1", "git log --oneline -1 # commit check", "2222222 docs: z"),
            run(ms(T0 + 60), 660_000, 3.0),
        ])  # fmt: skip

        repo_report.link_changes([change], [scan])

        assert change.link is None  # nosec B101

    def test_time_link_inside_a_run_that_has_no_usage_record(self, store):
        # Kiro sometimes closes a run with turn_end but writes no usage_summary.
        change = _change("feat: w", T0 + 30, "4444444dddd")
        scan = _scan(store, "s1", [
            (ms(T0 - 600), {"type": "turn_start", "executionId": "x1"}),
            *shell(ms(T0 + 29), "c1", "git commit -q -m 'feat: w'", ""),
            (ms(T0 + 60), {"type": "turn_end", "executionId": "x1", "stopReason": "end_turn"}),
        ])  # fmt: skip

        repo_report.link_changes([change], [scan])

        assert (change.link, scan.credits) == ("time", 0)  # nosec B101

    def test_commit_command_outside_any_run_does_not_link_by_time(self, store):
        change = _change("docs: z", T0 + 30, "2222222bbbb")
        scan = _scan(store, "s1", [
            *shell(ms(T0 + 29), "c1", "git commit -q -m 'docs: z'", ""),
            run(ms(T0 - 1000), 10_000, 3.0),
        ])  # fmt: skip

        repo_report.link_changes([change], [scan])

        assert change.link is None  # nosec B101


# ---------------------------------------------------------------------------
# Attribution
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestAttribution:
    def test_credits_split_by_lines_with_a_one_line_minimum(self):
        changes = [
            Change(1, "feat: a", "feat", 300, ["a"], "s1", "direct"),
            Change(2, "docs: b", "docs", 0, ["b"], "s1", "direct"),
            Change(3, "fix: c", "fix", 99, ["c"], "s2", "time"),
        ]
        credits = repo_report.attribute(
            changes, {"conv1": 301.0, "conv2": 5.0, "conv3": 7.0},
            {"s1": "conv1", "s2": "conv2", "s3": "conv3"},
        )  # fmt: skip
        assert credits["feat"] == pytest.approx(300.0)  # nosec B101
        assert credits["docs"] == pytest.approx(1.0)  # nosec B101
        assert credits["fix"] == pytest.approx(5.0)  # nosec B101
        assert credits[NO_COMMIT] == pytest.approx(7.0)  # nosec B101


@pytest.mark.property
class TestAttributionProperties:
    @settings(max_examples=200, deadline=None)
    @given(
        st.dictionaries(st.sampled_from(["c1", "c2", "c3", "c4"]),
                        st.floats(min_value=0, max_value=1e4), min_size=1),
        st.lists(st.tuples(st.sampled_from(["c1", "c2", "c3", "c4", None]),
                           st.sampled_from(["feat", "fix", "docs"]),
                           st.integers(min_value=0, max_value=10_000)), max_size=20),
    )  # fmt: skip
    def test_per_type_credits_add_up_to_the_total(self, conversations, made):
        changes = [
            Change(i, f"x{i}", kind, lines, [str(i)], conv and f"s-{conv}", conv and "direct")
            for i, (conv, kind, lines) in enumerate(made)
        ]
        conversation_of = {f"s-{c}": c for c in ("c1", "c2", "c3", "c4")}
        credits = repo_report.attribute(changes, conversations, conversation_of)
        assert sum(credits.values()) == pytest.approx(sum(conversations.values()), abs=1e-6)  # nosec B101
        assert all(v >= 0 for v in credits.values())  # nosec B101


# ---------------------------------------------------------------------------
# Project: which sessions count
# ---------------------------------------------------------------------------


@pytest.fixture
def project(git_repo, store, tmp_path):
    """A repo with two commits, and sessions around it:

    s-commit   first folder = repo; makes both commits (10 and 30 lines)  4.0 cr
    s-step     workflow step of s-commit, opened on a .worktrees folder     6.0 cr
    s-chat     first folder = repo; no commit                              1.5 cr
    s-other    multi-root, first folder elsewhere, repo second; no commit  9.0 cr
    s-old      opened on the repo's old folder; no commit                  2.5 cr
    """
    repo, commit = git_repo
    make, metas = store
    feat = commit("feat: add a", {"a.py": _lines(10)}, T0 + 100)
    commit("fix: b", {"b.py": _lines(30)}, T0 + 400, "--quiet")
    elsewhere = tmp_path / "elsewhere"
    old = tmp_path / "old-name"
    make("s-commit", [repo], [
        user(ms(T0)),
        *shell(ms(T0 + 100), "c1", "git commit -m 'feat: add a'", f"[main {feat[:7]}] feat: add a"),
        *shell(ms(T0 + 399), "c2", "git add b.py && git commit -q -m 'fix: b'", ""),
        run(ms(T0 + 500), 500_000, 4.0),
    ])  # fmt: skip
    make("s-step", [repo / ".worktrees" / "w1"], [user(ms(T0 + 600)), run(ms(T0 + 700), 90_000, 6.0)],
         root_id="s-commit")  # fmt: skip
    make("s-chat", [repo], [user(ms(T0 + 800)), run(ms(T0 + 900), 90_000, 1.5)])
    make("s-other", [elsewhere, repo], [user(ms(T0 + 800)), run(ms(T0 + 900), 90_000, 9.0)])
    make("s-old", [old], [user(ms(T0 + 800)), run(ms(T0 + 900), 90_000, 2.5)])
    return repo, metas(), old


@pytest.mark.unit
class TestBuildReport:
    def test_totals_links_and_credit_split(self, project):
        repo, metas, _ = project
        report = repo_report.build_report(repo, since_ms=ms(T0 - 3600), sessions=metas)
        s = report.summary
        rows = {r["type"]: r for r in report.rows}

        assert s["credits_total"] == pytest.approx(11.5)  # nosec B101  # commit + step + chat
        assert s["sessions"] == 3  # nosec B101
        assert s["conversations"] == 2  # nosec B101
        assert s["conversations_with_commits"] == 1  # nosec B101
        assert (s["commits"], s["commits_linked_direct"], s["commits_linked_time"]) == (2, 1, 1)  # nosec B101
        assert s["activity_days"] == 1  # nosec B101
        # The conversation's 10 credits (4 own + 6 from its step) split 10:30 by lines.
        assert rows["feat"]["credits"] == pytest.approx(2.5)  # nosec B101
        assert rows["fix"]["credits"] == pytest.approx(7.5)  # nosec B101
        assert rows[NO_COMMIT]["credits"] == pytest.approx(1.5)  # nosec B101
        assert sum(r["credits"] for r in report.rows) == pytest.approx(s["credits_total"])  # nosec B101

    def test_also_path_counts_sessions_on_the_old_folder(self, project):
        repo, metas, old = project
        report = repo_report.build_report(
            repo, since_ms=ms(T0 - 3600), sessions=metas, also_paths=[old]
        )
        assert report.summary["credits_total"] == pytest.approx(14.0)  # nosec B101
        assert report.summary["also_paths"] == [str(old)]  # nosec B101

    def test_default_since_is_the_day_of_the_earliest_session(self, project):
        repo, metas, _ = project
        report = repo_report.build_report(repo, sessions=metas)
        assert report.summary["commits"] == 2  # nosec B101
        assert report.summary["since"] <= report.summary["first_day"]  # nosec B101


# ---------------------------------------------------------------------------
# Cost
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestPricing:
    @pytest.mark.parametrize(
        "credits, expected",
        [(0, 200.0), (9_999, 200.0), (10_000, 200.0), (12_500, 300.0)],
    )
    def test_power_plan_bill_charges_the_full_fee_plus_add_ons(self, credits, expected):
        assert repo_report.POWER_PLAN.bill(credits) == pytest.approx(expected)  # nosec B101

    def test_usage_is_summed_per_month_across_all_sessions(self, store):
        make, metas = store
        make("a", ["/x"], [run("2026-09-30T10:00:00", 1, 3.0), run("2026-10-01T10:00:00", 1, 2.0)])
        make("b", ["/y"], [run("2026-10-05T10:00:00", 1, 5.0)])

        usage = repo_report.usage_by_month(metas())

        assert usage == {"2026-09": pytest.approx(3.0), "2026-10": pytest.approx(7.0)}  # nosec B101


@pytest.mark.unit
class TestBuildReportWithCost:
    def test_runs_are_priced_at_the_month_bill_over_all_sessions(self, project):
        # Given: all five sessions in one month use 23 credits; the project's are 11.5.
        repo, metas, _ = project
        pricing = repo_report.Pricing(plan_fee=10.0, plan_credits=20.0, addon_price=1.0)

        # When
        report = repo_report.build_report(repo, since_ms=ms(T0 - 3600), sessions=metas, pricing=pricing)

        # Then: bill = 10 + 3 add-on credits = 13, so a credit costs 13/23.
        s, rows = report.summary, {r["type"]: r for r in report.rows}
        [month] = s["months"]
        assert (month["credits_all"], month["bill"]) == (23.0, 13.0)  # nosec B101
        assert s["cost_total"] == pytest.approx(6.5)  # nosec B101
        # The conversation's 10 credits split 10:30 by lines, as for credits.
        assert rows["feat"]["cost"] == pytest.approx(10 * 13 / 23 * 0.25, abs=0.01)  # nosec B101
        assert rows["fix"]["cost"] == pytest.approx(10 * 13 / 23 * 0.75, abs=0.01)  # nosec B101
        assert s["cost_no_commit"] == pytest.approx(1.5 * 13 / 23, abs=0.01)  # nosec B101
        assert sum(r["cost"] for r in report.rows) == pytest.approx(s["cost_total"], abs=0.02)  # nosec B101

    def test_without_pricing_the_cost_fields_are_null(self, project):
        repo, metas, _ = project
        report = repo_report.build_report(repo, since_ms=ms(T0 - 3600), sessions=metas)
        assert report.summary["pricing"] is None  # nosec B101
        assert report.summary["months"] is None  # nosec B101
        assert all(r["cost"] is None for r in report.rows)  # nosec B101


@pytest.mark.property
class TestCostProperties:
    @settings(max_examples=200, deadline=None)
    @given(
        st.floats(min_value=0, max_value=1_000), st.floats(min_value=0, max_value=50_000),
        st.floats(min_value=0, max_value=1), st.floats(min_value=0.01, max_value=100_000),
    )  # fmt: skip
    def test_a_month_bill_priced_back_over_its_credits_returns_the_bill(self, fee, allowance, addon, credits):
        pricing = repo_report.Pricing(fee, allowance, addon)
        bill, rate = repo_report.monthly_rates({"2026-10": credits}, pricing)["2026-10"]
        assert bill >= fee  # nosec B101
        assert rate * credits == pytest.approx(bill)  # nosec B101

    def test_a_month_with_no_credits_has_a_zero_rate(self):
        bill, rate = repo_report.monthly_rates({"2026-10": 0.0}, repo_report.POWER_PLAN)["2026-10"]
        assert (bill, rate) == (200.0, 0.0)  # nosec B101


# ---------------------------------------------------------------------------
# CLI contract
# ---------------------------------------------------------------------------


@pytest.fixture
def cli_project(project, monkeypatch):
    repo, metas, _ = project
    monkeypatch.setattr(session_store, "list_all_sessions", lambda *a, **k: metas)
    return repo


def _help(capsys, *argv):
    with pytest.raises(SystemExit) as exc:
        cli.main([*argv, "--help"])
    assert exc.value.code == 0  # nosec B101
    return capsys.readouterr().out


@pytest.mark.unit
class TestRepoCommand:
    def test_json_is_one_document_on_stdout(self, cli_project, capsys):
        assert cli.main(["repo", str(cli_project), "--since", "2026-01-01", "--format", "json"]) == 0  # nosec B101
        captured = capsys.readouterr()
        doc = json.loads(captured.out)
        assert captured.err == ""  # nosec B101
        assert set(doc) == {"summary", "rows"}  # nosec B101
        assert doc["summary"]["commits"] == 2  # nosec B101

    def test_csv_prints_the_rows(self, cli_project, capsys):
        assert cli.main(["repo", str(cli_project), "--since", "2026-01-01", "--format", "csv"]) == 0  # nosec B101
        header = capsys.readouterr().out.splitlines()[0]
        assert header.split(",") == list(repo_report.ROW_FIELDS)  # nosec B101

    def test_table_has_titled_sections_and_a_legend(self, cli_project, capsys):
        assert cli.main(["repo", str(cli_project), "--since", "2026-01-01"]) == 0  # nosec B101
        out = capsys.readouterr().out
        for needle in ("PROJECT TOTALS", "CREDITS BY COMMIT TYPE", "Columns:", NO_COMMIT):
            assert needle in out, needle  # nosec B101

    def test_relative_path_resolves_against_the_callers_directory(self, cli_project, monkeypatch, capsys):
        monkeypatch.setenv("CONVERSATION_ANALYSIS_CALLER_PWD", str(cli_project.parent))
        assert cli.main(["repo", cli_project.name, "--since", "2026-01-01", "--format", "json"]) == 0  # nosec B101
        assert json.loads(capsys.readouterr().out)["summary"]["repo"].endswith(cli_project.name)  # nosec B101

    def test_not_a_repository_exits_1_with_an_error_on_stderr(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setattr(session_store, "list_all_sessions", lambda *a, **k: [])
        assert cli.main(["repo", str(tmp_path)]) == 1  # nosec B101
        captured = capsys.readouterr()
        assert "Error:" in captured.err  # nosec B101
        assert captured.out == ""  # nosec B101

    def test_invalid_since_exits_2(self, cli_project, capsys):
        assert cli.main(["repo", str(cli_project), "--since", "not-a-time"]) == 2  # nosec B101
        assert "Error:" in capsys.readouterr().err  # nosec B101

    def test_every_json_field_is_named_in_the_help(self, cli_project, capsys):
        cli.main(["repo", str(cli_project), "--since", "2026-01-01", "--format", "json"])
        doc = json.loads(capsys.readouterr().out)
        names = [*doc["summary"], *doc["rows"][0]]
        text = _help(capsys, "repo")
        assert [n for n in names if n not in text] == []  # nosec B101

    def test_power_plan_adds_cost_and_every_cost_field_is_in_the_help(self, cli_project, capsys):
        assert cli.main(["repo", str(cli_project), "--since", "2026-01-01", "--power-plan", "--format", "json"]) == 0  # nosec B101
        doc = json.loads(capsys.readouterr().out)
        assert doc["summary"]["pricing"] == {"plan_fee": 200.0, "plan_credits": 10_000, "addon_price": 0.04}  # nosec B101
        names = [*doc["summary"]["pricing"], *doc["summary"]["months"][0], *doc["rows"][0]]
        text = _help(capsys, "repo")
        assert [n for n in names if n not in text] == []  # nosec B101

    def test_power_plan_table_shows_cost_sections(self, cli_project, capsys):
        assert cli.main(["repo", str(cli_project), "--since", "2026-01-01", "--power-plan"]) == 0  # nosec B101
        out = capsys.readouterr().out
        for needle in ("Cost:", "COST BY MONTH", "$/credit"):
            assert needle in out, needle  # nosec B101

    def test_one_value_overrides_the_power_plan(self, cli_project, capsys):
        assert cli.main(["repo", str(cli_project), "--since", "2026-01-01", "--power-plan",
                         "--addon-price", "0.05", "--format", "json"]) == 0  # nosec B101  # fmt: skip
        assert json.loads(capsys.readouterr().out)["summary"]["pricing"]["addon_price"] == 0.05  # nosec B101

    def test_partial_plan_without_power_plan_exits_2(self, cli_project, capsys):
        assert cli.main(["repo", str(cli_project), "--plan-fee", "20"]) == 2  # nosec B101
        assert "Error:" in capsys.readouterr().err  # nosec B101

    def test_listed_once_in_the_top_level_help(self, capsys):
        text = _help(capsys)
        assert text.count("\n    repo ") == 1  # nosec B101
        assert "repo <path>" in text  # nosec B101
