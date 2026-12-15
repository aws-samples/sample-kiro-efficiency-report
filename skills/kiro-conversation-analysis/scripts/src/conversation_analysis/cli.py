# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# SPDX-License-Identifier: MIT-0

"""CLI entry point for conversation_analysis.

Subcommands:
    list       — List all sessions in the on-disk session store
    dump       — Copy a session directory to an output folder (archival)
    transcript — Render a session to readable Markdown (no LLM)
    extract    — Run the episodic extraction pipeline on a session
    metrics    — Show usage metrics (no LLM calls needed)

Since the 2026 storage rework, sessions live at
``~/.kiro/sessions/<workspaceHash>/<sessionId>/`` as self-contained
directories. Discovery and parsing are handled by ``session_store`` and
``transcript``; this module only wires subcommands to them.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import textwrap
from datetime import datetime
from pathlib import Path
from typing import Any

import os
import tempfile

from . import dump as _dump
from . import render as _render
from . import session_store as _store
from . import transcript as _transcript

DEFAULT_MODEL_ID = "global.anthropic.claude-sonnet-4-6"

# Environment variables consulted for the AWS region (in order). No hardcoded
# region default — the LLM `extract` path requires one of these (or --region).
_REGION_ENV_VARS = ("AWS_REGION", "AWS_DEFAULT_REGION")

# Base directory for analysis output. Overridable via env for shared machines;
# otherwise a system-temp subdir (honors TMPDIR), never a workspace-relative path.
_OUT_BASE_ENV_VAR = "CONVERSATION_ANALYSIS_OUT_DIR"
_OUT_BASE_SUBDIR = "kiro-conversation-analysis"


def _default_region() -> str | None:
    """Region from the environment (AWS_REGION / AWS_DEFAULT_REGION), or None."""
    for var in _REGION_ENV_VARS:
        value = os.environ.get(var)
        if value:
            return value
    return None


def _output_base() -> Path:
    """Base directory for analysis output.

    Honors CONVERSATION_ANALYSIS_OUT_DIR if set, else a subdir of the system
    temp dir (respects TMPDIR). Location-agnostic so the skill behaves the same
    for any user, independent of workspace layout.
    """
    override = os.environ.get(_OUT_BASE_ENV_VAR)
    if override:
        return Path(override)
    return Path(tempfile.gettempdir()) / _OUT_BASE_SUBDIR


def _resolve_output_dir(meta: _store.SessionMeta, out: Path | None) -> Path:
    """Resolve the analysis output directory for a session.

    With ``--out`` set: use it (relative paths resolve against the CWD).
    Otherwise: ``<temp-base>/<YYYY-MM-DDThh-mm>_<sid8>/`` so folders sort
    chronologically and stay unique per session. Never writes into the live
    session store.
    """
    if out is not None:
        return out if out.is_absolute() else (Path.cwd() / out).resolve()

    ts = meta.created_at.astimezone().strftime("%Y-%m-%dT%H-%M")
    sid = meta.session_id.replace("sess_", "")[:8]
    return _output_base() / f"{ts}_{sid}"


_SUMMARY = "Conversation analysis — read and analyze Kiro agent sessions."

_DESCRIPTION = """\
Kiro stores each session as a self-contained directory at
~/.kiro/sessions/<workspaceHash>/<sessionId>/ (session.json + messages.jsonl +
one sub-executions/<id>.jsonl per sub-agent + a snapshots/ tree). This tool
reads those directories and produces readable transcripts, cost/activity
numbers, and an LLM-based episodic retrospective.

TERMS
    session         One conversation, stored as one directory. `list` shows its
                    8-character id.
    agent run       One continuous stretch of agent work, started by a user
                    message. Credits and elapsed time are recorded per run, and
                    shown on the message that started it. Messages that arrive
                    during a run (workflow notifications) belong to that run, so
                    a session has fewer runs than user messages.
    sub-agent       A sub-conversation that a spec-mode session dispatches. It is
                    stored inside its parent session, not as a session of its own.
    workflow step   A session started by a workflow run. It IS a session of its
                    own, with its own credits, linked to the session that launched
                    the workflow (its root) and to its run (workflowId).
    root            The session that launched a workflow. `list --group-by root`
                    adds up a root and the steps that point at it.

SELECTORS
    Commands that take <selector> resolve it in this order:
      latest              the most recently CREATED session (the last row of
                          `list` is the most recently ACTIVE one, which can be a
                          different session)
      <session-id>        full id, with or without the "sess_" prefix
      <id-prefix>         a unique id prefix (e.g. 304ee6fd)
      "<title substring>" case-insensitive match on the session title
    An ambiguous selector prints the candidates and exits with status 1.

WHICH COMMAND?
    Many sessions (where did the credits / time go?)  -> list --sort ... [--group-by ...]
    All credits per calendar month                    -> list --group-by month
    One code repo (credits against its commits)       -> repo <path>
    One session (what happened inside it?)            -> metrics <selector>
    Read what was said                                -> transcript <selector>
    Where you had to correct the agent (cheap LLM)    -> corrections <selector>
    Why it went that way (LLM, costs tokens)          -> extract <selector>

TYPICAL WORKFLOW (triage, then zoom)
    1. list --since 7d --sort credits --top 20   # which sessions are expensive? (or --group-by root)
    2. metrics "<title>"                         # one session: expensive runs, sub-agents, model
    3. transcript "<title>" --out run.md         # read what happened
    4. corrections "<title>"                     # cheap LLM: which of your messages corrected the agent
    5. extract "<title>" --top 5                 # LLM: analyze the sub-agents that matter
    Only `corrections` and `extract` call Bedrock and need an AWS region;
    everything else is free and offline. See their --help for region details.

CREDITS
    Credits are recorded per agent run of a session. There is no per-sub-agent or
    per-command figure. A session with no usage records counts as 0 credits.

OUTPUT AND EXIT CODES
    Results, tables and column legends go to stdout; only error and warning
    messages go to stderr.
    Machine-readable output: --format json (list ranking, repo, metrics, validate)
    or --format csv (list ranking, repo). It carries no explanatory text. Durations are
    milliseconds (*_ms), sizes are characters.
    Exit status: 0 success; 1 failure (session not found, ambiguous selector,
    not a git repository, format drift found by `validate`, extraction failed);
    2 invalid arguments.

EXAMPLES
    conversation-analysis list
    conversation-analysis list --since 7d --group-by root --sort credits --top 10
    conversation-analysis repo ~/code/my-service --since 2026-09-01
    conversation-analysis transcript latest
    conversation-analysis metrics "integration regression check" --format json
    conversation-analysis dump 304ee6fd --out ./archive/
    conversation-analysis extract "integration regression check" --top 5
"""


def _add_selector(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "selector",
        help='session id, id prefix, title substring, or "latest"',
    )


def _add_out(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help=(
            "Output directory (default: <tmp>/kiro-conversation-analysis/<ts>_<sid>/; "
            "base overridable via $CONVERSATION_ANALYSIS_OUT_DIR)"
        ),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=_SUMMARY,
        epilog=_DESCRIPTION,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(
        dest="cmd", required=True, metavar="<command>"
    )

    def _sub(name: str, help_: str, description: str, epilog: str | None = None):
        return sub.add_parser(
            name,
            help=help_,
            description=description,
            epilog=epilog,
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )

    p_list = _sub(
        "list",
        "MANY sessions: list and filter them, or rank by credits / time / tool calls (no LLM)",
        "List every session found under ~/.kiro/sessions/, grouped by "
        "workspace and sorted by last-modified time (oldest first, so the most "
        "recently active session is last). The selector `latest` is different: "
        "it means the most recently created session.\n\n"
        "Each row shows: id (8-char), last-modified time, [agent mode], and "
        "title. Use the id prefix or a title substring as the selector for the "
        "other commands. Makes no network calls.\n\n"
        "--since / --until bound the listing by last-modified time (a duration "
        "like '2h'/'3d' for 'within the last …', or an ISO datetime).\n\n"
        "A row ends with '· N sub-agents' when the session dispatched sub-"
        "agents — the signal that the interesting detail lives in those sub-"
        "conversations (the orchestrator only sees a summary of each).\n\n"
        "When a title is auto-generated and unhelpful (e.g. 'New Session', a "
        "pasted stack trace), --prompt appends the session's opening prompt as "
        "an indented second line, and --filter narrows the listing by matching "
        "title OR opening prompt. --workspace scopes the listing to one project "
        "by matching the workspace path. --subagent-prompts additionally lists "
        "each sub-agent's dispatch prompt. These read only the first user "
        "message / the sub_agent_start records of each session.\n\n"
        "RANKING. --sort, --group-by, --top or --format switch `list` from a "
        "plain listing to a table of numbers: the same filters select the "
        "sessions, then each session's credits, active time, span, tool calls "
        "and sub-agents are grouped and sorted (largest first). This reads the "
        "full transcripts of the selected sessions, so narrow the set with "
        "--since / --workspace / --filter first. Groups: session; root (a "
        "conversation plus the workflow step sessions whose rootConversationId "
        "points at it, with the root's own numbers shown separately); "
        "workflow (the step sessions of one workflow run); workspace; model; "
        "month (the local calendar month each agent run ended in, the same "
        "rule `repo --power-plan` bills by; a session that ran across a month "
        "boundary is split between months, and month rows are listed oldest "
        "first unless --sort is given). "
        "Filters apply to sessions before grouping; --since/--until select "
        "sessions by last-modified time, so for complete month totals keep "
        "--since at or before the first month's first day. Only numbers recorded in "
        "the session data are reported. Use --format json or csv for "
        "machine-readable output.\n\n"
        "FIELDS (json rows and csv columns): group_by; key (a session, root or "
        "workflow id, a workspace path, a model, or a month YYYY-MM); label; sessions; "
        "sessions_without_usage; sessions_unreadable; credits; credits_own and "
        "credits_linked (root grouping only, otherwise empty); active_ms_sum, "
        "active_ms_own, active_ms_linked (milliseconds; own and linked for root "
        "grouping only); first_ms and last_ms (epoch milliseconds); span_ms; "
        "tool_calls; sub_agents; peak_context_pct (these three empty for month "
        "grouping: they are recorded per session, not per run). JSON also carries the "
        "group_by and sort used and a summary object (sessions_selected, "
        "sessions_not_grouped, groups, groups_shown, credits_all_groups, "
        "sessions_without_usage, sessions_unreadable, filters_applied).",
        epilog=(
            "Examples:\n"
            "  conversation-analysis list --since 7d --sort credits --top 20\n"
            "  conversation-analysis list --since 7d --group-by root --sort credits\n"
            "  conversation-analysis list --group-by workflow --sort active-time --format csv\n"
            "  conversation-analysis list --workspace my-project --group-by model\n"
            "  conversation-analysis list --group-by month\n"
            "  conversation-analysis list\n"
            "  conversation-analysis list --prompt\n"
            "  conversation-analysis list --prompt=200\n"
            '  conversation-analysis list --filter "monorepo restructure"\n'
            "  conversation-analysis list --workspace my-project\n"
            "  conversation-analysis list --since 90m\n"
            "  conversation-analysis list --since 2026-09-01 --until 2026-09-14\n"
            "  conversation-analysis list --workspace my-project --filter deploy --prompt\n"
            "  conversation-analysis list --subagent-prompts\n"
            "  conversation-analysis list --subagent-prompts=100"
        ),
    )
    p_list.add_argument(
        "--prompt",
        nargs="?",
        type=int,
        const=120,
        default=None,
        metavar="N",
        help=(
            "Append the session's opening prompt as an indented second line, "
            "truncated to N characters (default 120 when the flag is given "
            "without a value). Omit the flag for the plain listing."
        ),
    )
    p_list.add_argument(
        "--filter",
        type=str,
        default=None,
        metavar="SUBSTRING",
        dest="filter_substring",
        help=(
            "Only list sessions whose title OR opening prompt contains this "
            "substring (case-insensitive)."
        ),
    )
    p_list.add_argument(
        "--workspace",
        type=str,
        default=None,
        metavar="SUBSTRING",
        dest="workspace_substring",
        help=(
            "Only list sessions whose workspace path contains this substring "
            "(case-insensitive) — scope the listing to one project. Combines "
            "with --filter."
        ),
    )
    p_list.add_argument(
        "--since",
        type=str,
        default=None,
        metavar="TIME",
        help=(
            "Only list sessions last modified at or after TIME — a duration "
            "like '30m', '2h', '3d', '1w' (within the last …) or an ISO "
            "datetime like '2026-09-13' / '2026-09-13T22:00' (local time)."
        ),
    )
    p_list.add_argument(
        "--until",
        type=str,
        default=None,
        metavar="TIME",
        help=(
            "Only list sessions last modified at or before TIME (same formats "
            "as --since). Combine with --since for an explicit range."
        ),
    )
    from . import ranking as _ranking_choices

    p_list.add_argument(
        "--sort",
        choices=_ranking_choices.SORT_CHOICES,
        default=None,
        dest="sort_by",
        help=(
            "Rank by this number, largest first (default credits). 'active-time' "
            "is the sum of the agent's reported run time; 'span' is first created to last "
            "modified; 'context' is peak context usage."
        ),
    )
    p_list.add_argument(
        "--group-by",
        choices=_ranking_choices.GROUP_BY_CHOICES,
        default=None,
        dest="group_by",
        help=(
            "Aggregate sessions into groups before ranking (default session). "
            "'month' splits each session's runs by the month they ended."
        ),
    )
    p_list.add_argument(
        "--top",
        type=int,
        default=None,
        metavar="N",
        help="Show only the N largest groups.",
    )
    p_list.add_argument(
        "--format",
        choices=_ranking_choices.FORMAT_CHOICES,
        default=None,
        dest="fmt",
        help="Output format for the ranking (default table).",
    )
    p_list.add_argument(
        "--subagent-prompts",
        nargs="?",
        type=int,
        const=120,
        default=None,
        metavar="N",
        dest="subagent_prompt_chars",
        help=(
            "List each sub-agent's dispatch prompt as indented lines under the "
            "session, truncated to N characters (default 120 when the flag is "
            "given without a value)."
        ),
    )

    from . import repo_report as _repo_choices

    p_repo = _sub(
        "repo",
        "ONE code repo: Kiro credits against its git commits, by commit type (no LLM)",
        "Report Kiro credits against the git commits of one code repository: "
        "total credits, the commits and their Conventional Commits types, the "
        "credits per type, and the number of activity days. Reads the session "
        "store and runs read-only git commands; no LLM, no network.\n\n"
        "PROJECT. The repository plus the sessions linked to it: every session "
        "whose FIRST workspace folder is the repository or a folder inside it "
        "(.worktrees/<name>, say), and every session of a conversation that made "
        "a commit in it. A conversation is a root session plus the workflow step "
        "sessions whose rootConversationId points at it. A multi-root workspace "
        "that only includes the repository as a later folder counts only when "
        "its conversation committed here. If the repository was moved or "
        "renamed, name its old folder with --also-path so sessions opened there "
        "count too. A session opened on another folder that ran commands in the "
        "repository (cd <repo> && git commit) is still found and linked.\n\n"
        "COMMITS. Non-merge commits by one author (default: the repository's git "
        "user.email) on any local or remote branch, authored on or after --since. "
        "Copies of a change that a rebase or cherry-pick left on several branches "
        "(same author time and subject) count once. The type is the Conventional "
        "Commits prefix of the subject (feat, fix, docs, ...); other subjects are "
        f"'{_repo_choices.NOT_CONVENTIONAL}'. An activity day is a calendar day "
        "(local time) with at least one commit.\n\n"
        "LINKS. A commit is tied to the session that made it either directly "
        "(the session's git commit printed '[branch <hash>] <subject>' for it; by "
        "subject within two days when an amend or rebase rewrote the hash) or by "
        "time (its author time falls inside an agent run of a session that ran "
        "git commit within three minutes of it, with the output hidden by -q, -F "
        "or a pipe). Commits nobody can be tied to are counted as unlinked.\n\n"
        "CREDITS. Each conversation's credits are split over the commits it made "
        "in this repository in proportion to lines changed (added + deleted). "
        "Lock files (pnpm-lock.yaml, uv.lock, package-lock.json, yarn.lock, ...) "
        "and the files projen lists as generated (.projen/files.json at HEAD) "
        "are not counted, and every commit weighs at least one line. Credits of "
        f"conversations that made no commit are shown as '{_repo_choices.NO_COMMIT}', "
        "so the per-type credits add up to the total. A conversation that also "
        "committed to other repositories has all its credits split over this "
        "repository's commits. Sessions created before Kiro recorded credits "
        "carry none and are counted under sessions_without_usage.\n\n"
        "COST (with --power-plan or --plan-fee/--plan-credits/--addon-price). "
        "Each calendar month (local time) is billed the plan fee plus the add-on "
        "price for every credit above the plan's allowance, from the credits of "
        "ALL sessions in the store, not only this project's. The full fee counts "
        "every month, used or not, so a quiet or partly-elapsed month makes each "
        "credit dearer. A run is priced at its month's bill per credit (by the "
        "time the run ended), and a conversation's cost is split over its commits "
        "the same way as its credits. These are list-price assumptions you give, "
        "not your actual bill. Reading the whole store makes the command slower.\n\n"
        "JSON FIELDS (--format json): summary {"
        + ", ".join(_repo_choices.SUMMARY_FIELDS)
        + "}, summary.pricing {"
        + ", ".join(_repo_choices.PRICING_FIELDS)
        + "}, summary.months[] {"
        + ", ".join(_repo_choices.MONTH_FIELDS)
        + "} and rows[] {"
        + ", ".join(_repo_choices.ROW_FIELDS)
        + "}, one row per commit type. Without a plan, pricing, cost_total, "
        "cost_no_commit, months, cost and cost_pct are null. Percentages are of "
        "all commits (commits_pct), of credits_total (credits_pct) and of "
        "cost_total (cost_pct). --format csv prints the rows only.",
        epilog=(
            "Examples:\n"
            "  conversation-analysis repo .\n"
            "  conversation-analysis repo ~/code/my-service --since 2026-09-01\n"
            "  conversation-analysis repo ~/code/my-service --power-plan\n"
            "  conversation-analysis repo ~/code/my-service --format json"
        ),
    )
    p_repo.add_argument(
        "path",
        type=str,
        help="Path to the repository, or any folder inside it (relative paths are "
        "resolved against the current directory).",
    )
    p_repo.add_argument(
        "--since",
        type=str,
        default=None,
        metavar="TIME",
        help=(
            "Count commits authored at or after TIME — an ISO date like "
            "'2026-09-01' or a duration like '30d' (local time). Default: the day "
            "the earliest session on the repository was created."
        ),
    )
    p_repo.add_argument(
        "--also-path",
        action="append",
        default=[],
        metavar="DIR",
        dest="also_paths",
        help=(
            "A folder the repository used to live in (moved or renamed); sessions "
            "opened on it count as sessions on the repository. Repeatable."
        ),
    )
    cost = p_repo.add_argument_group(
        "cost (optional; prices the credits with a monthly plan)"
    )
    cost.add_argument(
        "--power-plan",
        action="store_true",
        help=(
            "Price with the Kiro Power plan: $"
            f"{_repo_choices.POWER_PLAN.plan_fee:g} a month including "
            f"{_repo_choices.POWER_PLAN.plan_credits:,.0f} credits, add-on credits at $"
            f"{_repo_choices.POWER_PLAN.addon_price:g}. The three options below "
            "override single values."
        ),
    )
    cost.add_argument("--plan-fee", type=float, default=None, metavar="USD",
                      help="Monthly plan fee.")  # fmt: skip
    cost.add_argument("--plan-credits", type=float, default=None, metavar="N",
                      help="Credits included in the plan each month.")  # fmt: skip
    cost.add_argument("--addon-price", type=float, default=None, metavar="USD",
                      help="Price per credit above the plan's allowance.")  # fmt: skip
    p_repo.add_argument(
        "--author",
        type=str,
        default=None,
        metavar="EMAIL",
        help="Count commits by this author email (default: the repository's git user.email).",
    )
    p_repo.add_argument(
        "--format",
        choices=_repo_choices.FORMAT_CHOICES,
        default="table",
        dest="fmt",
        help="Output format (default table). json: see JSON FIELDS above.",
    )

    p_dump = _sub(
        "dump",
        "ONE session: copy its directory somewhere for archival (no LLM)",
        "Recursively copy a session's on-disk directory to an output folder — "
        "a lossless, point-in-time archive.\n\n"
        "Copies session.json, messages.jsonl, sub-executions/, and snapshots/ "
        "verbatim; adds a manifest.json; skips volatile *.cursor files. The "
        "session directory is already self-contained, so this is just a copy — "
        "useful for sharing a session or snapshotting it before it changes.",
        epilog="Example:\n  conversation-analysis dump 304ee6fd --out ./archive/",
    )
    _add_selector(p_dump)
    _add_out(p_dump)

    p_tx = _sub(
        "transcript",
        "ONE session: render it to readable Markdown (no LLM)",
        "Render a session as readable Markdown: a header (title, agent mode, "
        "model, timestamps, outcome), the orchestrator conversation, and a "
        "per-sub-agent detail section.\n\n"
        "Fast and offline — good for reading a conversation end to end or "
        "sanity-checking what the tool parsed. If the session was summarized "
        "(compacted), a note flags that earlier messages may be absent.\n\n"
        "Bookkeeping records are not rendered: usage, steering, session start, "
        "model switches and notifications. Use `metrics` for model switches, "
        "credits and starting-context size. Long sessions produce a lot of "
        "text; use --out FILE.",
        epilog=(
            "Examples:\n"
            "  conversation-analysis transcript latest\n"
            '  conversation-analysis transcript "regression check" --out run.md\n'
            "  conversation-analysis transcript 304ee6fd --no-sub-executions"
        ),
    )
    _add_selector(p_tx)
    p_tx.add_argument(
        "--out",
        type=Path,
        default=None,
        metavar="FILE",
        help="Write Markdown to this file (default: print to stdout)",
    )
    p_tx.add_argument(
        "--no-sub-executions",
        action="store_true",
        help="Omit the per-sub-agent detail section (orchestrator conversation only)",
    )

    p_extract = _sub(
        "extract",
        "ONE session: LLM retrospective per sub-agent and per user message (uses Bedrock, costs tokens)",
        "Run the episodic extraction pipeline: for each sub-agent, an LLM "
        "produces a structured sub-agent episode (situation, intent, approach, "
        "outcome, assessment); per user turn, a session episode (intent, "
        "agent response, inflection); then a whole-session synthesis (root "
        "causes, patterns, recommendations). Mechanical usage metrics and "
        "snapshot-based file-change analysis are folded in.\n\n"
        "COST & SCOPE. The per-sub-agent stage costs LLM tokens (one Bedrock call "
        "per sub-agent), so a triage-then-zoom approach is recommended: run "
        "`metrics` first (free) to find the sub-agents that matter, then scope this "
        "command to them with the selection flags. With no selection "
        "flags, ALL sub-agents are extracted. Scoping affects only the per-sub-agent "
        "stage: session metrics and snapshot analysis still cover the whole "
        "session, but episodes.json and the synthesis reflect the selected "
        "subset (the run log prints 'selection: N of M sub-agents selected').\n\n"
        "REGION. This command calls Amazon Bedrock and needs an AWS region, "
        "resolved as: --region, else $AWS_REGION, else $AWS_DEFAULT_REGION. If "
        "none is set it stops with guidance. Pick a region where your account "
        "has Bedrock model access. The cheap intent classifier (Nova Lite) has "
        "only regional profiles, so the matching us./eu./apac. profile is "
        "selected automatically.\n\n"
        "OUTPUT. Writes episodes.json, summary.md, and analysis-metrics.json to "
        "the output folder (read summary.md first).",
        epilog=(
            "Examples:\n"
            "  # full retrospective (all sub-agents)\n"
            '  AWS_REGION=us-east-1 conversation-analysis extract "regression check"\n'
            "  # zoom into the 5 most active sub-agents\n"
            '  conversation-analysis extract "regression check" --top 5 --region us-east-1\n'
            "  # only the sub-agents flagged as intent/action mismatches\n"
            '  conversation-analysis extract "regression check" --mismatches-only\n'
            "  # specific sub-agents (ids/prefixes from the metrics table)\n"
            '  conversation-analysis extract "regression check" --subagent b2c718f9 --subagent d8af4302'
        ),
    )
    _add_selector(p_extract)
    _add_out(p_extract)
    p_extract.add_argument(
        "--concurrency",
        type=int,
        default=15,
        help="Max concurrent LLM calls (default: 15)",
    )
    p_extract.add_argument(
        "--model-id",
        type=str,
        default=DEFAULT_MODEL_ID,
        help=f"Bedrock model identifier (default: {DEFAULT_MODEL_ID})",
    )
    p_extract.add_argument(
        "--region",
        type=str,
        default=None,
        help=(
            "AWS region for Bedrock. Defaults to $AWS_REGION / "
            "$AWS_DEFAULT_REGION; required if neither is set."
        ),
    )
    # Sub-agent selection (zoom in). With none of these, ALL sub-agents are extracted.
    # Multiple selectors COMBINE AS A UNION (a sub-agent is kept if it matches any).
    sel = p_extract.add_argument_group(
        "sub-agent selection (scope the per-sub-agent LLM stage; union of criteria; "
        "omit all to extract everything)"
    )
    sel.add_argument(
        "--subagent",
        action="append",
        default=None,
        metavar="ID",
        dest="subagents",
        help="A sub-agent id or id-prefix (from the metrics table). Repeatable.",
    )
    sel.add_argument(
        "--top",
        type=int,
        default=None,
        metavar="N",
        help="The N most active sub-agents (ranked by assistant texts).",
    )
    sel.add_argument(
        "--min-actions",
        type=int,
        default=None,
        metavar="N",
        dest="min_actions",
        help="Sub-agents with at least N recorded actions.",
    )
    sel.add_argument(
        "--mismatches-only",
        action="store_true",
        dest="mismatches_only",
        help=(
            "Sub-agents flagged by the intent/action mismatch signal — a "
            "read-oriented sub-agent (verify/deploy/checkpoint) that nonetheless "
            "made substantive file edits. Needs one call to a small, cheap "
            "classifier model per sub-agent to decide."
        ),
    )

    p_metrics = _sub(
        "metrics",
        "ONE session: credits and time per user message, tools, model, sub-agents (no LLM)",
        "Show mechanical usage numbers for ONE session — no LLM calls, instant.\n\n"
        "Sections, top to bottom: session totals (credits, agent runs, model "
        "requests, assistant texts, tool calls, peak context); a tool-usage "
        "breakdown; a USER MESSAGES table (the time and credits of the agent run "
        "each message started, and the message itself); the model "
        "and context sections described below; and a PER-SUB-AGENT ACTIVITY "
        "TABLE.\n\n"
        "CREDITS and TIME are recorded per agent run, and a run is shown on the "
        "user message that started it. A message that arrived while a run was "
        "already going (a workflow notification, say) has no figure of its own. "
        "Sub-agents have no credit figure either; their table shows duration and "
        "counts instead.\n\n"
        "SUB-AGENTS. The table lists the sub-agents dispatched inside the "
        "session (spec-mode sessions): short label (from the dispatch prompt), "
        "duration, assistant-text count, tool-call count, edit count, and "
        "status, ranked by duration (slowest first). Most sessions have none, "
        "and then there is no table.\n\n"
        "This table is the starting point for zooming in: it names the "
        "expensive/interesting sub-agents so you can feed their ids (or "
        "--top / --mismatches-only) to `extract` without paying for a "
        "full-session LLM run.\n\n"
        "TIMING. Two wall-clock signals that Kiro actually records: the agent's "
        "reported run time (shown on the message that started the run; the gap "
        "between user messages is used only for a session with no usage "
        "records), and per-sub-agent duration — the per-sub-agent table is RANKED "
        "by sub-agent duration, so the slowest sub-agent sits at the top. A "
        "sub-agent that ran a slow test suite "
        "shows up as the longest-duration row; drill into it with --subagent.\n\n"
        "Per-command / per-tool-call timing is NOT reported: Kiro's storage "
        "does not record it (a tool call and its result share a timestamp, and "
        "durationMs is absent for execute_bash and the like). For actual test "
        "timing, use the runner itself (e.g. pytest --durations).\n\n"
        "MODEL AND CONTEXT. The session's model, any mid-session model switches "
        "(with the user message during which they happened and how history was handed over — "
        "'compacted' means earlier messages were summarised), and the size in "
        "characters of the prompt and steering documents each agent run started "
        "with, including the largest steering documents. These come from the "
        "orchestrator stream only and appear only for sessions that recorded "
        "them.\n\n"
        "WHO AND HOW IT ENDED. Each user message is marked 'you' (a person typed "
        "it) or 'sys' (workflow event, step output, notification, empty turn), and "
        "each run by how it ended: ok, infra (failed — network, stalled stream, a "
        "request that never reached the model — or lost its host process) or stop "
        "(aborted with no interruption marker: you pressed stop). The totals add up "
        "runs and credits per outcome, so credits lost to infrastructure are "
        "visible apart from your own stops.\n\n"
        "SUB-AGENT TIMEOUTS. A sub-agent that hit its time limit is listed with its "
        "duration up to the timeout, and with the question to you that was still "
        "unanswered at that point, if any: then it was waiting on you, not "
        "working.\n\n"
        "Pass --subagent <id> to drill into ONE sub-agent: its duration, "
        "assistant texts, tool calls, tool results, edits, errors, overlap "
        "count, and per-sub-agent tool breakdown. Still no LLM.\n\n"
        "JSON FIELDS (--format json): session_id, title, total_credits, agent_runs, "
        "model_requests, assistant_texts, total_tool_calls, "
        "max_context_usage_percentage, human_messages, run_outcomes "
        "{completed|infrastructure|stopped: {runs, credits}}, model, model_switches[] (timestamp_ms, "
        "turn_index, from_model, to_model, reason, handoff_mode), "
        "context_at_start[] (timestamp_ms, agent_type, total_chars, prompt_chars, "
        "prompt_sections[] {name, chars}, steering_docs, steering_chars, "
        "duplicate_chars, steering[] {name, scope, source, chars, identical_to}), "
        "tool_usage[], turn_timing[] (one per user message: "
        "turn_index, elapsed_ms, elapsed_source, credits, is_human, outcome, "
        "user_message), sub_agents[] "
        "(subagent_id, label, duration_ms, assistant_texts, tool_calls, "
        "tool_results, edits, actions, status, timed_out, waited_on_question_ms, "
        "open_question). Durations are milliseconds. "
        "With --subagent the JSON describes that one sub-agent instead.",
        epilog=(
            "Examples:\n"
            '  conversation-analysis metrics "regression check"\n'
            '  conversation-analysis metrics "regression check" --subagent b2c718f9\n'
            '  conversation-analysis metrics 304ee6fd --format json'
        ),
    )
    _add_selector(p_metrics)
    p_metrics.add_argument(
        "--subagent",
        type=str,
        default=None,
        metavar="ID",
        help=(
            "Zoom into ONE sub-agent (id or id-prefix from the table): its "
            "duration, assistant texts, tool calls, tool results, edits, "
            "errors, overlaps, and tool breakdown."
        ),
    )
    p_metrics.add_argument(
        "--format",
        choices=("table", "json"),
        default="table",
        dest="fmt",
        help="Output format (default table). json: see JSON FIELDS above.",
    )

    p_corr = _sub(
        "corrections",
        "ONE session: label each message you typed as correcting the agent or not "
        "(cheap LLM, one small call per message)",
        "Label every message you typed after the first by how it reacts to the "
        "agent's previous turn: correction (the agent got something wrong, missed "
        "part of the request or made an unwanted move), retry, redirect, answer, "
        "refinement or new_request. Your own next message is the most direct "
        "evidence of whether the agent got the last turn right.\n\n"
        "COST. One small-model Bedrock call per typed message (default: "
        "global.anthropic.claude-haiku-5-5), seeing only the agent's closing "
        "narration and your message, so it is far cheaper than `extract`. Nova Lite "
        "(--model-id eu.amazon.nova-lite-v1:0 or the us./apac. profile) is cheaper "
        "still but labels less reliably. The token use is printed at the end. A retry right after "
        "a run that failed for an infrastructure reason, or that you stopped, is "
        "labelled without a model call. Workflow events and notifications are not "
        "labelled; they are not messages you typed.\n\n"
        "REGION. Resolved as --region, else $AWS_REGION, else $AWS_DEFAULT_REGION.\n\n"
        "OUTPUT. A table of labels (corrections show what was wrong), then the "
        "counts per label and the correction rate: corrections per labelled "
        "message.\n\n"
        "JSON FIELDS (--format json): session_id, title, model_id, messages "
        "(labelled count), correction_rate, counts {label: n}, analysis (model "
        "calls and tokens of this run), reactions[] "
        "(turn_index, kind, target, evidence, source [model|mechanical|failed], "
        "previous_outcome, message).",
        epilog=(
            "Examples:\n"
            '  conversation-analysis corrections "regression check"\n'
            "  conversation-analysis corrections 304ee6fd --format json\n"
            "  conversation-analysis corrections latest --region eu-central-1"
        ),
    )
    _add_selector(p_corr)
    p_corr.add_argument("--region", default=None, help="AWS region for Bedrock.")
    p_corr.add_argument(
        "--model-id",
        default=None,
        dest="model_id",
        help="Bedrock model id (default: global.anthropic.claude-haiku-5-5).",
    )
    p_corr.add_argument(
        "--concurrency", type=int, default=8, help="Max concurrent calls (default: 8)."
    )
    p_corr.add_argument(
        "--format",
        choices=("table", "json"),
        default="table",
        dest="fmt",
        help="Output format (default table). json: see JSON FIELDS above.",
    )

    p_validate = _sub(
        "validate",
        "ONE session: check it against the reader's format contract (no LLM)",
        "Runtime format-drift check — parse a real session and report whether "
        "Kiro's on-disk format still matches what the reader expects.\n\n"
        "This is the runtime counterpart to the checked-in format-contract "
        "test: instead of asserting against a bundled fixture, it inspects a "
        "live session and surfaces the signals that mean the format has moved "
        "underneath the reader:\n"
        "  - parse failures      — malformed JSONL lines or unreadable files\n"
        "  - unknown record kinds — payload types the reader doesn't recognize "
        "(the sharpest signal that Kiro added or renamed a type)\n"
        "  - empty-result         — a non-empty messages.jsonl that parsed to "
        "zero records (the 'silently returns nothing' failure this guards "
        "against)\n"
        "  - data model version   — session.json declares a newer version than "
        "the reader supports\n\n"
        "Exits 0 when the format matches, non-zero when any signal fires — so "
        "it can be run as a quick manual check or wired into CI. Read-only; no "
        "LLM, no network. Validate `latest` (or a specific session) after a "
        "Kiro upgrade to catch drift before it produces empty analyses. It checks "
        "one session at a time.\n\n"
        "JSON FIELDS (--format json): session_id, title, ok (boolean), checks "
        "(name -> passed), parse_failures, unknown_record_kinds[], "
        "empty_result_problems, data_model_version, "
        "supported_data_model_version, record_count, sub_execution_count.",
        epilog=(
            "Examples:\n"
            "  conversation-analysis validate latest\n"
            "  conversation-analysis validate latest --format json\n"
            '  conversation-analysis validate "regression check"'
        ),
    )
    _add_selector(p_validate)
    p_validate.add_argument(
        "--format",
        choices=("table", "json"),
        default="table",
        dest="fmt",
        help="Output format (default table). json: see JSON FIELDS above.",
    )

    args = parser.parse_args(argv)

    if args.cmd == "list":
        return _cmd_list(
            prompt_chars=args.prompt,
            filter_substring=args.filter_substring,
            workspace_substring=args.workspace_substring,
            since=args.since,
            until=args.until,
            subagent_prompt_chars=args.subagent_prompt_chars,
            sort_by=args.sort_by,
            group_by=args.group_by,
            top=args.top,
            fmt=args.fmt,
        )
    if args.cmd == "repo":
        return _cmd_repo(
            args.path, since=args.since, author=args.author,
            also_paths=args.also_paths, fmt=args.fmt, power_plan=args.power_plan,
            plan_fee=args.plan_fee, plan_credits=args.plan_credits,
            addon_price=args.addon_price,
        )  # fmt: skip
    if args.cmd == "dump":
        return _cmd_dump(args.selector, args.out)
    if args.cmd == "transcript":
        return _cmd_transcript(args.selector, args.out, args.no_sub_executions)
    if args.cmd == "extract":
        return _cmd_extract(
            args.selector,
            args.out,
            args.concurrency,
            args.model_id,
            args.region,
            subagents=args.subagents,
            top=args.top,
            min_actions=args.min_actions,
            mismatches_only=args.mismatches_only,
        )
    if args.cmd == "metrics":
        return _cmd_metrics(args.selector, args.fmt == "json", args.subagent)
    if args.cmd == "validate":
        return _cmd_validate(args.selector, args.fmt == "json")
    if args.cmd == "corrections":
        return _cmd_corrections(
            args.selector, args.region, args.model_id, args.concurrency, args.fmt == "json"
        )
    return 0


def _cmd_corrections(
    selector: str,
    region: str | None,
    model_id: str | None,
    concurrency: int,
    json_output: bool,
) -> int:
    import asyncio
    import json as json_mod
    from collections import Counter

    from .extract.corrections import CORRECTIONS_MODEL_ID, classify_reactions, correction_rate
    from .extract.llm import ExtractionLLM
    from .transcript import load_transcript

    resolved_region = region or _default_region()
    if not resolved_region:
        print(
            "Error: no AWS region configured for Bedrock. Export AWS_REGION or pass "
            "--region <your-bedrock-region>.",
            file=sys.stderr,
        )
        return 2
    model = model_id or CORRECTIONS_MODEL_ID
    meta = _resolve(selector)
    transcript = load_transcript(meta.session_dir, meta.session_id)
    llm = ExtractionLLM(model_id=model, max_concurrency=concurrency, region=resolved_region)
    reactions = asyncio.run(classify_reactions(transcript, llm))
    counts = Counter(r.kind.value for r in reactions if r.kind is not None)
    rate = correction_rate(reactions)
    failed = sum(1 for r in reactions if r.source == "failed")

    if json_output:
        print(
            json_mod.dumps(
                {
                    "session_id": meta.session_id,
                    "title": meta.title,
                    "model_id": model,
                    "messages": sum(counts.values()),
                    "correction_rate": None if rate is None else round(rate, 4),
                    "counts": dict(counts),
                    "analysis": llm.metrics.to_dict(),
                    "reactions": [
                        {
                            "turn_index": r.turn_index,
                            "kind": r.kind.value if r.kind else None,
                            "target": r.target,
                            "evidence": r.evidence,
                            "source": r.source,
                            "previous_outcome": r.previous_outcome,
                            "message": _truncate(" ".join(r.message.split()), 200),
                        }
                        for r in reactions
                    ],
                },
                indent=2,
            )
        )
        return 0

    print(f"Session: {meta.session_id}")
    print(f"Title:   {meta.title}")
    print(f"Model:   {model} ({resolved_region})")
    if not reactions:
        print("\nNo typed messages after the first one; nothing to label.")
        return 0
    _print_section(
        "YOUR MESSAGES",
        "Each message you typed after the first, labelled by how it reacts to the "
        "agent's previous turn.",
    )
    print(f"{'Msg':>4} {'label':<12} {'what was wrong / message'}")
    print(f"{'─' * 4} {'─' * 12} {'─' * 70}")
    for r in reactions:
        label = r.kind.value if r.kind else "(failed)"
        detail = r.target if r.target else " ".join(r.message.split())
        print(f"{r.turn_index:>4} {label:<12} {_truncate(detail, 70)}")
    print(
        "\nLabels:\n"
        "  correction   the agent got something wrong, missed part of the request or\n"
        "               made an unwanted move (the text shows what)\n"
        "  retry        try again / continue; 'mechanical' when it followed a run that\n"
        "               failed for an infrastructure reason or that you stopped\n"
        "  redirect     you changed course for your own reasons\n"
        "  answer       approval, confirmation or an answer to the agent's question\n"
        "  refinement   more detail or constraints, the agent was not wrong\n"
        "  new_request  a different task"
    )
    _print_section("SUMMARY", "Counts per label across the messages above.")
    for k, v in counts.most_common():
        print(f"  {k:<12} {v:>4}")
    if rate is not None:
        print(f"\nCorrection rate: {rate:.0%} of {sum(counts.values())} labelled messages")
    if failed:
        print(f"{failed} message(s) could not be labelled (model call failed).")
    am = llm.metrics
    print(
        f"Analysis cost: {am.successful_calls} model calls, "
        f"{am.total_input_tokens} input + {am.total_output_tokens} output tokens"
    )
    return 0


def _resolve(selector: str) -> _store.SessionMeta:
    sessions = _store.list_all_sessions()
    if not sessions:
        raise SystemExit("No sessions found.")
    return _store.select_session(sessions, selector)


def _truncate(text: str, max_chars: int) -> str:
    """Truncate to max_chars, appending an ellipsis when it was cut."""
    if len(text) > max_chars:
        return text[:max_chars].rstrip() + "…"
    return text


def _filter_sessions(
    all_sessions: list,
    *,
    filter_substring: str | None,
    workspace_substring: str | None,
    since: str | None,
    until: str | None,
    need_prompt: bool,
) -> tuple[list, dict[str, str], str | None, str | None]:
    """Apply the shared `list` filters, oldest activity first.

    Returns ``(sessions, prompts, empty_message, error)``. ``error`` is set for
    an invalid time spec. ``empty_message`` explains an empty selection;
    ``prompts`` maps session id -> opening prompt when ``need_prompt``.
    """
    if not all_sessions:
        return [], {}, "No sessions found.", None

    # `list` orders by last activity, not creation, so the most recently worked
    # session sits at the bottom. (The global store order — and thus `latest`
    # for the other commands — is unchanged.)
    sessions = sorted(all_sessions, key=lambda s: s.last_modified_ms or s.created_at_ms)

    # Time bounds on last-modified. Parse specs up front so a bad value reports
    # cleanly before any listing work.
    if since is not None or until is not None:
        try:
            lower = _store.parse_time_spec(since) if since is not None else None
            upper = _store.parse_time_spec(until) if until is not None else None
        except ValueError as exc:
            return [], {}, None, f"Error: {exc}"
        sessions = [
            s
            for s in sessions
            if (lower is None or (s.last_modified_ms or s.created_at_ms) >= lower)
            and (upper is None or (s.last_modified_ms or s.created_at_ms) <= upper)
        ]
        if not sessions:
            bound = ", ".join(
                p
                for p in (
                    f"since {since!r}" if since is not None else "",
                    f"until {until!r}" if until is not None else "",
                )
                if p
            )
            return [], {}, f"No sessions last modified {bound}.", None

    # Workspace scope — cheap filter (no file reads); narrows the set the
    # opening-prompt reads below run over.
    if workspace_substring is not None:
        ws_needle = workspace_substring.lower()
        sessions = [s for s in sessions if ws_needle in (s.workspace or "").lower()]
        if not sessions:
            return [], {}, f"No sessions in a workspace matching {workspace_substring!r}.", None

    # The opening prompt is needed when showing OR filtering on it. Read it once
    # per session (cheap — first user line only) and reuse.
    prompts: dict[str, str] = {}
    if need_prompt:
        for s in sessions:
            prompts[s.session_id] = _store.first_user_prompt(s)

    if filter_substring is not None:
        needle = filter_substring.lower()
        sessions = [
            s
            for s in sessions
            if needle in (s.title or "").lower()
            or needle in prompts.get(s.session_id, "").lower()
        ]
        if not sessions:
            return [], prompts, f"No sessions match filter {filter_substring!r}.", None

    return sessions, prompts, None, None


def _cmd_list(
    prompt_chars: int | None = None,
    filter_substring: str | None = None,
    workspace_substring: str | None = None,
    since: str | None = None,
    until: str | None = None,
    subagent_prompt_chars: int | None = None,
    sort_by: str | None = None,
    group_by: str | None = None,
    top: int | None = None,
    fmt: str | None = None,
) -> int:
    """List sessions grouped by workspace, sorted by last-modified (oldest first).

    Each row always ends with a '· N sub-agents' marker when the session
    dispatched sub-agents (the signal that the interesting detail lives in the
    sub-conversations). With ``prompt_chars`` set, the opening prompt is printed
    as an indented second line, truncated to that many characters. With
    ``subagent_prompt_chars`` set, each sub-agent's dispatch prompt is listed as
    indented lines, truncated likewise. With ``filter_substring`` set, only
    sessions whose title OR opening prompt contains it (case-insensitive) are
    listed. With ``workspace_substring`` set, only sessions whose workspace path
    contains it (case-insensitive) are listed. With ``since`` / ``until`` set,
    only sessions whose last-modified time falls in that bound are listed (each
    a duration like '2h'/'3d' or an ISO datetime).

    Setting any of ``sort_by`` / ``group_by`` / ``top`` / ``fmt`` switches to
    ranking mode: the same filters select the sessions, then per-session numbers
    are grouped and sorted (see ``_cmd_rank``).
    """
    ranking_mode = any(v is not None for v in (sort_by, group_by, top, fmt))
    if ranking_mode and (prompt_chars is not None or subagent_prompt_chars is not None):
        print(
            "Error: --prompt and --subagent-prompts cannot be combined with "
            "--sort, --group-by, --top or --format.",
            file=sys.stderr,
        )
        return 2
    if top is not None and top < 1:
        print("Error: --top must be 1 or more.", file=sys.stderr)
        return 2

    all_sessions = _store.list_all_sessions()
    need_prompt = prompt_chars is not None or filter_substring is not None
    sessions, prompts, empty_message, error = _filter_sessions(
        all_sessions,
        filter_substring=filter_substring,
        workspace_substring=workspace_substring,
        since=since,
        until=until,
        need_prompt=need_prompt,
    )
    if error:
        print(error, file=sys.stderr)
        return 2

    if ranking_mode:
        return _cmd_rank(
            sessions,
            all_sessions,
            empty_message,
            # Month rows default to calendar order (sort None); others to credits.
            sort_by=sort_by or (None if group_by == "month" else "credits"),
            group_by=group_by or "session",
            top=top,
            fmt=fmt or "table",
            filtered=any(
                v is not None
                for v in (filter_substring, workspace_substring, since, until)
            ),
        )

    if not sessions:
        print(empty_message)
        return 0

    current_workspace = ""
    for s in sessions:
        if s.workspace != current_workspace:
            current_workspace = s.workspace
            print(f"\n{current_workspace or '(unknown workspace)'}")
        ts = s.last_modified_at.astimezone().strftime("%Y-%m-%d %H:%M")
        sid = s.session_id.replace("sess_", "")[:8]
        title = s.title or "<untitled>"
        n_subs = _store.sub_execution_count(s)
        marker = (
            f"  · {n_subs} sub-agent{'s' if n_subs != 1 else ''}" if n_subs else ""
        )
        print(f"  {sid}  {ts}  [{s.agent_mode or '?'}]  {title}{marker}")
        if prompt_chars is not None:
            prompt = prompts.get(s.session_id, "")
            if prompt:
                print(f"           ↳ {_truncate(prompt, prompt_chars)}")
            else:
                print("           ↳ (no prompt)")
        if subagent_prompt_chars is not None:
            for d in _store.sub_agent_dispatches(s):
                name = d.sub_agent_name or "sub-agent"
                body = _truncate(d.prompt, subagent_prompt_chars) if d.prompt else "(no prompt)"
                print(f"             ⤷ [{name}] {body}")
    print()
    return 0


def _short_key(key: str, group_by: str) -> str:
    """Compact display form of a group key for the table."""
    if group_by in ("session", "root"):
        return key.replace("sess_", "")[:8]
    if group_by == "workflow":
        return key.replace("wf_", "")[:8]
    return key


def _print_section(title: str, description: str, *, lead: bool = True) -> None:
    """Print a table's title and a one-line description of what it shows.

    Only used for the human-readable table views; JSON and CSV output carry no
    titles. ``lead`` adds the blank line that separates this section from the
    previous output.
    """
    if lead:
        print()
    print(title)
    print(textwrap.fill(description, width=100, initial_indent="  ", subsequent_indent="  "))


_RANKING_DESCRIPTIONS = {
    "session": "One row per session. Credits, time and counts are that session's own.",
    "root": (
        "One row per root conversation: the root itself plus the workflow step "
        "sessions that point at it. 'own' is the root alone, 'steps' the linked sessions."
    ),
    "workflow": "One row per workflow run, adding up its step sessions.",
    "workspace": "One row per workspace (project folder), adding up its sessions.",
    "model": "One row per model recorded for the session, adding up its sessions.",
    "month": (
        "One row per local calendar month. Each agent run counts in the month it "
        "ended, so a session that ran across a month boundary is split between "
        "months; 'sess' counts the sessions with a run in that month."
    ),
}


def _fmt_pct(value: float | None) -> str:
    return "—" if value is None else f"{value:.0f}%"


def _ranking_columns(group_by: str) -> list[tuple[str, int, str, Any]]:
    """Table columns as (header, width, align, getter(row) -> str)."""

    def num(name: str) -> Any:
        return lambda r: f"{r[name]:,}"

    def credits(name: str) -> Any:
        return lambda r: "—" if r[name] is None else f"{r[name]:,.1f}"

    def dur(name: str) -> Any:
        return lambda r: "—" if r[name] is None else _fmt_ms(r[name])

    key_col = ("id", 8, "<", lambda r: _short_key(r["key"], r["group_by"]))
    # Titles can contain newlines (a pasted prompt); keep each row on one line.
    # _truncate appends an ellipsis after cutting to its limit, so cut to w - 1
    # to keep the result within the column width (a wider cell shifts the row).
    label = lambda w, h: (  # noqa: E731
        h, w, "<", lambda r: _truncate(" ".join((r["label"] or r["key"]).split()), w - 1)
    )
    sess = ("sess", 5, ">", num("sessions"))
    no_usage = ("no-usage", 8, ">", num("sessions_without_usage"))
    credit = ("credits", 9, ">", credits("credits"))
    tools = ("tools", 7, ">", num("tool_calls"))
    subs = ("subs", 5, ">", num("sub_agents"))
    span = ("span", 8, ">", dur("span_ms"))

    if group_by == "session":
        return [
            key_col, label(44, "title"), credit,
            ("active", 8, ">", dur("active_ms_sum")), span, tools, subs,
            ("ctx", 5, ">", lambda r: _fmt_pct(r["peak_context_pct"])),
        ]  # fmt: skip
    if group_by == "root":
        return [
            key_col, label(34, "root conversation"), sess, credit,
            ("own", 8, ">", credits("credits_own")),
            ("steps", 8, ">", credits("credits_linked")),
            ("act own", 8, ">", dur("active_ms_own")),
            ("act steps", 9, ">", dur("active_ms_linked")),
            span, tools, no_usage,
        ]  # fmt: skip
    if group_by == "workflow":
        return [
            key_col, label(36, "workflow"), ("steps", 5, ">", num("sessions")), credit,
            ("active", 8, ">", dur("active_ms_sum")), span, tools, subs, no_usage,
        ]  # fmt: skip
    if group_by == "month":
        return [
            ("month", 9, "<", lambda r: r["key"]), sess, credit,
            ("active", 8, ">", dur("active_ms_sum")), no_usage,
        ]  # fmt: skip
    name = "workspace" if group_by == "workspace" else "model"
    return [
        label(46, name), sess, credit,
        ("active", 8, ">", dur("active_ms_sum")), span, tools, subs, no_usage,
    ]  # fmt: skip


def _print_ranking_table(rows: list[dict], group_by: str) -> None:
    cols = _ranking_columns(group_by)
    print("  ".join(f"{h:{a}{w}}" for h, w, a, _ in cols))
    print("  ".join("─" * w for _, w, _, _ in cols))
    for row in rows:
        print("  ".join(f"{fn(row):{a}{w}}" for _, w, a, fn in cols))


def _cmd_rank(
    sessions: list,
    all_sessions: list,
    empty_message: str | None,
    *,
    sort_by: str | None,
    group_by: str,
    top: int | None,
    fmt: str,
    filtered: bool = False,
) -> int:
    """Group the selected sessions, sort the groups, and print them.

    Reports numbers only. Credits are each session's own usage; summed active
    time can exceed a group's wall-clock ``span`` because sessions overlap.
    """
    from . import ranking

    stats = [ranking.collect_stats(s) for s in sessions]
    titles = {s.session_id: s.title or "<untitled>" for s in all_sessions}
    groups, skipped = ranking.group_sessions(stats, group_by, titles)
    rows = ranking.sort_rows([g.to_row() for g in groups], sort_by)
    shown = rows[:top] if top else rows

    summary = {
        "sessions_selected": len(stats),
        "sessions_not_grouped": skipped,
        "groups": len(rows),
        "groups_shown": len(shown),
        "credits_all_groups": round(sum(r["credits"] for r in rows), 4),
        "sessions_without_usage": sum(r["sessions_without_usage"] for r in rows),
        "sessions_unreadable": sum(r["sessions_unreadable"] for r in rows),
        # True when --since/--until/--workspace/--filter narrowed the sessions:
        # each group then holds only the sessions that matched, not all of them.
        "filters_applied": filtered,
    }

    if fmt == "json":
        print(
            ranking.rows_to_json(
                shown, group_by=group_by, sort=sort_by or "month", summary=summary
            )
        )
        return 0
    if fmt == "csv":
        print(ranking.rows_to_csv(shown), end="")
        return 0

    if not rows:
        if skipped:
            print(
                f"None of the {len(stats)} selected session(s) are workflow steps, "
                "so there is nothing to group under --group-by workflow."
            )
        else:
            print(empty_message or "No sessions to report.")
        return 0

    _print_section("RANKING", _RANKING_DESCRIPTIONS[group_by], lead=False)
    order = "by month (oldest first)" if sort_by is None else f"by {sort_by} (largest first)"
    print(f"  Grouped by {group_by}, sorted {order}\n")
    _print_ranking_table(shown, group_by)

    print()
    if len(shown) < len(rows):
        print(f"Showing {len(shown)} of {len(rows)} groups.")
    print(
        f"All {len(rows)} groups: {summary['credits_all_groups']:,.1f} credits "
        f"across {len(stats) - skipped} sessions."
    )
    if filtered and group_by == "month":
        print(
            "--since/--until select sessions by last-modified time, not runs: a "
            "month is complete only if --since is at or before its first day and "
            "--until (if given) is after the last session that ran in it."
        )
    elif filtered:
        print(
            "Filters are applied to sessions before grouping: each group holds "
            "only the sessions that matched, so its totals can be smaller than "
            "the group's totals over the whole store."
        )
    if skipped:
        print(
            f"{skipped} selected session(s) are not workflow steps and are not "
            "listed under --group-by workflow."
        )
    if summary["sessions_without_usage"]:
        print(
            f"{summary['sessions_without_usage']} session(s) have no usage data "
            "(counted as 0 credits)."
        )
    if summary["sessions_unreadable"]:
        print(f"{summary['sessions_unreadable']} session(s) could not be read (counted as 0).")
    print(
        "\nColumns:\n"
        "  credits    sum of each session's own recorded usage\n"
        "  active     sum of the agent's reported run time across the sessions\n"
        "  span       first session created -> last session modified (wall clock)\n"
        "  tools      tool_call records;  subs = sub-agents dispatched;  ctx = peak context\n"
        "  Active time is summed per session, so sessions that ran at the same time\n"
        "  add up to more than the span; the span can be far larger than the active\n"
        "  time because it includes idle time between messages.\n"
        "  Under --group-by root: own = the root conversation itself, steps = the\n"
        "  sessions whose rootConversationId points at it; credits = own + steps.\n"
        "  Under --group-by month: credits and active time are those of the runs\n"
        "  that ended in the month; tool calls and sub-agents are not split by month."
    )
    return 0


_CALLER_PWD_ENV_VAR = "CONVERSATION_ANALYSIS_CALLER_PWD"


def _caller_path(raw: str) -> Path:
    """Resolve a user-supplied path against the directory the user ran the
    command from. The shell wrapper changes the working directory and passes the
    original one in ``CONVERSATION_ANALYSIS_CALLER_PWD``."""
    path = Path(raw).expanduser()
    if path.is_absolute():
        return path
    base = os.environ.get(_CALLER_PWD_ENV_VAR) or os.getcwd()
    return Path(base) / path


def _cmd_repo(
    path: str,
    *,
    since: str | None = None,
    author: str | None = None,
    also_paths: list[str] | None = None,
    fmt: str = "table",
    power_plan: bool = False,
    plan_fee: float | None = None,
    plan_credits: float | None = None,
    addon_price: float | None = None,
) -> int:
    """Kiro credits (and optionally their cost) against one repository's commits."""
    from . import repo_report

    pricing = None
    given = (plan_fee, plan_credits, addon_price)
    if power_plan or any(v is not None for v in given):
        base = repo_report.POWER_PLAN if power_plan else None
        values = [
            v if v is not None else (getattr(base, name) if base else None)
            for v, name in zip(given, repo_report.PRICING_FIELDS)
        ]
        if None in values:
            print(
                "Error: give --plan-fee, --plan-credits and --addon-price together, "
                "or start from --power-plan.",
                file=sys.stderr,
            )
            return 2
        if any(v < 0 for v in values):
            print("Error: plan values must not be negative.", file=sys.stderr)
            return 2
        pricing = repo_report.Pricing(*values)

    since_ms = None
    if since is not None:
        try:
            since_ms = _store.parse_time_spec(since)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
    try:
        report = repo_report.build_report(
            _caller_path(path),
            since_ms=since_ms,
            author=author,
            also_paths=[_caller_path(p) for p in also_paths or []],
            pricing=pricing,
        )
    except repo_report.RepoError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if fmt == "json":
        print(report.to_json())
        return 0
    if fmt == "csv":
        print(report.to_csv(), end="")
        return 0

    s = report.summary
    _print_section(
        "PROJECT TOTALS",
        "The repository, the Kiro sessions linked to it, and its commits by one author.",
        lead=False,
    )
    unlinked = f", {s['commits_unlinked']} not linked" if s["commits_unlinked"] else ""
    days = f" ({s['first_day']} .. {s['last_day']})" if s["first_day"] else ""
    print(f"  Repo:           {s['repo']}")
    for old in s["also_paths"]:
        print(f"  Also as:        {old}")
    print(f"  Author:         {s['author']}   commits since {s['since']}")
    print(f"  Credits:        {s['credits_total']:,.1f}")
    print(
        f"  Sessions:       {s['sessions']} in {s['conversations']} conversations "
        f"({s['conversations_with_commits']} made commits)"
    )
    print(
        f"  Commits:        {s['commits']}  (linked to a session: {s['commits_linked']} — "
        f"{s['commits_linked_direct']} direct, {s['commits_linked_time']} by time{unlinked})"
    )
    print(f"  Activity days:  {s['activity_days']}{days}")
    priced = s["pricing"] is not None
    if priced:
        p = s["pricing"]
        per_commit = s["cost_total"] / s["commits"] if s["commits"] else 0.0
        per_day = s["cost_total"] / s["activity_days"] if s["activity_days"] else 0.0
        print(
            f"  Cost:           ${s['cost_total']:,.2f}   (${per_commit:,.2f} per commit, "
            f"${per_day:,.2f} per activity day)"
        )
        print(
            f"  Plan:           ${p['plan_fee']:g}/month incl. {p['plan_credits']:,.0f} "
            f"credits, add-on ${p['addon_price']:g}/credit"
        )

        _print_section(
            "COST BY MONTH",
            "Each month's bill from the credits of all sessions in the store, the "
            "resulting price per credit, and this project's credits and cost.",
        )
        mcols = (("month", 7, "<"), ("all credits", 11, ">"), ("bill", 10, ">"),
                 ("$/credit", 8, ">"), ("project", 9, ">"), ("cost", 10, ">"))  # fmt: skip
        print("  ".join(f"{h:{a}{w}}" for h, w, a in mcols))
        print("  ".join("─" * w for _, w, _ in mcols))
        for m in s["months"]:
            cells = (
                m["month"], f"{m['credits_all']:,.0f}", f"${m['bill']:,.2f}",
                f"{m['price_per_credit']:.4f}", f"{m['credits_project']:,.0f}",
                f"${m['cost_project']:,.2f}",
            )  # fmt: skip
            print("  ".join(f"{c:{a}{w}}" for c, (_, w, a) in zip(cells, mcols)))

    _print_section(
        "CREDITS BY COMMIT TYPE",
        "Commits per Conventional Commits type, and each conversation's credits"
        + (" and cost" if priced else "")
        + " split over its commits by lines changed. "
        f"'{repo_report.NO_COMMIT}' is conversations that made no commit here.",
    )
    cols = [("type", 20, "<"), ("commits", 7, ">"), ("share", 6, ">"), ("lines", 9, ">"),
            ("credits", 10, ">"), ("share", 6, ">")]  # fmt: skip
    if priced:
        cols += [("cost", 11, ">"), ("share", 6, ">")]
    print("  ".join(f"{h:{a}{w}}" for h, w, a in cols))
    print("  ".join("─" * w for _, w, _ in cols))
    for r in report.rows:
        cells = [
            _truncate(r["type"], 19), f"{r['commits']:,}", f"{r['commits_pct']:.1f}%",
            f"{r['lines']:,}", f"{r['credits']:,.1f}", f"{r['credits_pct']:.1f}%",
        ]  # fmt: skip
        if priced:
            cells += [f"${r['cost']:,.2f}", f"{r['cost_pct']:.1f}%"]
        print("  ".join(f"{c:{a}{w}}" for c, (_, w, a) in zip(cells, cols)))

    print()
    if s["sessions_without_usage"]:
        print(
            f"{s['sessions_without_usage']} session(s) have no usage data (counted as "
            "0 credits; sessions created before Kiro recorded credits carry none)."
        )
    if s["sessions_unreadable"]:
        print(f"{s['sessions_unreadable']} session(s) could not be read (counted as 0).")
    print(
        "\nColumns:\n"
        "  commits    distinct changes of that type (rebase/cherry-pick copies count once)\n"
        "  lines      lines added + deleted, without lock files and projen-generated files\n"
        "  credits    each conversation's credits split over its commits in this repo,\n"
        "             weighted by lines (at least 1 per commit)\n"
        "  share      of all commits / of total credits"
        + (
            " / of total cost\n"
            "  cost       each run priced at its month's bill per credit; a month's\n"
            "             bill is the full plan fee plus add-on credits above the plan\n"
            "  all credits / bill   every session in the store that month"
            if priced
            else ""
        )
    )
    return 0


def _cmd_dump(selector: str, out: Path | None) -> int:
    meta = _resolve(selector)
    out_dir = _resolve_output_dir(meta, out)

    print(f"Session: {meta.session_id}")
    print(f"Title:   {meta.title}")
    print(f"Output:  {out_dir}")
    print()

    manifest = _dump.dump_session(meta, out_dir)
    files = manifest.get("files", {})
    print(
        f"Done. Copied session.json + messages.jsonl "
        f"({files.get('message_count', 0)} messages), "
        f"{files.get('sub_execution_count', 0)} sub-executions, "
        f"{files.get('snapshot_count', 0)} snapshots.",
    )
    print(f"Output: {out_dir}")
    return 0


def _cmd_transcript(selector: str, out: Path | None, no_subs: bool) -> int:
    meta = _resolve(selector)
    tx = _transcript.load_transcript(meta.session_dir, meta.session_id)
    markdown = _render.render_transcript_markdown(
        tx, meta=meta, include_sub_executions=not no_subs
    )

    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(markdown, encoding="utf-8")
        print(f"Wrote transcript to {out}")
    else:
        print(markdown)
    return 0


def _cmd_extract(
    selector: str,
    out: Path | None,
    concurrency: int,
    model_id: str,
    region: str | None,
    subagents: list[str] | None = None,
    top: int | None = None,
    min_actions: int | None = None,
    mismatches_only: bool = False,
) -> int:
    # Region: explicit --region wins, else AWS_REGION / AWS_DEFAULT_REGION.
    # extract makes Bedrock calls, so a region is mandatory — fail with guidance
    # rather than an opaque SDK error deep in the pipeline.
    resolved_region = region or _default_region()
    if not resolved_region:
        print(
            "Error: no AWS region configured for Bedrock.\n"
            "\n"
            "The `extract` command calls Amazon Bedrock and needs a region. Do one of:\n"
            "  - export AWS_REGION=<your-bedrock-region>   (e.g. us-east-1, eu-central-1)\n"
            "  - or pass it explicitly:  extract <selector> --region <your-bedrock-region>\n"
            "\n"
            "Pick a region where your account has Bedrock model access enabled.\n"
            "(The no-LLM commands — list, transcript, metrics, dump — need no region.)",
            file=sys.stderr,
        )
        return 2

    meta = _resolve(selector)
    out_dir = _resolve_output_dir(meta, out)

    print(f"Session: {meta.session_id}")
    print(f"Title:   {meta.title}")
    print(f"Model:   {model_id} ({resolved_region})")
    print(f"Output:  {out_dir}")
    print()

    from .extract.selection import SubAgentSelection

    selection = SubAgentSelection(
        subagent_prefixes=tuple(subagents or ()),
        top=top,
        min_actions=min_actions,
        mismatches_only=mismatches_only,
    )
    if not selection.is_empty:
        print("Scope:   subset of sub-agents (see selection below)")

    print("Starting extraction pipeline...")
    try:
        from .extract import run_extraction_pipeline

        asyncio.run(
            run_extraction_pipeline(
                session_dir=meta.session_dir,
                out_dir=out_dir,
                concurrency=concurrency,
                model_id=model_id,
                region=resolved_region,
                selection=selection,
            )
        )
    except Exception as exc:  # noqa: BLE001
        print(f"Error: extraction pipeline failed: {exc}", file=sys.stderr)
        return 1

    print()
    print("Extraction complete.")
    print(f"Output: {out_dir}")
    return 0


def _fmt_ms(ms: int | float | None) -> str:
    """Human-readable duration from milliseconds (e.g. '4.2s', '3m12s', '820ms')."""
    if ms is None:
        return "—"
    ms = int(ms)
    if ms < 1000:
        return f"{ms}ms"
    secs = ms / 1000
    if secs < 60:
        return f"{secs:.1f}s"
    mins, rem = divmod(int(secs), 60)
    if mins < 60:
        return f"{mins}m{rem:02d}s"
    hours, rem_m = divmod(mins, 60)
    return f"{hours}h{rem_m:02d}m"


def _render_subagent_metrics(tm, json_output: bool) -> int:  # noqa: ANN001 (SubAgentMetrics)
    """Render the focused single-sub-agent metrics view (table or JSON)."""
    import json as json_mod

    if json_output:
        print(
            json_mod.dumps(
                {
                    "subagent_id": tm.subagent_id,
                    "label": tm.label,
                    "sub_agent": tm.sub_agent_name,
                    "status": tm.status,
                    "duration_ms": (
                        round(tm.duration_minutes * 60_000)
                        if tm.duration_minutes is not None
                        else None
                    ),
                    "actions": tm.actions,
                    "assistant_texts": tm.assistant_texts,
                    "tool_calls": tm.tool_calls,
                    "tool_results": tm.tool_results,
                    "edits": tm.edits,
                    "errors": tm.errors,
                    "overlaps": tm.overlap_count,
                    "steering_inclusions": tm.steering_count,
                    "error_message": tm.error_message,
                    "open_question": tm.open_question,
                    "waited_on_question_ms": tm.waited_on_question_ms,
                    "tool_usage": [
                        {"tool": t.tool_name, "calls": t.call_count}
                        for t in tm.tool_usage
                    ],
                },
                indent=2,
            )
        )
        return 0

    print(f"Sub-agent: {tm.subagent_id}")
    if tm.label:
        print(f"           {tm.label}")
    dur = f"{tm.duration_minutes:.1f} min" if tm.duration_minutes is not None else "—"
    _print_section(
        "SUB-AGENT",
        "Activity of this one sub-agent: how long it ran, what it did, and how many other "
        "sub-agents ran at the same time.",
    )
    print(f"{'Metric':<22} {'Value':>12}")
    print(f"{'─' * 22} {'─' * 12}")
    print(f"{'Sub-agent name':<22} {(tm.sub_agent_name or '—'):>12}")
    print(f"{'Status':<22} {tm.status:>12}")
    print(f"{'Duration':<22} {dur:>12}")
    print(f"{'Actions':<22} {tm.actions:>12}")
    print(f"{'Assistant texts':<22} {tm.assistant_texts:>12}")
    print(f"{'Tool calls':<22} {tm.tool_calls:>12}")
    print(f"{'Tool results':<22} {tm.tool_results:>12}")
    print(f"{'Edits':<22} {tm.edits:>12}")
    print(f"{'Errors':<22} {tm.errors:>12}")
    print(f"{'Overlapping sub-agents':<22} {tm.overlap_count:>12}")

    if tm.error_message:
        print(f"\nError: {tm.error_message[:300]}")
    if tm.open_question:
        print(
            f"\nTimed out after waiting {_fmt_ms(tm.waited_on_question_ms)} on an "
            f"unanswered question to you:\n  {_truncate(' '.join(tm.open_question.split()), 300)}"
        )

    if tm.tool_usage:
        _print_section("TOOL USAGE", "How often this sub-agent called each tool.")
        print(f"{'Tool':<28} {'Calls':>7}")
        print(f"{'─' * 28} {'─' * 7}")
        for t in tm.tool_usage:
            print(f"{t.tool_name:<28} {t.call_count:>7}")

    return 0


def _cmd_validate(selector: str, json_output: bool) -> int:
    """Runtime format-drift check: parse a real session and surface the signals
    that mean Kiro's on-disk format has moved underneath the reader.

    Checks (any hard failure → non-zero exit):
      - parse_failures      malformed JSONL lines or unreadable files
      - unknown record kinds payload types absent from transcript._TYPE_MAP
      - empty-result        a non-empty messages.jsonl that parsed to 0 records,
                            or sub-execution files that all parsed empty — the
                            "silently returns nothing" failure this guards against
      - data model version  session.json dataModelVersion > SUPPORTED

    Read-only; no LLM, no network. This is the runtime counterpart to the
    checked-in format-contract test.
    """
    import json as json_mod
    from collections import Counter

    from . import session_store as _ss

    meta = _resolve(selector)
    tx = _transcript.load_transcript(meta.session_dir, meta.session_id)

    # --- Signal 1: parse failures --------------------------------------------
    parse_failures = list(tx.parse_failures)

    # --- Signal 2: unknown record kinds (orchestrator + sub-agents) ----------
    unknown_counter: Counter[str] = Counter()
    unknown_examples: dict[str, str] = {}
    for rec in tx.records:
        if rec.kind == "unknown":
            key = rec.raw_type or "<no type>"
            unknown_counter[key] += 1
            unknown_examples.setdefault(key, rec.record_id)
    for sub in tx.sub_executions:
        for rec in sub.records:
            if rec.kind == "unknown":
                key = rec.raw_type or "<no type>"
                unknown_counter[key] += 1
                unknown_examples.setdefault(key, rec.record_id)

    # --- Signal 3: empty-result signature ------------------------------------
    # A non-empty messages.jsonl on disk that produced zero records is the
    # classic drift signature (format moved → reader silently yields nothing).
    empty_result_problems: list[str] = []
    messages_file = meta.messages_file
    messages_nonempty_on_disk = (
        messages_file.is_file() and messages_file.stat().st_size > 0
    )
    if messages_nonempty_on_disk and not tx.records:
        empty_result_problems.append(
            "messages.jsonl is non-empty on disk but parsed to 0 records"
        )
    # Sub-execution files present but every one parsed empty.
    sub_files = (
        sorted(meta.sub_executions_dir.glob("*.jsonl"))
        if meta.sub_executions_dir.is_dir()
        else []
    )
    if sub_files and tx.sub_executions and all(
        not s.records for s in tx.sub_executions
    ):
        empty_result_problems.append(
            f"{len(sub_files)} sub-execution file(s) present but all parsed to 0 records"
        )

    # --- Signal 4: data model version ----------------------------------------
    supported_version = _ss.SUPPORTED_DATA_MODEL_VERSION
    version_ok = meta.data_model_version <= supported_version

    # --- Verdict --------------------------------------------------------------
    checks = {
        "parse_failures": not parse_failures,
        "unknown_record_kinds": not unknown_counter,
        "empty_result": not empty_result_problems,
        "data_model_version": version_ok,
    }
    ok = all(checks.values())

    if json_output:
        print(
            json_mod.dumps(
                {
                    "session_id": meta.session_id,
                    "title": meta.title,
                    "ok": ok,
                    "checks": checks,
                    "parse_failures": parse_failures,
                    "unknown_record_kinds": [
                        {
                            "type": t,
                            "count": c,
                            "example_record_id": unknown_examples.get(t, ""),
                        }
                        for t, c in unknown_counter.most_common()
                    ],
                    "empty_result_problems": empty_result_problems,
                    "data_model_version": meta.data_model_version,
                    "supported_data_model_version": supported_version,
                    "record_count": len(tx.records),
                    "sub_execution_count": len(tx.sub_executions),
                },
                indent=2,
            )
        )
        return 0 if ok else 1

    def _line(name: str, passed: bool, detail: str = "") -> None:
        mark = "OK  " if passed else "FAIL"
        print(f"  [{mark}] {name}{('  — ' + detail) if detail else ''}")

    _print_section(
        "FORMAT CHECK",
        "Whether this session's files still match what the reader expects. A FAIL "
        "means Kiro's storage format may have changed.",
        lead=False,
    )
    print(f"Format validation for {meta.session_id}")
    print(f"  {len(tx.records)} records, {len(tx.sub_executions)} sub-agent(s)\n")

    _line(
        "parse failures",
        not parse_failures,
        "" if not parse_failures else f"{len(parse_failures)}: {', '.join(parse_failures[:5])}"
        + (" …" if len(parse_failures) > 5 else ""),
    )
    if unknown_counter:
        detail = ", ".join(
            f"{t}×{c} (e.g. {unknown_examples.get(t, '')})"
            for t, c in unknown_counter.most_common(5)
        )
        _line("unknown record kinds", False, detail)
    else:
        _line("unknown record kinds", True)
    _line(
        "empty-result signature",
        not empty_result_problems,
        "; ".join(empty_result_problems),
    )
    _line(
        "data model version",
        version_ok,
        ""
        if version_ok
        else f"session={meta.data_model_version} > supported={supported_version}",
    )

    print()
    if ok:
        print("Result: OK — on-disk format matches what the reader expects.")
    else:
        print(
            "Result: DRIFT DETECTED — the reader may be out of date with Kiro's "
            "storage format. Inspect the failing signal(s) above; the fix "
            "usually lives in transcript.py / session_store.py."
        )
    return 0 if ok else 1


_CONTEXT_MAX_SECTIONS = 12
_CONTEXT_MAX_DOCS = 30


def _share(part: int, total: int) -> str:
    """Share of ``total`` as a whole percent; 'under 1%' for a small non-zero part."""
    if not total or not part:
        return "0%"
    pct = 100 * part / total
    return "<1%" if pct < 1 else f"{pct:.0f}%"


def _print_context_at_start(contexts: list) -> None:
    """The CONTEXT AT START section: per agent run, the prompt split into its
    sections and every steering document, with shares of the run's total."""
    _print_section(
        "CONTEXT AT START",
        "Everything loaded when each agent run began, in characters: the system prompt "
        "(split into its sections) and the steering documents. 'share' is the part of "
        "that run's total. Shows where context is spent before any work happens.",
    )
    for i, c in enumerate(contexts, start=1):
        label = f"Agent run {i} of {len(contexts)}" if len(contexts) > 1 else "Agent run"
        print(
            f"\n{label} ({c.agent_type}): {c.total_chars:,} characters = "
            f"prompt {c.prompt_chars:,} + steering documents {c.steering_chars:,}"
        )

        if c.prompt_sections:
            print(f"\n  {'Prompt section':<40} {'chars':>9} {'share':>6}")
            print(f"  {'─' * 40} {'─' * 9} {'─' * 6}")
            shown = c.prompt_sections[:_CONTEXT_MAX_SECTIONS]
            for sec in shown:
                print(f"  {_truncate(sec.name, 39):<40} {sec.chars:>9,} {_share(sec.chars, c.total_chars):>6}")
            rest = c.prompt_sections[_CONTEXT_MAX_SECTIONS:]
            if rest:
                rest_chars = sum(sec.chars for sec in rest)
                print(
                    f"  {f'({len(rest)} smaller sections)':<40} {rest_chars:>9,} "
                    f"{_share(rest_chars, c.total_chars):>6}"
                )

        if c.steering:
            print(f"\n  {f'Steering document ({c.steering_docs})':<46} {'scope':<9} {'chars':>9} {'share':>6}")
            print(f"  {'─' * 46} {'─' * 9} {'─' * 9} {'─' * 6}")
            for d in c.steering[:_CONTEXT_MAX_DOCS]:
                note = f"  same text as {d.identical_to}" if d.identical_to else ""
                print(
                    f"  {_truncate(d.name, 45):<46} {_truncate(d.scope, 9):<9} {d.chars:>9,} "
                    f"{_share(d.chars, c.total_chars):>6}{note}"
                )
            rest_docs = c.steering[_CONTEXT_MAX_DOCS:]
            if rest_docs:
                rest_chars = sum(d.chars for d in rest_docs)
                print(
                    f"  {f'({len(rest_docs)} more documents; all are in --format json)':<46} "
                    f"{'':<9} {rest_chars:>9,} {_share(rest_chars, c.total_chars):>6}"
                )
        else:
            print("\n  No steering documents were loaded.")

        if c.duplicate_chars:
            copies = sum(1 for d in c.steering if d.identical_to)
            print(
                f"\n  {c.duplicate_chars:,} characters ({_share(c.duplicate_chars, c.total_chars)} of the "
                f"total) are in {copies} document(s) whose text is identical to an earlier one."
            )

    print(
        "\nColumns:\n"
        "  Prompt section   a top-level <tag> block of the system prompt; text outside any\n"
        "                   tag is one row, so the sections add up to the prompt\n"
        "  Steering         rule documents loaded alongside the prompt; scope says where\n"
        "                   they come from (global = your user-level steering); the file\n"
        "                   paths are in --format json\n"
        "  same text as     the document is character-for-character identical to the one named\n"
        "Sizes are characters, not tokens. Orchestrator only: sub-agent streams do not record this."
    )


def _cmd_metrics(selector: str, json_output: bool, subagent: str | None = None) -> int:
    import json as json_mod

    from .extract.metrics import extract_metrics, extract_subagent_metrics

    meta = _resolve(selector)

    # JSON output carries session_id/title itself and must stay parseable, so
    # the human-readable header is only printed for the table views.
    if not json_output:
        print(f"Session: {meta.session_id}")
        print(f"Title:   {meta.title}")

    # Focused single-sub-agent view
    if subagent is not None:
        tm = extract_subagent_metrics(meta.session_dir, subagent, meta.session_id)
        return _render_subagent_metrics(tm, json_output)

    metrics = extract_metrics(meta.session_dir, meta.session_id)

    if metrics.total_credits == 0 and not metrics.tool_usage and not json_output:
        print("No usage data found in this session.")
        return 0

    if json_output:
        data = {
            "session_id": meta.session_id,
            "title": meta.title,
            "total_credits": round(metrics.total_credits, 4),
            "agent_runs": metrics.total_turns,
            "model_requests": metrics.total_model_requests,
            "assistant_texts": metrics.total_assistant_texts,
            "total_tool_calls": sum(t.call_count for t in metrics.tool_usage),
            "max_context_usage_percentage": metrics.max_context_usage_percentage,
            "human_messages": metrics.human_messages,
            "run_outcomes": {
                k: {"runs": v.runs, "credits": round(v.credits, 4)}
                for k, v in metrics.run_outcomes.items()
            },
            "model": meta.model_id,
            "model_switches": [
                {
                    "timestamp_ms": s.timestamp_ms,
                    "turn_index": s.turn_index,
                    "from_model": s.from_model,
                    "to_model": s.to_model,
                    "reason": s.reason,
                    "handoff_mode": s.handoff_mode,
                }
                for s in metrics.model_switches
            ],
            "context_at_start": [
                {
                    "timestamp_ms": c.timestamp_ms,
                    "agent_type": c.agent_type,
                    "total_chars": c.total_chars,
                    "prompt_chars": c.prompt_chars,
                    "prompt_sections": [
                        {"name": sec.name, "chars": sec.chars}
                        for sec in c.prompt_sections
                    ],
                    "steering_docs": c.steering_docs,
                    "steering_chars": c.steering_chars,
                    "duplicate_chars": c.duplicate_chars,
                    "steering": [
                        {
                            "name": d.name,
                            "scope": d.scope,
                            "source": d.source,
                            "chars": d.chars,
                            "identical_to": d.identical_to,
                        }
                        for d in c.steering
                    ],
                }
                for c in metrics.context_at_start
            ],
            "tool_usage": [
                {"tool": t.tool_name, "calls": t.call_count}
                for t in metrics.tool_usage
            ],
            "turn_timing": [
                {
                    "turn_index": t.turn_index,
                    "elapsed_ms": t.elapsed_ms,
                    "elapsed_source": t.elapsed_source,
                    "credits": None if t.credits is None else round(t.credits, 4),
                    "is_human": t.is_human,
                    "outcome": t.outcome,
                    "user_message": _truncate(t.user_message, 80),
                }
                for t in metrics.turn_timing
            ],
            "sub_agents": [
                {
                    "subagent_id": t.subagent_id,
                    "label": t.label,
                    "duration_ms": t.duration_ms,
                    "assistant_texts": t.assistant_texts,
                    "tool_calls": t.tool_calls,
                    "tool_results": t.tool_results,
                    "edits": t.edits,
                    "actions": t.actions,
                    "status": t.status,
                    "timed_out": t.timed_out,
                    "waited_on_question_ms": t.waited_on_question_ms,
                    "open_question": t.open_question,
                }
                for t in metrics.sub_agents
            ],
        }
        print(json_mod.dumps(data, indent=2))
        return 0

    _print_section(
        "SESSION TOTALS",
        "Whole-session numbers. Credits are recorded per agent run; sub-agents have no figure of their own.",
    )
    print(f"{'Metric':<25} {'Value':>12}")
    print(f"{'─' * 25} {'─' * 12}")
    print(f"{'Total Credits':<25} {metrics.total_credits:>12.2f}")
    print(f"{'Agent runs':<25} {metrics.total_turns:>12}")
    if metrics.total_model_requests is not None:
        print(f"{'Model Requests':<25} {metrics.total_model_requests:>12}")
    else:
        print(f"{'Model Requests':<25} {'n/a':>12}")
    print(f"{'Assistant Texts':<25} {metrics.total_assistant_texts:>12}")
    print(
        f"{'Tool Calls':<25} "
        f"{sum(t.call_count for t in metrics.tool_usage):>12}"
    )
    if metrics.max_context_usage_percentage is not None:
        print(
            f"{'Peak Context Usage':<25} "
            f"{metrics.max_context_usage_percentage:>11.1f}%"
        )
    print(f"{'Messages you typed':<25} {metrics.human_messages:>12}")
    for key, label in (
        ("infrastructure", "Infrastructure runs"),
        ("stopped", "Stopped runs"),
    ):
        totals = metrics.run_outcomes.get(key)
        if totals and totals.runs:
            print(f"{label:<25} {f'{totals.runs} / {totals.credits:.2f} cr':>12}")
    # Legend for the session-totals table above.
    print(
        "\nMetrics:\n"
        "  Total Credits       sum of the credits of every agent run in the session\n"
        "  Agent runs          stretches of agent work that recorded usage (one usage record\n"
        "                      each); fewer than the user messages listed below\n"
        "  Model Requests      distinct model requests (from requestIds); n/a "
        "when not recorded\n"
        "  Assistant Texts     assistant-prose records across orchestrator + "
        "sub-agents — narration\n"
        "                      turns only, NOT total model invocations\n"
        "  Tool Calls          total tool_call records across the whole session\n"
        "  Peak Context Usage  highest context-window utilization reached "
        "during the session\n"
        "  Messages you typed  user messages a person wrote; the rest are workflow\n"
        "                      events, step outputs, notifications and empty turns\n"
        "  Infrastructure runs runs / credits of runs that failed (network, stalled\n"
        "                      stream, request never sent) or lost the host process\n"
        "  Stopped runs        runs / credits of runs aborted with no interruption\n"
        "                      marker, i.e. you pressed stop",
    )

    if metrics.tool_usage:
        _print_section(
            "TOOL USAGE",
            "How often each tool was called, across the session and its sub-agents (top 15).",
        )
        print(f"{'Tool':<28} {'Calls':>7}")
        print(f"{'─' * 28} {'─' * 7}")
        for t in metrics.tool_usage[:15]:
            print(f"{t.tool_name:<28} {t.call_count:>7}")
        # Legend for the tool-usage table above.
        print(
            "\nColumns:\n"
            "  Tool   tool name (an action_type when the record carries no "
            "tool name)\n"
            "  Calls  tool_call records for that tool across orchestrator + "
            "sub-agents\n"
            "(top 15 tools by call count)",
        )

    # --- Per-turn elapsed time (real signal: agent-reported / wall-clock) -----
    if metrics.turn_timing and any(
        t.elapsed_ms is not None or t.credits is not None for t in metrics.turn_timing
    ):
        _print_section(
            "USER MESSAGES",
            "One row per user message, including workflow notifications. Time and credits "
            "belong to the agent run a message started; a message that arrived during a "
            "run shows \u2014.",
        )
        print(
            f"{'Msg':>4} {'elapsed':>9} {'src':>5} {'credits':>8} {'from':>4} "
            f"{'end':>5}  user message"
        )
        print(f"{'─' * 4} {'─' * 9} {'─' * 5} {'─' * 8} {'─' * 4} {'─' * 5}  {'─' * 44}")
        for t in metrics.turn_timing:
            src = {"reported": "rpt", "wall_clock": "wall"}.get(
                t.elapsed_source, "—"
            )
            msg = _truncate(t.user_message.replace("\n", " "), 44)
            cr = "—" if t.credits is None else f"{t.credits:.2f}"
            who = "you" if t.is_human else "sys"
            end = {"completed": "ok", "infrastructure": "infra", "stopped": "stop"}.get(
                t.outcome or "", "—"
            )
            print(
                f"{t.turn_index:>4} {_fmt_ms(t.elapsed_ms):>9} {src:>5} {cr:>8} "
                f"{who:>4} {end:>5}  {msg}"
            )
        # Legend for the turn-timing table above.
        print(
            "\nColumns:\n"
            "  Msg           index of the user message (0-based)\n"
            "  elapsed       how long the agent run this message started took\n"
            "  credits       credits that run consumed\n"
            "  src           how 'elapsed' was measured:\n"
            "                  rpt  = the agent's own reported run time "
            "(accurate)\n"
            "                  wall = wall-clock gap to the next user message; used "
            "only when the\n"
            "                         session has no usage records (includes idle time)\n"
            "                  —    = no run started at this message\n"
            "  from          you = typed by a person; sys = workflow event, step output,\n"
            "                notification or empty turn\n"
            "  end           how the run ended: ok; infra = failed or lost its host\n"
            "                (network, stalled stream); stop = you pressed stop\n"
            "  user message  the message text (truncated)",
        )

    # --- Model: the session's configured model and any mid-session switches ---
    if meta.model_id or metrics.model_switches:
        _print_section(
            "MODEL",
            "The model recorded for the session, and any change of model during it.",
        )
        print(f"Model: {meta.model_id or 'n/a'}")
    if metrics.model_switches:
        print(f"{'Msg':>4} {'time':>8}  {'from':<16} {'to':<16} {'reason':<12} handoff")
        print(f"{'─' * 4} {'─' * 8}  {'─' * 16} {'─' * 16} {'─' * 12} {'─' * 9}")
        for s in metrics.model_switches:
            when = datetime.fromtimestamp(s.timestamp_ms / 1000).strftime("%H:%M:%S")
            turn = "—" if s.turn_index is None else str(s.turn_index)
            print(
                f"{turn:>4} {when:>8}  {_truncate(s.from_model, 16):<16} "
                f"{_truncate(s.to_model, 16):<16} {_truncate(s.reason, 12):<12} "
                f"{s.handoff_mode}"
            )
        print(
            "\nColumns:\n"
            "  Msg      user message during which the model changed (— = before "
            "the first user message)\n"
            "  from/to  model names as recorded; 'auto-*' are server-side routing "
            "choices, not a specific model\n"
            "  handoff  how history was carried over (compacted = earlier "
            "messages were summarised,\n"
            "           so analysis of earlier messages sees a summary)",
        )

    # --- Context the agent started with (prompt + steering), in characters ----
    if metrics.context_at_start:
        _print_context_at_start(metrics.context_at_start)
    # --- Per-sub-agent table, ranked by duration (the slow-sub-agent signal) --
    if metrics.sub_agents:
        _print_section(
            "SUB-AGENTS",
            "Sub-conversations dispatched inside this session, slowest first. They have "
            "no credit figure; duration and activity counts are shown instead.",
        )
        print(
            f"{'id':<9} {'sub-agent':<34} {'dur':>8} {'texts':>6} "
            f"{'tcalls':>7} {'tres':>6} {'edits':>6} {'status':>10}"
        )
        print(
            f"{'─' * 9} {'─' * 34} {'─' * 8} {'─' * 6} {'─' * 7} {'─' * 6} "
            f"{'─' * 6} {'─' * 10}"
        )
        for t in metrics.sub_agents[:15]:
            sid = t.subagent_id.replace("sess_", "")[:8]
            label = (t.label or t.subagent_id)[:34]
            dur = _fmt_ms(t.duration_ms) if t.duration_ms is not None else "—"
            print(
                f"{sid:<9} {label:<34} {dur:>8} {t.assistant_texts:>6} "
                f"{t.tool_calls:>7} {t.tool_results:>6} {t.edits:>6} "
                f"{t.status:>10}"
            )
        if len(metrics.sub_agents) > 15:
            print(f"... ({len(metrics.sub_agents) - 15} more)")
        # Column legend — so a reader (human or AI) knows exactly what each
        # count means. These are exact record counts, not derived measures.
        print(
            "\nColumns:\n"
            "  id        sub-session id prefix (pass to --subagent to zoom in)\n"
            "  sub-agent short label from the sub-agent's dispatch prompt\n"
            "  dur       wall-clock duration (span of the sub-agent's records)\n"
            "  texts     assistant-prose records — the sub-agent's narration "
            "turns, NOT total\n"
            "            model invocations (a turn emitting only tool calls has "
            "no assistant record)\n"
            "  tcalls    tool_call records (tools the sub-agent invoked)\n"
            "  tres      tool_result records (results returned to the sub-agent)\n"
            "  edits     file-editing subset of tcalls (fs_write/str_replace/etc.)\n"
            "  status    the sub-agent's terminal status "
            "(completed / aborted / ...)",
        )
        print(
            "\nSub-agents are ranked by duration (a long-running sub-agent — "
            "e.g. one running a slow test suite — sits at the top). Per-command "
            "timing is not recorded by Kiro; for test timing use the runner "
            "(e.g. pytest --durations).",
        )
        print(
            "Zoom in with: metrics <selector> --subagent <id>  |  "
            "extract <selector> --subagent <id> | --top N | --mismatches-only",
        )

    if metrics.subagent_timeouts:
        _print_section(
            "SUB-AGENT TIMEOUTS",
            "Sub-agents that hit their time limit. 'waiting' means a question to you "
            "was still unanswered when the time ran out, so the sub-agent was blocked "
            "on you rather than working.",
        )
        for t in metrics.subagent_timeouts:
            sid = t.subagent_id.replace("sess_", "")[:8]
            dur = _fmt_ms(t.duration_ms) if t.duration_ms is not None else "—"
            if t.open_question:
                print(
                    f"{sid}  ran {dur}, waiting on your answer for "
                    f"{_fmt_ms(t.waited_on_question_ms)}"
                )
                q = _truncate(" ".join(t.open_question.split()), 110)
                print(f"          question: {q}")
            else:
                print(f"{sid}  ran {dur}, no open question (it was still working)")

    return 0
