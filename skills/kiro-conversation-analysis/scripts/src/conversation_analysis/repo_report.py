# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# SPDX-License-Identifier: MIT-0
"""Kiro credits against the git commits of one code repository.

A project is a repository plus the Kiro sessions linked to it:

- a session whose FIRST workspace folder is the repository (or a folder inside
  it, such as ``.worktrees/<name>``, or a folder the repository was moved or
  renamed from, when the caller names it), and
- every session of a conversation that made at least one commit in it.

A conversation is a root session plus the workflow step sessions whose
``rootConversationId`` points at it.

A commit is linked to the session that made it in one of two ways. ``direct``:
the session's ``git commit`` printed ``[branch <hash>] <subject>`` for it (by
hash, or by the same subject within two days when an amend or rebase rewrote the
hash). ``time``: the commit's author time falls inside an agent run of a session
that issued a ``git commit`` command within three minutes of it (output hidden by
``-q``, ``-F`` or a pipe).

A conversation's credits are split over the commits it made in this repository,
in proportion to lines changed (added + deleted). Lock files and the files
projen lists as generated (``.projen/files.json``) are not counted, and every
commit weighs at least one line. Credits of conversations with no commit are
reported under ``(no commit)``, so the per-type credits add up to the total.

Cost is optional and needs a plan (``Pricing``): each calendar month is billed
the plan fee plus the add-on price for credits above the plan's allowance, from
the credits of every session in the store. The full fee counts every month, used
or not. A project run is priced at its month's bill per credit, and a
conversation's cost is split over its commits the same way as its credits.

Commits are distinct changes by one author: copies of a change that a rebase or
cherry-pick left on several branches (same author time and subject) count once.
The module reports what the data records; it does not judge what the work was.
"""

from __future__ import annotations

import csv
import io
import json
import re
import subprocess  # nosec B404 - fixed git argv, no shell
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterable

from . import session_store as _store
from .transcript import Record, load_transcript

NOT_CONVENTIONAL = "(not conventional)"
NO_COMMIT = "(no commit)"
FORMAT_CHOICES = ("table", "json", "csv")

LOCK_FILES = frozenset(
    {
        "pnpm-lock.yaml",
        "package-lock.json",
        "npm-shrinkwrap.json",
        "yarn.lock",
        "bun.lockb",
        "uv.lock",
        "poetry.lock",
        "Pipfile.lock",
        "Cargo.lock",
        "go.sum",
        "Gemfile.lock",
        "composer.lock",
    }
)

REWRITE_WINDOW_MS = 2 * 86_400_000
COMMIT_CALL_WINDOW_MS = 180_000
RUN_SLACK_MS = 5_000

_CONVENTIONAL = re.compile(r"^(?P<type>[a-z]+)(?:\([^)]*\))?!?:\s+\S")
# Any shell call mentioning `git ... commit`: used only to find printed commit
# lines, which prove a commit whatever the command looked like.
_LOOSE_COMMIT = re.compile(r"\bgit\b[^|;&]*\bcommit\b")
# A real commit command at a command boundary; agents often put `git add` and
# `git commit` on separate lines of one call, or keep `git -C <dir>` in a shell
# variable and run `$G commit`.
_REAL_COMMIT = re.compile(
    r"""(?:^|[;&|(]\s*|&&\s*|\bsh\s+-c\s+['"]|\bbash\s+-c\s+['"])"""
    r'(?:git(?:\s+-C\s+(?:"[^"]*"|\S+))?|"?\$\{?[A-Za-z_]\w*\}?"?)'
    r"\s+commit\b",
    re.M,
)
_PRINTED_COMMIT = re.compile(r"\[[^\]\n]*?\b([0-9a-f]{7,40})\]\s+([^\n]+)")
_BRACE_RENAME = re.compile(r"\{([^{}]*) => ([^{}]*)\}")

SUMMARY_FIELDS = (
    "repo",
    "also_paths",
    "author",
    "since",
    "credits_total",
    "credits_no_commit",
    "sessions",
    "sessions_without_usage",
    "sessions_unreadable",
    "conversations",
    "conversations_with_commits",
    "commits",
    "commits_linked",
    "commits_linked_direct",
    "commits_linked_time",
    "commits_unlinked",
    "lines_counted",
    "activity_days",
    "first_day",
    "last_day",
    "pricing",
    "cost_total",
    "cost_no_commit",
    "months",
)
PRICING_FIELDS = ("plan_fee", "plan_credits", "addon_price")
MONTH_FIELDS = (
    "month", "credits_all", "bill", "price_per_credit", "credits_project", "cost_project",
)  # fmt: skip
ROW_FIELDS = (
    "type", "commits", "commits_pct", "lines", "credits", "credits_pct", "cost", "cost_pct",
)  # fmt: skip


class RepoError(Exception):
    """The path is not a git repository, or git failed."""


# ---------------------------------------------------------------------------
# Git
# ---------------------------------------------------------------------------


def _git(repo: Path, *args: str) -> str:
    try:
        done = subprocess.run(  # nosec B603 B607 - fixed argv, no shell
            ["git", "-C", str(repo), *args],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise RepoError("git is not installed or not on PATH") from exc
    if done.returncode != 0:
        raise RepoError(done.stderr.strip() or f"git {args[0]} failed")
    return done.stdout


def repo_root(path: Path) -> Path:
    """The top-level directory of the repository containing ``path``."""
    if not path.is_dir():
        raise RepoError(f"{path} is not a directory")
    return Path(_git(path, "rev-parse", "--show-toplevel").strip())


def default_author(repo: Path) -> str:
    """The repository's configured ``user.email``."""
    try:
        email = _git(repo, "config", "user.email").strip()
    except RepoError:
        email = ""
    if not email:
        raise RepoError("git user.email is not set for this repository; pass --author")
    return email


def generated_paths(repo: Path) -> set[str]:
    """Repo-relative paths that projen lists as generated, at HEAD."""
    listing = _git(repo, "ls-files", "-z", "--", ".projen/files.json", "*/.projen/files.json")
    out: set[str] = set()
    for rel in filter(None, listing.split("\0")):
        base = rel[: -len(".projen/files.json")]
        try:
            data = json.loads(_git(repo, "show", f"HEAD:{rel}"))
        except (RepoError, json.JSONDecodeError):
            continue
        for f in data.get("files", []) if isinstance(data, dict) else []:
            if isinstance(f, str):
                out.add(base + f)
    return out


def numstat_path(raw: str) -> str:
    """The new path of a ``--numstat`` entry, resolving ``a => b`` renames."""
    if "=>" not in raw:
        return raw
    if "{" in raw:
        return re.sub(r"/{2,}", "/", _BRACE_RENAME.sub(lambda m: m.group(2), raw))
    return raw.split(" => ", 1)[1]


def is_excluded(path: str, generated: set[str]) -> bool:
    return path.rsplit("/", 1)[-1] in LOCK_FILES or path in generated


def commit_type(subject: str) -> str:
    """The Conventional Commits type of a subject line, or NOT_CONVENTIONAL."""
    m = _CONVENTIONAL.match(subject)
    return m.group("type") if m else NOT_CONVENTIONAL


@dataclass
class Change:
    """One distinct change: every commit copy with this author time and subject."""

    author_ms: int
    subject: str
    type: str
    lines: int
    hashes: list[str] = field(default_factory=list)
    session_id: str | None = None
    link: str | None = None  # "direct" | "time" | None

    @property
    def key(self) -> tuple[int, str]:
        return self.author_ms, self.subject


def parse_log(text: str, generated: set[str]) -> list[Change]:
    """Parse ``git log --format=%x1e%H%x09%at%x09%s --numstat`` into distinct changes."""
    changes: dict[tuple[int, str], Change] = {}
    for chunk in text.split("\x1e"):
        lines = chunk.strip("\n").split("\n")
        if not lines or not lines[0]:
            continue
        head = lines[0].split("\t", 2)
        if len(head) != 3:
            continue
        sha, at, subject = head[0], int(head[1]) * 1000, head[2].strip()
        counted = 0
        for line in lines[1:]:
            parts = line.split("\t", 2)
            if len(parts) != 3 or is_excluded(numstat_path(parts[2]), generated):
                continue
            # Binary files show "-" for both counts.
            counted += sum(int(n) for n in parts[:2] if n.isdigit())
        change = changes.get((at, subject))
        if change is None:
            change = changes[(at, subject)] = Change(at, subject, commit_type(subject), counted)
        change.hashes.append(sha)
    return list(changes.values())


def read_changes(repo: Path, author: str, since_ms: int) -> list[Change]:
    """Distinct non-merge changes by ``author`` on any branch, authored at or after ``since_ms``."""
    text = _git(
        repo, "log", "--branches", "--remotes", "--no-merges", "--fixed-strings",
        f"--author={author}", f"--since=@{since_ms // 1000}",
        "--format=%x1e%H%x09%at%x09%s", "--numstat",
    )  # fmt: skip
    return [c for c in parse_log(text, generated_paths(repo)) if c.author_ms >= since_ms]


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------


@dataclass
class SessionScan:
    """What one session records that the repo report needs."""

    meta: _store.SessionMeta
    runs: list[tuple[int, int, float]] = field(default_factory=list)  # start, end, credits
    printed: list[tuple[str, str, int]] = field(default_factory=list)  # short hash, subject, ms
    commit_calls_ms: list[int] = field(default_factory=list)
    # turn_start -> turn_end spans: an agent run's window even when Kiro wrote
    # no usage record for it (so it carries no credits).
    turn_windows: list[tuple[int, int]] = field(default_factory=list)
    readable: bool = True

    @property
    def credits(self) -> float:
        return sum(c for _, _, c in self.runs)

    @property
    def has_usage(self) -> bool:
        return bool(self.runs)

    def in_run(self, ms: int) -> bool:
        windows = [(s, e) for s, e, _ in self.runs] + self.turn_windows
        return any(s - RUN_SLACK_MS <= ms <= e + RUN_SLACK_MS for s, e in windows)


def _scan_stream(records: list[Record], scan: SessionScan) -> None:
    results = {r.tool_call_id: r for r in records if r.kind == "tool_result" and r.tool_call_id}
    for r in records:
        if r.kind != "tool_call":
            continue
        command = r.tool_args.get("command")
        if isinstance(command, str) and _REAL_COMMIT.search(command):
            scan.commit_calls_ms.append(r.timestamp_ms)
        if not _LOOSE_COMMIT.search(json.dumps(r.tool_args)):
            continue
        result = results.get(r.tool_call_id)
        if result is None:
            continue
        for m in _PRINTED_COMMIT.finditer(result.text or ""):
            scan.printed.append((m.group(1), m.group(2).strip(), result.timestamp_ms))


def scan_session(meta: _store.SessionMeta) -> SessionScan:
    """Read a session's runs (with credits), printed commits and commit commands.

    A session that cannot be read is kept, flagged ``readable=False``.
    """
    scan = SessionScan(meta)
    try:
        transcript = load_transcript(meta.session_dir, meta.session_id)
    except Exception:  # noqa: BLE001 - one bad session must not abort a report
        scan.readable = False
        return scan
    scan.runs = [(run.start_ms, run.end_ms, run.credits) for run in transcript.runs]
    started: dict[str, int] = {}
    for r in transcript.records:
        exec_id = r.extra.get("execution_id")
        if r.kind == "turn_start" and exec_id:
            started[exec_id] = r.timestamp_ms
        elif r.kind == "turn_end" and exec_id in started:
            scan.turn_windows.append((started.pop(exec_id), r.timestamp_ms))
    _scan_stream(transcript.records, scan)
    for sub in transcript.sub_executions:
        _scan_stream(sub.records, scan)
    return scan


def _workspace_paths(meta: _store.SessionMeta) -> list[str]:
    raw = meta.raw or {}
    paths = raw.get("workspacePaths") or raw.get("rootPaths") or []
    return [p.rstrip("/") for p in paths if isinstance(p, str)]


def _inside(path: str, repo: Path) -> bool:
    root = str(repo).rstrip("/")
    return path == root or path.startswith(root + "/")


def mentions(meta: _store.SessionMeta, needle: str) -> bool:
    """True when the session's streams contain ``needle`` (a byte search, no parsing).

    Finds sessions opened on another folder that still worked in the repository,
    e.g. ``cd <repo> && git commit``.
    """
    raw = needle.encode()
    files = [meta.messages_file]
    if meta.sub_executions_dir.is_dir():
        files.extend(meta.sub_executions_dir.glob("*.jsonl"))
    for f in files:
        try:
            if raw in f.read_bytes():
                return True
        except OSError:
            continue
    return False


def conversation_id(meta: _store.SessionMeta) -> str:
    return _store.root_conversation_id(meta) or meta.session_id


# ---------------------------------------------------------------------------
# Linking and attribution
# ---------------------------------------------------------------------------


def link_changes(changes: list[Change], scans: Iterable[SessionScan]) -> None:
    """Set ``session_id`` and ``link`` on every change a session can be tied to."""
    scans = list(scans)
    by_hash = {h: c for c in changes for h in c.hashes}
    by_subject: dict[str, list[Change]] = defaultdict(list)
    for c in changes:
        by_subject[c.subject].append(c)

    for scan in scans:
        for short, subject, ms in scan.printed:
            change = next((c for h, c in by_hash.items() if h.startswith(short)), None)
            if change is None:
                change = next(
                    (c for c in by_subject.get(subject, []) if abs(c.author_ms - ms) <= REWRITE_WINDOW_MS),
                    None,
                )
            if change is not None and change.link is None:
                change.session_id, change.link = scan.meta.session_id, "direct"

    for change in changes:
        if change.link is not None:
            continue
        best: tuple[int, str] | None = None
        for scan in scans:
            gaps = [abs(t - change.author_ms) for t in scan.commit_calls_ms]
            near = [g for g in gaps if g <= COMMIT_CALL_WINDOW_MS]
            if near and scan.in_run(change.author_ms) and (best is None or min(near) < best[0]):
                best = (min(near), scan.meta.session_id)
        if best is not None:
            change.session_id, change.link = best[1], "time"


def attribute(
    changes: list[Change], conversations: dict[str, float], conversation_of: dict[str, str]
) -> dict[str, float]:
    """Credits per commit type.

    ``conversations`` maps conversation id -> its credits; ``conversation_of``
    maps session id -> conversation id. Each conversation's credits are split
    over its linked changes in proportion to ``max(lines, 1)``; conversations
    with no linked change go to NO_COMMIT. The values add up to the total.
    """
    commits_of: dict[str, list[Change]] = defaultdict(list)
    for c in changes:
        if c.session_id is not None and c.session_id in conversation_of:
            commits_of[conversation_of[c.session_id]].append(c)
    out: Counter[str] = Counter()
    for conv, credits in conversations.items():
        made = commits_of.get(conv)
        if not made:
            out[NO_COMMIT] += credits
            continue
        weight = sum(max(c.lines, 1) for c in made)
        for c in made:
            out[c.type] += credits * max(c.lines, 1) / weight
    return dict(out)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


@dataclass
class RepoReport:
    summary: dict
    rows: list[dict]

    def to_json(self) -> str:
        return json.dumps({"summary": self.summary, "rows": self.rows}, indent=2)

    def to_csv(self) -> str:
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=ROW_FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in self.rows:
            writer.writerow(row)
        return buffer.getvalue()


def _day(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000).date().isoformat()


def _month(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000).strftime("%Y-%m")


# ---------------------------------------------------------------------------
# Cost
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Pricing:
    """A monthly plan: a fixed fee that includes a credit allowance, and a price
    per credit above it. The full fee is charged every month, used or not."""

    plan_fee: float
    plan_credits: float
    addon_price: float

    def bill(self, credits: float) -> float:
        return self.plan_fee + self.addon_price * max(0.0, credits - self.plan_credits)


POWER_PLAN = Pricing(plan_fee=200.0, plan_credits=10_000, addon_price=0.04)


def usage_by_month(metas: Iterable[_store.SessionMeta]) -> dict[str, float]:
    """Credits per local calendar month across ``metas``, by the time each agent
    run ended. Reads only the usage records, without parsing whole transcripts."""
    out: Counter[str] = Counter()
    for meta in metas:
        try:
            fh = meta.messages_file.open(encoding="utf-8")
        except OSError:
            continue
        with fh:
            for line in fh:
                if '"usage_summary"' not in line:
                    continue
                try:
                    raw = json.loads(line)
                except json.JSONDecodeError:
                    continue
                payload = raw.get("payload") or {}
                if payload.get("type") != "usage_summary":
                    continue
                credits = sum(
                    float(s.get("usage", 0) or 0)
                    for s in payload.get("promptTurnSummaries") or []
                    if isinstance(s, dict)
                )
                ms = _store._parse_iso_ms(raw.get("timestamp"))
                if ms:
                    out[_month(ms)] += credits
    return dict(out)


def monthly_rates(usage: dict[str, float], pricing: Pricing) -> dict[str, tuple[float, float]]:
    """Month -> (bill, price per credit): the month's bill over the month's credits."""
    return {
        m: (pricing.bill(c), pricing.bill(c) / c if c else 0.0) for m, c in usage.items()
    }


def build_report(
    repo: Path,
    *,
    since_ms: int | None = None,
    author: str | None = None,
    also_paths: Iterable[Path] = (),
    pricing: Pricing | None = None,
    sessions: list[_store.SessionMeta] | None = None,
) -> RepoReport:
    """Build the report for ``repo``. ``since_ms`` defaults to the start of the
    day the earliest linked session was created; ``author`` to git user.email.
    ``also_paths`` are folders the repository used to live in (moved or renamed):
    sessions opened on them count as sessions on the repository.

    With ``pricing``, every month's bill is computed from the credits of ALL
    sessions in ``sessions`` (the whole store by default), each project run is
    priced at its month's bill per credit, and the cost fields are filled in;
    without it they are None."""
    repo = repo_root(repo)
    author = author or default_author(repo)
    all_metas = sessions if sessions is not None else _store.list_all_sessions()
    roots = [repo, *(Path(p) for p in also_paths)]

    def on_repo(path: str) -> bool:
        return any(_inside(path, r) for r in roots)

    touching = [m for m in all_metas if any(on_repo(p) for p in _workspace_paths(m))]
    first_folder = {
        m.session_id for m in touching if (paths := _workspace_paths(m)) and on_repo(paths[0])
    }
    if since_ms is None:
        created = [m.created_at_ms for m in touching if m.created_at_ms]
        start = datetime.fromtimestamp(min(created) / 1000) if created else datetime(1970, 1, 2)
        since_ms = int(start.replace(hour=0, minute=0, second=0, microsecond=0).timestamp() * 1000)

    changes = read_changes(repo, author, since_ms)
    # Sessions opened elsewhere can commit here too; only those active since the
    # cut-off and mentioning the repository path are read.
    touching_ids = {m.session_id for m in touching}
    elsewhere = [
        m for m in all_metas
        if m.session_id not in touching_ids
        and (m.last_modified_ms or m.created_at_ms) >= since_ms
        and any(mentions(m, str(r)) for r in roots)
    ]  # fmt: skip
    scans = {m.session_id: scan_session(m) for m in [*touching, *elsewhere]}
    link_changes(changes, scans.values())

    members: dict[str, list[_store.SessionMeta]] = defaultdict(list)
    for m in all_metas:
        members[conversation_id(m)].append(m)
    conversation_of = {m.session_id: conversation_id(m) for m in all_metas}
    committed = {conversation_of[c.session_id] for c in changes if c.session_id in conversation_of}

    project: set[str] = set(first_folder)
    for conv in committed:
        project.update(m.session_id for m in members[conv])
    by_id = {m.session_id: m for m in all_metas}
    for sid in project - scans.keys():
        scans[sid] = scan_session(by_id[sid])

    conversations: dict[str, float] = defaultdict(float)
    for sid in project:
        conversations[conversation_of[sid]] += scans[sid].credits
    credits_by_type = attribute(changes, dict(conversations), conversation_of)

    total = sum(scans[sid].credits for sid in project)

    cost_by_type: dict[str, float] = {}
    months: list[dict] | None = None
    cost_total: float | None = None
    if pricing is not None:
        usage = usage_by_month(all_metas)
        rates = monthly_rates(usage, pricing)
        project_credits: Counter[str] = Counter()
        conv_cost: dict[str, float] = defaultdict(float)
        for sid in project:
            for _, end, credits in scans[sid].runs:
                m = _month(end)
                project_credits[m] += credits
                conv_cost[conversation_of[sid]] += credits * rates.get(m, (0.0, 0.0))[1]
        cost_by_type = attribute(changes, dict(conv_cost), conversation_of)
        cost_total = sum(conv_cost.values())
        months = [
            {
                "month": m,
                "credits_all": round(c, 1),
                "bill": round(rates[m][0], 2),
                "price_per_credit": round(rates[m][1], 4),
                "credits_project": round(project_credits[m], 1),
                "cost_project": round(project_credits[m] * rates[m][1], 2),
            }
            for m, c in sorted(usage.items())
            if project_credits.get(m)
        ]
    types = Counter(c.type for c in changes)
    lines = Counter()
    for c in changes:
        lines[c.type] += c.lines
    days = sorted({_day(c.author_ms) for c in changes})
    n = len(changes)

    def pct(part: float, whole: float) -> float:
        return round(100 * part / whole, 1) if whole else 0.0

    rows = [
        {
            "type": t,
            "commits": types.get(t, 0),
            "commits_pct": pct(types.get(t, 0), n),
            "lines": lines.get(t, 0),
            "credits": round(credits_by_type.get(t, 0.0), 1),
            "credits_pct": pct(credits_by_type.get(t, 0.0), total),
            "cost": None if pricing is None else round(cost_by_type.get(t, 0.0), 2),
            "cost_pct": None if pricing is None else pct(cost_by_type.get(t, 0.0), cost_total or 0.0),
        }
        for t in sorted(set(types) | set(credits_by_type), key=lambda t: -credits_by_type.get(t, 0.0))
    ]
    linked = [c for c in changes if c.link]
    summary = {
        "repo": str(repo),
        "also_paths": [str(p) for p in roots[1:]],
        "author": author,
        "since": _day(since_ms),
        "credits_total": round(total, 1),
        "credits_no_commit": round(credits_by_type.get(NO_COMMIT, 0.0), 1),
        "sessions": len(project),
        "sessions_without_usage": sum(
            1 for sid in project if scans[sid].readable and not scans[sid].has_usage
        ),
        "sessions_unreadable": sum(1 for sid in project if not scans[sid].readable),
        "conversations": len(conversations),
        "conversations_with_commits": len(committed),
        "commits": n,
        "commits_linked": len(linked),
        "commits_linked_direct": sum(1 for c in linked if c.link == "direct"),
        "commits_linked_time": sum(1 for c in linked if c.link == "time"),
        "commits_unlinked": n - len(linked),
        "lines_counted": sum(c.lines for c in changes),
        "activity_days": len(days),
        "first_day": days[0] if days else None,
        "last_day": days[-1] if days else None,
        "pricing": None if pricing is None else {
            "plan_fee": pricing.plan_fee,
            "plan_credits": pricing.plan_credits,
            "addon_price": pricing.addon_price,
        },
        "cost_total": None if cost_total is None else round(cost_total, 2),
        "cost_no_commit": None if pricing is None else round(cost_by_type.get(NO_COMMIT, 0.0), 2),
        "months": months,
    }  # fmt: skip
    return RepoReport(summary, rows)
