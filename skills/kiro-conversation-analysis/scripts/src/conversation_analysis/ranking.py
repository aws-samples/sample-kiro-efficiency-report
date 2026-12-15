# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# SPDX-License-Identifier: MIT-0
"""Cross-session numbers: collect per-session stats, group them, sort them.

This module only reports numbers the session data records. It does not decide
what a group means: a "root" group is a conversation plus the workflow step
sessions whose ``rootConversationId`` points at it, nothing more.

Credits are each session's own usage and add up cleanly. Active time is the sum
of the agent's reported run times (never the wall-clock gaps between messages).
Sessions in a group can run at the same time, so a summed active time can
exceed the group's wall-clock span; the span can also be far larger than the
active time, because it includes idle time.

The "month" grouping is the one grouping that splits a session: each agent run
counts in the local calendar month in which it ended (the timestamp of its usage
record), so a session that ran across a month boundary contributes to both
months. Tool calls, sub-agents and peak context are recorded per session, not
per run, so month rows leave them empty.
"""

from __future__ import annotations

import csv
import io
import json
from collections import defaultdict
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Iterable

from . import session_store as _store
from .extract.metrics import extract_metrics

GROUP_BY_CHOICES = ("session", "root", "workflow", "workspace", "model", "month")
SORT_CHOICES = (
    "credits",
    "active-time",
    "span",
    "tool-calls",
    "sub-agents",
    "context",
)
FORMAT_CHOICES = ("table", "json", "csv")

# Column order shared by --format json and --format csv.
ROW_FIELDS = (
    "group_by",
    "key",
    "label",
    "sessions",
    "sessions_without_usage",
    "sessions_unreadable",
    "credits",
    "credits_own",
    "credits_linked",
    "active_ms_sum",
    "active_ms_own",
    "active_ms_linked",
    "first_ms",
    "last_ms",
    "span_ms",
    "tool_calls",
    "sub_agents",
    "peak_context_pct",
)


@dataclass
class SessionStats:
    """The numbers recorded for one session."""

    session_id: str
    title: str
    workspace: str
    model_id: str
    root_id: str | None
    workflow_id: str | None
    workflow_name: str
    created_ms: int
    modified_ms: int
    credits: float = 0.0
    active_ms: int = 0
    tool_calls: int = 0
    sub_agents: int = 0
    peak_context_pct: float | None = None
    has_usage: bool = False
    readable: bool = True
    # One (ended_ms, credits, elapsed_ms) per agent run; ended_ms is 0 when the
    # usage record carried no timestamp.
    runs: list[tuple[int, float, int]] = field(default_factory=list)

    @property
    def span_ms(self) -> int:
        return max(0, self.modified_ms - self.created_ms)


def collect_stats(meta: _store.SessionMeta) -> SessionStats:
    """Compute one session's numbers. A session that cannot be read is kept,
    flagged ``readable=False`` with zero values, so it is counted not dropped."""
    wf = _store.workflow_ref(meta)
    stats = SessionStats(
        session_id=meta.session_id,
        title=meta.title or "<untitled>",
        workspace=meta.workspace or "",
        model_id=meta.model_id or "",
        root_id=_store.root_conversation_id(meta),
        workflow_id=wf.workflow_id if wf else None,
        workflow_name=wf.workflow_name if wf else "",
        created_ms=meta.created_at_ms,
        modified_ms=meta.last_modified_ms or meta.created_at_ms,
    )
    try:
        sm = extract_metrics(meta.session_dir, meta.session_id)
    except Exception:  # noqa: BLE001 - one bad session must not abort a ranking
        stats.readable = False
        return stats
    stats.credits = sm.total_credits
    stats.active_ms = sm.total_active_ms
    stats.tool_calls = sum(t.call_count for t in sm.tool_usage)
    stats.sub_agents = len(sm.sub_agents)
    stats.peak_context_pct = sm.max_context_usage_percentage
    stats.has_usage = sm.total_turns > 0
    stats.runs = [
        (e.ended_ms or 0, e.total_credits, e.elapsed_ms or 0) for e in sm.executions
    ]
    return stats


def _month(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000).strftime("%Y-%m")


def split_by_month(stats: SessionStats) -> list[tuple[str, SessionStats]]:
    """The session's share of each month: (month, stats holding only the runs
    that ended in it). Credits and active time are the runs' own. The span runs
    from the first of those runs' start to the last one's end. Per-session counts
    (tool calls, sub-agents, peak context) are not split and are cleared.

    A session with no runs (no usage records, or unreadable) is placed whole in
    the month it was last modified, with zero credits, so it is still counted.
    Runs without a timestamp count in that month too."""
    fallback = _month(stats.modified_ms) if stats.modified_ms else "(no date)"
    if not stats.runs:
        return [(fallback, replace(stats, tool_calls=0, sub_agents=0, peak_context_pct=None))]
    by_month: dict[str, list[tuple[int, float, int]]] = defaultdict(list)
    for run in stats.runs:
        by_month[_month(run[0]) if run[0] else fallback].append(run)
    out = []
    for month, runs in by_month.items():
        ends = [end for end, _, _ in runs if end]
        starts = [end - elapsed for end, _, elapsed in runs if end]
        out.append(
            (
                month,
                replace(
                    stats,
                    credits=sum(c for _, c, _ in runs),
                    active_ms=sum(e for _, _, e in runs),
                    created_ms=min(starts) if starts else stats.created_ms,
                    modified_ms=max(ends) if ends else stats.modified_ms,
                    tool_calls=0,
                    sub_agents=0,
                    peak_context_pct=None,
                    runs=runs,
                ),
            )
        )
    return out


@dataclass
class Group:
    """Sessions that share a key under the chosen grouping."""

    group_by: str
    key: str
    label: str
    members: list[SessionStats] = field(default_factory=list)

    def _own(self) -> list[SessionStats]:
        """Members that are the root conversation itself (root grouping only)."""
        if self.group_by != "root":
            return []
        return [m for m in self.members if m.session_id == self.key]

    def _linked(self) -> list[SessionStats]:
        if self.group_by != "root":
            return []
        return [m for m in self.members if m.session_id != self.key]

    def to_row(self) -> dict:
        own, linked = self._own(), self._linked()
        is_root = self.group_by == "root"
        is_month = self.group_by == "month"
        first = min((m.created_ms for m in self.members), default=0)
        last = max((m.modified_ms for m in self.members), default=0)
        peaks = [m.peak_context_pct for m in self.members if m.peak_context_pct is not None]
        return {
            "group_by": self.group_by,
            "key": self.key,
            "label": self.label,
            "sessions": len(self.members),
            "sessions_without_usage": sum(
                1 for m in self.members if m.readable and not m.has_usage
            ),
            "sessions_unreadable": sum(1 for m in self.members if not m.readable),
            "credits": round(sum(m.credits for m in self.members), 4),
            "credits_own": round(sum(m.credits for m in own), 4) if is_root else None,
            "credits_linked": round(sum(m.credits for m in linked), 4) if is_root else None,
            "active_ms_sum": sum(m.active_ms for m in self.members),
            "active_ms_own": sum(m.active_ms for m in own) if is_root else None,
            "active_ms_linked": sum(m.active_ms for m in linked) if is_root else None,
            "first_ms": first,
            "last_ms": last,
            "span_ms": max(0, last - first),
            "tool_calls": None if is_month else sum(m.tool_calls for m in self.members),
            "sub_agents": None if is_month else sum(m.sub_agents for m in self.members),
            "peak_context_pct": max(peaks) if peaks else None,
        }


def _group_key(stats: SessionStats, group_by: str) -> tuple[str, str] | None:
    """(key, fallback label) for a session, or None when it has no such key."""
    if group_by == "session":
        return stats.session_id, stats.title
    if group_by == "root":
        return stats.root_id or stats.session_id, stats.title
    if group_by == "workflow":
        if stats.workflow_id is None:
            return None
        return stats.workflow_id, stats.workflow_name
    if group_by == "workspace":
        return stats.workspace or "(unknown workspace)", ""
    if group_by == "model":
        return stats.model_id or "(no model recorded)", ""
    if group_by == "month":
        return _month(stats.modified_ms) if stats.modified_ms else "(no date)", ""
    raise ValueError(f"unknown group-by: {group_by!r}")


def group_sessions(
    stats: Iterable[SessionStats],
    group_by: str,
    titles: dict[str, str] | None = None,
) -> tuple[list[Group], int]:
    """Group session stats. Returns (groups, number of sessions skipped).

    ``titles`` maps session id -> title for the whole store, so a root group can
    be labelled with its root conversation's title even when that session was
    filtered out of the selection. Only ``--group-by workflow`` skips sessions
    (those that are not workflow steps). Under ``--group-by month`` each session
    is first split into its per-month shares (``split_by_month``).
    """
    groups: dict[str, Group] = {}
    skipped = 0
    if group_by == "month":
        stats = [part for s in stats for _, part in split_by_month(s)]
    for s in stats:
        keyed = _group_key(s, group_by)
        if keyed is None:
            skipped += 1
            continue
        key, label = keyed
        group = groups.get(key)
        if group is None:
            if group_by == "root" and titles and key in titles:
                label = titles[key] or "<untitled>"
            elif group_by == "root" and s.root_id:
                label = "(root conversation not in store)"
            group = groups[key] = Group(group_by, key, label)
        group.members.append(s)
    return list(groups.values()), skipped


_SORT_FIELD = {
    "credits": "credits",
    "active-time": "active_ms_sum",
    "span": "span_ms",
    "tool-calls": "tool_calls",
    "sub-agents": "sub_agents",
    "context": "peak_context_pct",
}


def sort_rows(rows: list[dict], sort: str | None) -> list[dict]:
    """Largest first. Rows with no value for the metric sort last. ``None``
    keeps calendar order (oldest first), used for month rows by default."""
    if sort is None:
        return sorted(rows, key=lambda r: r["key"])
    field_name = _SORT_FIELD[sort]
    return sorted(
        rows,
        key=lambda r: (r[field_name] is not None, r[field_name] or 0),
        reverse=True,
    )


def rows_to_csv(rows: list[dict]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=ROW_FIELDS, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: ("" if row[k] is None else row[k]) for k in ROW_FIELDS})
    return buffer.getvalue()


def rows_to_json(rows: list[dict], *, group_by: str, sort: str, summary: dict) -> str:
    return json.dumps(
        {"group_by": group_by, "sort": sort, "summary": summary, "rows": rows},
        indent=2,
    )
