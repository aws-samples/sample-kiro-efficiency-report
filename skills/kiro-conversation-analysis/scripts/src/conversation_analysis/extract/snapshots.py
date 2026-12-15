# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# SPDX-License-Identifier: MIT-0

"""Snapshot-aware file-change analysis.

Since the storage rework, a session directory carries a ``snapshots/`` tree of
content-addressed file snapshots:

    snapshots/<snapshotId>/
        .hash                       — content hash of the snapshotted file
        <workspace-relative-path>   — the file's content at that point in time

Each snapshot directory captures exactly one file. The same logical path is
snapshotted repeatedly as the session edits it, so the ordered sequence of
snapshots for a path is that file's edit history within the session. The
``.hash`` lets us collapse no-op re-snapshots (deduplicated content).

This module builds a per-file change summary and can produce a unified diff
between consecutive snapshots of a file — a capability the old execution-log
format could not support cleanly.
"""

from __future__ import annotations

import difflib
import logging
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class SnapshotVersion:
    """One captured version of a file."""

    snapshot_id: str
    content_hash: str
    file_path: Path  # absolute path to the snapshotted content
    mtime_ns: int  # snapshot directory mtime (ordering key)


@dataclass
class FileHistory:
    """The ordered snapshot history of a single workspace-relative file path."""

    relative_path: str
    versions: list[SnapshotVersion] = field(default_factory=list)

    @property
    def distinct_content_count(self) -> int:
        """Number of distinct content hashes (deduplicated re-snapshots)."""
        return len({v.content_hash for v in self.versions})

    @property
    def change_count(self) -> int:
        """Number of content transitions (distinct consecutive hashes)."""
        changes = 0
        prev: str | None = None
        for v in self.versions:
            if prev is not None and v.content_hash != prev:
                changes += 1
            prev = v.content_hash
        return changes


@dataclass
class SnapshotSummary:
    """Session-wide snapshot analysis."""

    total_snapshots: int
    files: list[FileHistory]  # sorted by change_count desc

    @property
    def files_touched(self) -> int:
        return len(self.files)


def _read_hash(snapshot_dir: Path) -> str:
    hash_file = snapshot_dir / ".hash"
    try:
        return hash_file.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _snapshotted_file(snapshot_dir: Path) -> Path | None:
    """Return the single content file inside a snapshot dir (excluding .hash)."""
    for p in snapshot_dir.rglob("*"):
        if p.is_file() and p.name != ".hash":
            return p
    return None


def analyze_snapshots(session_dir: Path) -> SnapshotSummary:
    """Build a per-file snapshot history for a session directory."""
    snapshots_root = session_dir / "snapshots"
    if not snapshots_root.is_dir():
        return SnapshotSummary(total_snapshots=0, files=[])

    histories: dict[str, FileHistory] = {}
    total = 0

    for snap_dir in snapshots_root.iterdir():
        if not snap_dir.is_dir():
            continue
        content_file = _snapshotted_file(snap_dir)
        if content_file is None:
            continue
        total += 1
        rel = content_file.relative_to(snap_dir).as_posix()
        try:
            mtime_ns = snap_dir.stat().st_mtime_ns
        except OSError:
            mtime_ns = 0

        version = SnapshotVersion(
            snapshot_id=snap_dir.name,
            content_hash=_read_hash(snap_dir),
            file_path=content_file,
            mtime_ns=mtime_ns,
        )
        histories.setdefault(rel, FileHistory(relative_path=rel)).versions.append(
            version
        )

    # Order each file's versions chronologically by snapshot mtime, with the
    # snapshot id as a stable tiebreaker (mtime is unreliable for checked-in
    # fixtures where git does not preserve modification times).
    for hist in histories.values():
        hist.versions.sort(key=lambda v: (v.mtime_ns, v.snapshot_id))

    files = sorted(
        histories.values(),
        key=lambda h: (-h.change_count, h.relative_path),
    )
    return SnapshotSummary(total_snapshots=total, files=files)


def diff_versions(a: SnapshotVersion, b: SnapshotVersion, context: int = 3) -> str:
    """Return a unified diff between two snapshot versions of a file."""
    try:
        a_lines = a.file_path.read_text(encoding="utf-8", errors="replace").splitlines(
            keepends=True
        )
        b_lines = b.file_path.read_text(encoding="utf-8", errors="replace").splitlines(
            keepends=True
        )
    except OSError as exc:
        logger.warning("Cannot diff snapshots: %s", exc)
        return ""

    diff = difflib.unified_diff(
        a_lines,
        b_lines,
        fromfile=f"{a.snapshot_id[:8]}",
        tofile=f"{b.snapshot_id[:8]}",
        n=context,
    )
    return "".join(diff)


def render_snapshot_markdown(summary: SnapshotSummary, top: int = 20) -> str:
    """Render a Markdown section summarizing file changes."""
    if summary.total_snapshots == 0:
        return ""

    lines = [
        "## File Changes",
        "",
        f"{summary.files_touched} files touched across "
        f"{summary.total_snapshots} snapshots.",
        "",
        "| File | Snapshots | Edits |",
        "| --- | ---: | ---: |",
    ]
    for hist in summary.files[:top]:
        lines.append(
            f"| {hist.relative_path} | {len(hist.versions)} | {hist.change_count} |"
        )
    if len(summary.files) > top:
        lines.append(f"| … ({len(summary.files) - top} more) | | |")
    lines.append("")
    return "\n".join(lines)
