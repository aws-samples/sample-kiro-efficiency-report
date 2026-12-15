# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# SPDX-License-Identifier: MIT-0

"""Raw dump: copy a session directory to an output location for archival.

Since the 2026 storage rework, a Kiro session is already a self-contained
directory (session.json + messages.jsonl + sub-executions/ + snapshots/). There
is nothing to scan or reassemble — a dump is simply a recursive copy of that
directory, preserving the exact on-disk layout.

The extraction pipeline can read a session in place, so dumping is only needed
when you want a portable, point-in-time archive of a session.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from .session_store import SessionMeta

# Cursor files are volatile sync bookkeeping — not useful in an archive.
_SKIP_NAMES = frozenset({"publish.cursor", "publish-sub.cursor"})


def _count(path: Path, pattern: str) -> int:
    return sum(1 for _ in path.glob(pattern)) if path.is_dir() else 0


def dump_session(meta: SessionMeta, out_dir: Path) -> dict:
    """Copy the session directory to ``out_dir`` (lossless recursive copy).

    Returns a manifest dict summarizing what was copied. The output directory
    mirrors the source layout:

        <out_dir>/
            session.json
            messages.jsonl
            manifest.json          (added by this tool)
            sub-executions/*.jsonl
            snapshots/<hash>/...
    """
    src = meta.session_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if not src.is_dir():
        print(f"WARNING: session directory not found: {src}", file=sys.stderr)
        return {"session_id": meta.session_id, "error": "session_dir_missing"}

    def _ignore(_dir: str, names: list[str]) -> set[str]:
        return {n for n in names if n in _SKIP_NAMES}

    # dirs_exist_ok so re-dumping into an existing folder refreshes it.
    shutil.copytree(src, out_dir, dirs_exist_ok=True, ignore=_ignore)

    sub_dir = out_dir / "sub-executions"
    snapshots_dir = out_dir / "snapshots"
    messages_file = out_dir / "messages.jsonl"

    message_count = 0
    if messages_file.is_file():
        with messages_file.open(encoding="utf-8") as fh:
            message_count = sum(1 for line in fh if line.strip())

    manifest = {
        "session_id": meta.session_id,
        "title": meta.title,
        "agent_mode": meta.agent_mode,
        "created_at_ms": meta.created_at_ms,
        "workspace": meta.workspace,
        "workspace_hash": meta.workspace_hash,
        "schema_version": meta.schema_version,
        "data_model_version": meta.data_model_version,
        "files": {
            "session": "session.json",
            "messages": "messages.jsonl",
            "message_count": message_count,
            "sub_executions_dir": "sub-executions/",
            "sub_execution_count": _count(sub_dir, "*.jsonl"),
            "snapshots_dir": "snapshots/",
            "snapshot_count": _count(snapshots_dir, "*"),
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    return manifest
