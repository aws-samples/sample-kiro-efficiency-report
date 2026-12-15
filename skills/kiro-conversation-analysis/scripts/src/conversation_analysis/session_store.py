# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# SPDX-License-Identifier: MIT-0

"""Discover and resolve Kiro sessions in the on-disk session store.

As of the 2026 storage rework, Kiro persists each chat/agent session as a
self-contained directory on the filesystem:

    ~/.kiro/sessions/<workspaceHash>/<sessionId>/
        session.json            — session metadata (title, agentMode, timestamps, ...)
        messages.jsonl          — orchestrator transcript, one JSON record per line
        sub-executions/
            <subSessionId>.jsonl — one file per sub-agent, same record shape
        snapshots/<hash>/...     — content-addressed file snapshots
        *.cursor                 — sync cursors (ignored)

This module ONLY handles discovery and metadata parsing of `session.json`.
Transcript parsing lives in `transcript.py`. Together they are the only two
modules that understand the on-disk layout; everything downstream consumes the
normalized model.

Version gating: `session.json` carries `schemaVersion` and `dataModelVersion`.
If a session declares a data model version this reader has not been validated
against, we surface it loudly rather than silently returning nothing (the pre-
rework failure mode was "No sessions found", which masked a format change).
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# Store location
# ---------------------------------------------------------------------------

SESSIONS_ROOT = Path.home() / ".kiro" / "sessions"

# Directory names under SESSIONS_ROOT that are not per-workspace session
# collections (reserved buckets used by Kiro for non-workspace sessions).
_RESERVED_BUCKETS = frozenset({"_global", "cli"})

# The data model version(s) this reader has been validated against. Sessions
# with a higher version are still read (best effort) but a warning is emitted.
SUPPORTED_DATA_MODEL_VERSION = 1


@dataclass
class SessionMeta:
    """Metadata for a single session, parsed from `session.json`.

    `session_dir` is the self-contained session directory; the transcript
    reader consumes it directly (there is no separate execution-log scan).
    """

    session_id: str
    title: str
    agent_mode: str  # e.g. "spec", "vibe"
    workspace: str  # first entry of workspacePaths
    created_at_ms: int  # epoch ms
    last_modified_ms: int  # epoch ms
    model_id: str
    status: str
    description: str
    schema_version: str
    data_model_version: int
    session_dir: Path
    workspace_hash: str
    raw: dict = field(default_factory=dict, repr=False)

    @property
    def created_at(self) -> datetime:
        return datetime.fromtimestamp(self.created_at_ms / 1000, tz=timezone.utc)

    @property
    def last_modified_at(self) -> datetime:
        """Last-modified timestamp; falls back to created when unset (0)."""
        ms = self.last_modified_ms or self.created_at_ms
        return datetime.fromtimestamp(ms / 1000, tz=timezone.utc)

    @property
    def session_json(self) -> Path:
        return self.session_dir / "session.json"

    @property
    def messages_file(self) -> Path:
        return self.session_dir / "messages.jsonl"

    @property
    def sub_executions_dir(self) -> Path:
        return self.session_dir / "sub-executions"

    @property
    def snapshots_dir(self) -> Path:
        return self.session_dir / "snapshots"


def _parse_iso_ms(value: str | int | None) -> int:
    """Parse an ISO 8601 timestamp (or epoch ms) into epoch milliseconds."""
    if value is None:
        return 0
    if isinstance(value, (int, float)):
        return int(value)
    try:
        # Handle trailing Z and fractional seconds
        text = value.replace("Z", "+00:00")
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp() * 1000)
    except (ValueError, TypeError):
        return 0


def _load_session_meta(session_json: Path) -> SessionMeta | None:
    """Parse a single `session.json` into SessionMeta, or None if unreadable."""
    try:
        data = json.loads(session_json.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None

    session_id = data.get("id") or data.get("sessionId") or ""
    if not session_id:
        return None

    workspace_paths = data.get("workspacePaths") or data.get("rootPaths") or []
    workspace = workspace_paths[0] if workspace_paths else ""

    data_model_version = int(data.get("dataModelVersion", 0) or 0)
    if data_model_version > SUPPORTED_DATA_MODEL_VERSION:
        print(
            f"WARNING: session {session_id} has dataModelVersion "
            f"{data_model_version} > supported {SUPPORTED_DATA_MODEL_VERSION}; "
            "reader may be out of date.",
            file=sys.stderr,
        )

    return SessionMeta(
        session_id=session_id,
        title=data.get("title", ""),
        agent_mode=data.get("agentMode", ""),
        workspace=workspace,
        created_at_ms=_parse_iso_ms(data.get("createdAt")),
        last_modified_ms=_parse_iso_ms(data.get("lastModifiedAt")),
        model_id=data.get("modelId", ""),
        status=data.get("status", ""),
        description=data.get("description", ""),
        schema_version=str(data.get("schemaVersion", "")),
        data_model_version=data_model_version,
        session_dir=session_json.parent,
        workspace_hash=session_json.parent.parent.name,
        raw=data,
    )


_WHITESPACE_RE = re.compile(r"\s+")


def _content_to_text(content: object) -> str:
    """Flatten a user-message content field into plain text.

    Content is either a string or a list of blocks (``{"text": ...}`` dicts or
    bare strings), mirroring ``transcript._content_to_text``. Duplicated here so
    reading the first prompt needs no full-transcript parse.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                parts.append(str(block.get("text", "")))
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts)
    if content is None:
        return ""
    return str(content)


def first_user_prompt(meta: SessionMeta) -> str:
    """Return the session's first user message, whitespace-collapsed to one line.

    Streams ``messages.jsonl`` and returns the text of the first record whose
    ``payload.type == "user"`` — the opening prompt — with runs of whitespace
    (including newlines) collapsed to single spaces so it renders on one line.
    Returns ``""`` when the file is absent/unreadable or has no user record.

    Cheap by design: reads only up to the first user line, never loading the
    whole transcript or the sub-executions. Malformed lines are skipped.
    """
    messages_file = meta.messages_file
    if not messages_file.is_file():
        return ""
    try:
        with messages_file.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    raw = json.loads(line)
                except json.JSONDecodeError:
                    continue
                payload = raw.get("payload") or {}
                if payload.get("type") == "user":
                    text = _content_to_text(payload.get("content"))
                    return _WHITESPACE_RE.sub(" ", text).strip()
    except OSError:
        return ""
    return ""


def sub_execution_count(meta: SessionMeta) -> int:
    """Number of sub-agent streams in the session (``sub-executions/*.jsonl``).

    A positive count means the session dispatched sub-agents, so the analytically
    interesting detail lives in those sub-conversations (the orchestrator only
    sees a summary). Cheap: a directory glob, no parsing. Returns 0 when the
    directory is absent.
    """
    sub_dir = meta.sub_executions_dir
    if not sub_dir.is_dir():
        return 0
    return sum(1 for _ in sub_dir.glob("*.jsonl"))


def root_conversation_id(meta: SessionMeta) -> str | None:
    """Id of the conversation that launched this session, or None.

    Workflow step sessions record the conversation that started the workflow
    in ``rootConversationId``. The link is one-way: the root session does not
    list its children.
    """
    value = (meta.raw or {}).get("rootConversationId")
    return value if isinstance(value, str) and value else None


@dataclass
class WorkflowRef:
    """The workflow run a step session belongs to (``_meta.kiro.workflow``)."""

    workflow_id: str
    workflow_name: str
    node_id: str


def workflow_ref(meta: SessionMeta) -> WorkflowRef | None:
    """Workflow run this session is a step of, or None for any other session."""
    kiro = ((meta.raw or {}).get("_meta") or {}).get("kiro") or {}
    wf = kiro.get("workflow") if isinstance(kiro, dict) else None
    if not isinstance(wf, dict) or not wf.get("workflowId"):
        return None
    return WorkflowRef(
        workflow_id=str(wf["workflowId"]),
        workflow_name=str(wf.get("workflowName") or ""),
        node_id=str(wf.get("nodeId") or ""),
    )


@dataclass
class SubAgentDispatch:
    """A sub-agent's dispatch, read from an orchestrator ``sub_agent_start``."""

    sub_session_id: str
    sub_agent_name: str
    prompt: str  # whitespace-collapsed to one line


def sub_agent_dispatches(meta: SessionMeta) -> list[SubAgentDispatch]:
    """Dispatch prompts for each sub-agent, in orchestrator-dispatch order.

    Streams ``messages.jsonl`` and lifts every ``sub_agent_start`` record's
    dispatch ``prompt`` (with its ``subSessionId`` / ``subAgentName``), the
    prompt whitespace-collapsed to one line. This is the sub-agent analogue of
    :func:`first_user_prompt`. Returns ``[]`` when the file is absent/unreadable
    or the session dispatched no sub-agents. Malformed lines are skipped.
    """
    messages_file = meta.messages_file
    if not messages_file.is_file():
        return []
    out: list[SubAgentDispatch] = []
    try:
        with messages_file.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    raw = json.loads(line)
                except json.JSONDecodeError:
                    continue
                payload = raw.get("payload") or {}
                if payload.get("type") != "sub_agent_start":
                    continue
                prompt = _content_to_text(payload.get("prompt"))
                out.append(
                    SubAgentDispatch(
                        sub_session_id=str(payload.get("subSessionId", "")),
                        sub_agent_name=str(payload.get("subAgentName", "")),
                        prompt=_WHITESPACE_RE.sub(" ", prompt).strip(),
                    )
                )
    except OSError:
        return []
    return out


_DURATION_RE = re.compile(r"^\s*(\d+)\s*([mhdw])\s*$", re.IGNORECASE)
_DURATION_UNIT_MS = {
    "m": 60_000,
    "h": 3_600_000,
    "d": 86_400_000,
    "w": 604_800_000,
}


def parse_time_spec(spec: str, *, now_ms: int | None = None) -> int:
    """Resolve a time spec to an epoch-ms bound.

    Two forms:

    - **Relative duration** ``<N><unit>`` where unit is ``m``/``h``/``d``/``w``
      (minutes/hours/days/weeks; unit required, case-insensitive) → interpreted
      as "now − that duration". So ``30m`` means the moment 30 minutes ago.
    - **Absolute datetime**, ISO 8601 (``2026-09-13`` or ``2026-09-13T22:00``,
      optionally with seconds / a ``Z``/offset). A naive value is taken as local
      time (matching how ``list`` prints timestamps).

    ``now_ms`` overrides "now" (for testing). Raises ``ValueError`` on an
    unparseable spec so the CLI can report it cleanly.
    """
    text = (spec or "").strip()
    if not text:
        raise ValueError("empty time spec")

    now = now_ms if now_ms is not None else int(datetime.now(tz=timezone.utc).timestamp() * 1000)

    m = _DURATION_RE.match(text)
    if m:
        value = int(m.group(1))
        unit = m.group(2).lower()
        return now - value * _DURATION_UNIT_MS[unit]

    # Absolute datetime. Accept a trailing Z; treat naive as local time.
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(
            f"unrecognized time spec {spec!r}: expected a duration like "
            "'30m', '2h', '3d', '1w' or an ISO datetime like '2026-09-13' "
            "or '2026-09-13T22:00'"
        ) from exc
    if dt.tzinfo is None:
        dt = dt.astimezone()  # interpret naive input as local time
    return int(dt.timestamp() * 1000)


def list_all_sessions(sessions_root: Path | None = None) -> list[SessionMeta]:
    """List every session across all workspace buckets, oldest first.

    Scans ``<root>/<workspaceHash>/<sessionId>/session.json``. Reserved buckets
    (``_global``, ``cli``) are skipped. Directories without a readable
    ``session.json`` (legacy or partial) are ignored.
    """
    root = sessions_root or SESSIONS_ROOT
    if not root.is_dir():
        return []

    out: list[SessionMeta] = []
    for ws_dir in root.iterdir():
        if not ws_dir.is_dir() or ws_dir.name in _RESERVED_BUCKETS:
            continue
        for sess_dir in ws_dir.iterdir():
            if not sess_dir.is_dir():
                continue
            session_json = sess_dir / "session.json"
            if not session_json.is_file():
                continue
            meta = _load_session_meta(session_json)
            if meta is not None:
                out.append(meta)

    out.sort(key=lambda s: s.created_at_ms)
    return out


def select_session(sessions: list[SessionMeta], selector: str) -> SessionMeta:
    """Resolve a selector to a single session.

    Priority:
    1. "latest" → most recently created
    2. Exact session id match (with or without the ``sess_`` prefix)
    3. Session id prefix (unique) — matched against the full id and the
       ``sess_``-stripped id, so the short ids printed by ``list`` round-trip
    4. Title substring, case-insensitive (unique)

    Raises SystemExit with a helpful listing when a selector is ambiguous or
    matches nothing.
    """
    if not sessions:
        raise SystemExit("No sessions found.")

    if selector == "latest":
        return sessions[-1]

    # Exact id (allow the caller to omit the sess_ prefix)
    for s in sessions:
        if s.session_id == selector or s.session_id == f"sess_{selector}":
            return s

    # Id prefix. Match against both the full id and the sess_-stripped id so
    # that the short ids printed by `list` (which drop the sess_ prefix) can be
    # fed straight back in as selectors.
    matches = [
        s
        for s in sessions
        if s.session_id.startswith(selector)
        or s.session_id.removeprefix("sess_").startswith(selector)
    ]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise SystemExit(
            f"Selector {selector!r} matches multiple session ids:\n"
            + "\n".join(f"  {m.session_id}  {m.title}" for m in matches)
        )

    # Title substring
    needle = selector.lower()
    matches = [s for s in sessions if needle in s.title.lower()]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise SystemExit(
            f"Selector {selector!r} matches multiple titles:\n"
            + "\n".join(f"  {m.session_id}  {m.title}" for m in matches)
        )

    raise SystemExit(f"No session matches {selector!r}")
