# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# SPDX-License-Identifier: MIT-0

"""Adapter: parse the on-disk session JSONL into a normalized transcript model.

This is the ONE module (with `session_store.py`) that understands Kiro's
on-disk schema. Everything downstream — demux, extraction, metrics, rendering —
consumes the normalized model defined here. When Kiro changes its storage
format again, this file is the only place that needs to change.

On-disk shape (per line, in both messages.jsonl and sub-executions/*.jsonl):

    {"id": "...", "timestamp": "2026-08-30T01:13:54.926Z", "payload": {...}}

The wrapper carries the id and timestamp; `payload.type` discriminates the
record. See `_normalize_record` for the payload types handled.

Normalized model:

    Transcript
      ├── turns: list[Turn]              # user message → agent response spans
      ├── records: list[Record]          # every orchestrator record, in order
      ├── sub_executions: list[SubExecution]
      └── tombstones: list[Record]       # summarization/truncation markers

    SubExecution
      ├── sub_session_id, sub_agent_name, dispatch_prompt, status, ...
      └── records: list[Record]          # this sub-agent's own action stream

Each `Record` normalizes tool calls/results, assistant text, sub-agent
lifecycle, usage, and interactions into a uniform shape with a millisecond
timestamp so callers never touch the raw JSON.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Literal

logger = logging.getLogger(__name__)

RecordKind = Literal[
    "user",
    "assistant",
    "tool_call",
    "tool_result",
    "sub_agent_start",
    "sub_agent_complete",
    "turn_start",
    "turn_end",
    "usage_summary",
    "session_metadata",
    "steering_inclusion",
    "pending_interaction",
    "interaction_resolved",
    "hook_invoked",
    "session_event",
    "tombstone",
    "session_start",
    "agent_note",
    "model_route",
    "unknown",
]

# Map raw payload.type → normalized RecordKind. Types not listed pass through
# as "unknown" but retain their raw payload so nothing is silently dropped.
_TYPE_MAP: dict[str, RecordKind] = {
    "user": "user",
    "assistant": "assistant",
    "tool_call": "tool_call",
    "tool_result": "tool_result",
    "sub_agent_start": "sub_agent_start",
    "sub_agent_complete": "sub_agent_complete",
    "turn_start": "turn_start",
    "turn_end": "turn_end",
    "usage_summary": "usage_summary",
    "session_metadata": "session_metadata",
    "steering_inclusion": "steering_inclusion",
    "pending_interaction": "pending_interaction",
    "interaction_resolved": "interaction_resolved",
    "ContextualHookInvoked": "hook_invoked",
    "session_event": "session_event",
    "tombstone": "tombstone",
    "session_start": "session_start",
    "agent_note": "agent_note",
    "model_route": "model_route",
}


@dataclass
class Record:
    """A single normalized transcript record.

    Only the fields relevant to the record kind are populated; the rest stay
    at their defaults. `payload` retains the raw dict for anything not lifted
    into a typed field.
    """

    record_id: str
    timestamp_ms: int
    kind: RecordKind
    raw_type: str

    # Text content (user / assistant / tool_result content)
    text: str = ""

    # Tool call / result
    tool_call_id: str | None = None
    tool_name: str | None = None
    action_type: str | None = None
    tool_args: dict = field(default_factory=dict)
    tool_success: bool | None = None
    duration_ms: int | None = None

    # Sub-agent lifecycle
    sub_session_id: str | None = None
    sub_agent_name: str | None = None
    error_message: str | None = None
    status: str | None = None

    # Misc typed extras (turn stop reason, metadata key/value, hook name, etc.)
    extra: dict = field(default_factory=dict)

    payload: dict = field(default_factory=dict, repr=False)

    @property
    def is_error(self) -> bool:
        """True if this record represents a failure."""
        if self.kind == "tool_result":
            return self.tool_success is False
        if self.kind == "sub_agent_complete":
            return self.status is not None and self.status != "success"
        return False


@dataclass
class SubExecution:
    """A single sub-agent's action stream (one sub-executions/<id>.jsonl file).

    ``timed_out`` is set when the orchestrator reports that the sub-agent hit
    its time limit. ``open_question`` holds the text of a question the agent
    asked the person (a ``user_input`` interaction in the parent run) that was
    still unanswered when the sub-agent timed out: the sub-agent was waiting on
    the person rather than working.
    """

    sub_session_id: str
    sub_agent_name: str | None
    dispatch_prompt: str | None
    parent_execution_id: str | None
    status: Literal["completed", "aborted", "unknown"]
    response: str | None
    error_message: str | None
    records: list[Record]
    first_timestamp_ms: int | None
    last_timestamp_ms: int | None
    overlapping_sub_session_ids: list[str] = field(default_factory=list)
    started_ms: int | None = None  # orchestrator's sub_agent_start record
    ended_ms: int | None = None  # orchestrator's sub_agent_complete record
    timed_out: bool = False
    open_question: str | None = None
    open_question_since_ms: int | None = None


@dataclass
class Turn:
    """A user message paired with the span of records that answered it.

    ``is_human`` is False for records the IDE writes into the user role on the
    person's behalf: workflow events, workflow step outputs, notifications and
    empty turns.
    """

    user_message: str
    timestamp_ms: int
    record_start_index: int  # index into Transcript.records
    record_end_index: int  # exclusive
    is_human: bool = True


RunOutcome = Literal["completed", "infrastructure", "stopped"]


@dataclass
class Run:
    """One agent run, closed by a ``usage_summary`` record.

    ``status`` is the recorded value (success / failed / aborted).
    ``interruption_markers`` counts tool results in the run that report a
    stalled model stream or a tool interrupted by losing the host process.
    """

    execution_id: str | None
    record_index: int
    end_ms: int
    elapsed_ms: int | None
    status: str | None
    request_count: int | None
    credits: float
    interruption_markers: int = 0
    recoveries: list[str] = field(default_factory=list)

    @property
    def start_ms(self) -> int:
        return self.end_ms - (self.elapsed_ms or 0)

    @property
    def outcome(self) -> RunOutcome:
        """What ended the run.

        ``infrastructure``: the run failed (network, stalled stream, a request
        that never reached the model) or was aborted by losing the host process.
        ``stopped``: aborted with no interruption marker, which is the person
        pressing stop. ``completed``: everything else.
        """
        if self.status == "failed":
            return "infrastructure"
        if self.status == "aborted":
            return "infrastructure" if self.interruption_markers else "stopped"
        return "completed"


@dataclass
class Transcript:
    """The fully normalized session transcript."""

    session_id: str
    records: list[Record]
    sub_executions: list[SubExecution]
    turns: list[Turn]
    tombstones: list[Record] = field(default_factory=list)
    parse_failures: list[str] = field(default_factory=list)
    runs: list[Run] = field(default_factory=list)

    @property
    def sub_executions_by_id(self) -> dict[str, SubExecution]:
        return {s.sub_session_id: s for s in self.sub_executions}

    @property
    def human_turns(self) -> list[Turn]:
        return [t for t in self.turns if t.is_human]

    def runs_started_in(self, turn_index: int, until_ms: int | None = None) -> list[Run]:
        """Runs that started at or after turn ``turn_index`` and before ``until_ms``.

        ``until_ms`` defaults to the next human turn's timestamp.
        """
        start = self.turns[turn_index].timestamp_ms
        nxt = until_ms
        if nxt is None:
            nxt = next(
                (t.timestamp_ms for t in self.turns[turn_index + 1:] if t.is_human), None
            )
        return [
            r
            for r in self.runs
            if r.start_ms + RUN_START_TOLERANCE_MS >= start
            and (nxt is None or r.start_ms < nxt)
        ]


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def _parse_ts_ms(value: Any) -> int:
    """Parse an ISO 8601 wrapper timestamp into epoch milliseconds."""
    if value is None:
        return 0
    if isinstance(value, (int, float)):
        return int(value)
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp() * 1000)
    except (ValueError, TypeError):
        return 0


def _content_to_text(content: Any) -> str:
    """Flatten a content field (string, or list of text blocks) into text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                parts.append(block.get("text", ""))
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts)
    if content is None:
        return ""
    return str(content)


def _as_list(value: Any) -> list:
    """A list field, accepting one stored JSON-encoded as a string."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return []
    return value if isinstance(value, list) else []


# Tool-result text the IDE writes when a run lost its model stream or its host
# process. A run carrying either ended for an infrastructure reason.
_INTERRUPTION_MARKERS = (
    "Model stream stalled",
    "This tool was interrupted before it reported a result",
)

# A run's start (end minus elapsed) is compared with user-message times; allow
# for the small lag between a message and the run starting.
RUN_START_TOLERANCE_MS = 2_000


def is_interruption_marker(text: str) -> bool:
    return any(m in text for m in _INTERRUPTION_MARKERS)


def is_human_message(rec: Record, session_has_tags: bool) -> bool:
    """True when a user-role record is something a person typed.

    A person's prompt carries a ``prompt_``-prefixed message tag. Workflow
    events and step outputs carry ``source: "steer"``; notifications carry
    neither. In sessions with no tagged record at all, everything except
    ``steer`` records and empty text counts as human.
    """
    if rec.kind != "user":
        return False
    tag = rec.extra.get("message_tag")
    if session_has_tags:
        return isinstance(tag, str) and tag.startswith("prompt_")
    return rec.extra.get("source") != "steer" and bool(rec.text.strip())


def _normalize_record(raw: dict) -> Record:
    """Normalize one raw ``{id, timestamp, payload}`` line into a Record."""
    payload = raw.get("payload") or {}
    raw_type = payload.get("type", "")
    kind = _TYPE_MAP.get(raw_type, "unknown")

    rec = Record(
        record_id=raw.get("id", ""),
        timestamp_ms=_parse_ts_ms(raw.get("timestamp")),
        kind=kind,
        raw_type=raw_type,
        payload=payload,
    )
    rec.extra["execution_id"] = payload.get("executionId")

    if kind in ("user", "assistant"):
        rec.text = _content_to_text(payload.get("content"))
        if kind == "assistant":
            rec.extra["operation_type"] = payload.get("operationType")
        else:
            meta = payload.get("_meta") if isinstance(payload.get("_meta"), dict) else {}
            kiro = meta.get("kiro") if isinstance(meta.get("kiro"), dict) else {}
            rec.extra["message_tag"] = kiro.get("userMessageTag")
            rec.extra["source"] = payload.get("source")

    elif kind == "tool_call":
        rec.tool_call_id = payload.get("toolCallId")
        rec.tool_name = payload.get("toolName")
        rec.action_type = payload.get("actionType")
        args = payload.get("args")
        rec.tool_args = args if isinstance(args, dict) else {}
        rec.status = payload.get("status")
        rec.text = payload.get("title", "") or ""

    elif kind == "tool_result":
        rec.tool_call_id = payload.get("toolCallId")
        rec.tool_success = payload.get("success")
        rec.duration_ms = payload.get("durationMs")
        rec.text = _content_to_text(payload.get("content"))

    elif kind == "sub_agent_start":
        rec.sub_session_id = payload.get("subSessionId")
        rec.sub_agent_name = payload.get("subAgentName")
        rec.text = payload.get("prompt", "") or ""
        rec.extra["explanation"] = payload.get("explanation")
        rec.extra["parent_execution_id"] = payload.get("parentExecutionId")

    elif kind == "sub_agent_complete":
        rec.sub_session_id = payload.get("subSessionId")
        rec.status = payload.get("status")
        rec.error_message = payload.get("errorMessage")
        rec.text = payload.get("response", "") or ""

    elif kind == "turn_end":
        rec.extra["stop_reason"] = payload.get("stopReason")

    elif kind == "session_metadata":
        rec.extra["key"] = payload.get("key")
        rec.extra["value"] = payload.get("value")

    elif kind == "usage_summary":
        rec.extra["prompt_turn_summaries"] = _as_list(payload.get("promptTurnSummaries"))
        rec.extra["elapsed_time"] = payload.get("elapsedTime")
        rec.extra["recoveries"] = [str(x) for x in _as_list(payload.get("recoveries"))]
        rec.status = payload.get("status")

    elif kind == "steering_inclusion":
        rec.extra["documents"] = payload.get("documents", [])

    elif kind == "pending_interaction":
        rec.tool_call_id = payload.get("toolCallId")
        rec.text = payload.get("question", "") or ""
        rec.extra["interaction_type"] = payload.get("interactionType")
        rec.extra["options"] = payload.get("options", [])

    elif kind == "interaction_resolved":
        rec.tool_call_id = payload.get("toolCallId")
        rec.extra["outcome"] = payload.get("outcome")
        rec.extra["selected_option"] = payload.get("selectedOption")

    elif kind == "hook_invoked":
        rec.text = payload.get("name", "") or ""
        rec.status = payload.get("status")
        rec.extra["hook_id"] = payload.get("hookId")
        rec.extra["hook_action_type"] = payload.get("hookActionType")

    elif kind == "session_event":
        rec.extra["category"] = payload.get("category")
        rec.extra["context"] = payload.get("context", {})

    elif kind == "tombstone":
        rec.extra["tombstone_kind"] = payload.get("kind")
        rec.extra["effective_from_message_id"] = payload.get("effectiveFromMessageId")
        rec.extra["metadata"] = payload.get("metadata", {})

    return rec


def _iter_jsonl(path: Path, parse_failures: list[str]) -> Iterator[dict]:
    """Yield parsed JSON objects from a JSONL file, line by line (streaming)."""
    try:
        with path.open(encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    parse_failures.append(f"{path.name}:{lineno}")
    except OSError as exc:
        logger.warning("Cannot read %s: %s", path, exc)
        parse_failures.append(path.name)


def _load_records(path: Path, parse_failures: list[str]) -> list[Record]:
    if not path.is_file():
        return []
    return [_normalize_record(raw) for raw in _iter_jsonl(path, parse_failures)]


def _timestamp_bounds(records: list[Record]) -> tuple[int | None, int | None]:
    ts = [r.timestamp_ms for r in records if r.timestamp_ms]
    if not ts:
        return None, None
    return min(ts), max(ts)


def _build_sub_execution(
    sub_session_id: str,
    start_record: Record | None,
    complete_record: Record | None,
    records: list[Record],
) -> SubExecution:
    """Assemble a SubExecution from its own records plus the orchestrator's
    start/complete lifecycle records."""
    first_ts, last_ts = _timestamp_bounds(records)

    status: Literal["completed", "aborted", "unknown"] = "unknown"
    response = None
    error_message = None
    if complete_record is not None:
        response = complete_record.text or None
        error_message = complete_record.error_message
        status = "completed" if complete_record.status == "success" else "aborted"

    return SubExecution(
        sub_session_id=sub_session_id,
        sub_agent_name=(start_record.sub_agent_name if start_record else None),
        dispatch_prompt=(start_record.text if start_record else None),
        parent_execution_id=(
            start_record.extra.get("parent_execution_id") if start_record else None
        ),
        status=status,
        response=response,
        error_message=error_message,
        records=records,
        first_timestamp_ms=first_ts,
        last_timestamp_ms=last_ts,
    )


def _detect_overlaps(subs: list[SubExecution]) -> None:
    """Populate overlapping_sub_session_ids for temporally overlapping sub-agents."""
    for i, a in enumerate(subs):
        if a.first_timestamp_ms is None or a.last_timestamp_ms is None:
            continue
        for j, b in enumerate(subs):
            if i == j or b.first_timestamp_ms is None or b.last_timestamp_ms is None:
                continue
            if (
                a.first_timestamp_ms < b.last_timestamp_ms
                and b.first_timestamp_ms < a.last_timestamp_ms
                and b.sub_session_id not in a.overlapping_sub_session_ids
            ):
                a.overlapping_sub_session_ids.append(b.sub_session_id)


def _build_turns(records: list[Record]) -> list[Turn]:
    """Pair each user message with the span of records up to the next user message."""
    user_indices = [i for i, r in enumerate(records) if r.kind == "user"]
    has_tags = any(records[i].extra.get("message_tag") for i in user_indices)
    turns: list[Turn] = []
    for n, start in enumerate(user_indices):
        end = user_indices[n + 1] if n + 1 < len(user_indices) else len(records)
        turns.append(
            Turn(
                user_message=records[start].text,
                timestamp_ms=records[start].timestamp_ms,
                record_start_index=start,
                record_end_index=end,
                is_human=is_human_message(records[start], has_tags),
            )
        )
    return turns


def _build_runs(records: list[Record]) -> list[Run]:
    """One Run per usage_summary, with the interruption markers of its tool results."""
    markers: dict[str, int] = {}
    for r in records:
        if r.kind == "tool_result" and is_interruption_marker(r.text):
            key = r.extra.get("execution_id") or ""
            markers[key] = markers.get(key, 0) + 1
    runs: list[Run] = []
    for i, r in enumerate(records):
        if r.kind != "usage_summary":
            continue
        reported = r.extra.get("elapsed_time")
        raw_ids = r.payload.get("requestIds")
        request_ids = _as_list(raw_ids) if raw_ids is not None else None
        exec_id = r.extra.get("execution_id")
        runs.append(
            Run(
                execution_id=exec_id,
                record_index=i,
                end_ms=r.timestamp_ms,
                elapsed_ms=int(reported) if isinstance(reported, (int, float)) else None,
                status=r.status,
                request_count=None if request_ids is None else len(request_ids),
                credits=sum(
                    float(s.get("usage", 0) or 0)
                    for s in r.extra.get("prompt_turn_summaries") or []
                    if isinstance(s, dict)
                ),
                interruption_markers=markers.get(exec_id or "", 0),
                recoveries=list(r.extra.get("recoveries") or []),
            )
        )
    return runs


_TIMEOUT_TEXT = "timed out after"


def _link_subagent_timeouts(
    records: list[Record],
    starts: dict[str, Record],
    completes: dict[str, Record],
    subs: list[SubExecution],
) -> None:
    """Mark timed-out sub-agents and the unanswered question they were waiting on.

    The question is recorded in the orchestrator stream under the parent run's
    execution id, not under the sub-agent, so it is matched by that id and by
    falling between the sub-agent's start and its timeout.
    """
    # When each interaction was answered. A question answered only after the
    # timeout was still open when the sub-agent ran out of time.
    resolved_at: dict[str | None, int] = {}
    for r in records:
        if r.kind == "interaction_resolved":
            resolved_at.setdefault(r.tool_call_id, r.timestamp_ms)
    for sub in subs:
        start = starts.get(sub.sub_session_id)
        done = completes.get(sub.sub_session_id)
        sub.started_ms = start.timestamp_ms if start else None
        sub.ended_ms = done.timestamp_ms if done else None
        # A completed sub-agent's own summary can mention timeouts (of tests,
        # say), so only an error completion whose text is the timeout notice counts.
        if done is None or done.status == "success" or _TIMEOUT_TEXT not in (done.text or ""):
            continue
        sub.timed_out = True
        parent = sub.parent_execution_id or done.payload.get("parentExecutionId")
        lo = sub.started_ms or sub.first_timestamp_ms or 0
        open_questions = [
            r
            for r in records
            if r.kind == "pending_interaction"
            and r.extra.get("interaction_type") == "user_input"
            and resolved_at.get(r.tool_call_id, done.timestamp_ms + 1) > done.timestamp_ms
            and lo <= r.timestamp_ms <= done.timestamp_ms
            and (parent is None or r.extra.get("execution_id") in (parent, None))
        ]
        if open_questions:
            q = open_questions[-1]
            sub.open_question = q.text
            sub.open_question_since_ms = q.timestamp_ms


def load_transcript(session_dir: Path, session_id: str | None = None) -> Transcript:
    """Load and normalize a session directory into a Transcript.

    Reads ``messages.jsonl`` (orchestrator) and every
    ``sub-executions/<subSessionId>.jsonl`` (one per sub-agent), linking them
    via the ``sub_agent_start``/``sub_agent_complete`` lifecycle records in the
    orchestrator stream. Sub-agent files with no lifecycle record in the
    orchestrator stream are still included (best effort).
    """
    parse_failures: list[str] = []

    # Orchestrator stream
    records = _load_records(session_dir / "messages.jsonl", parse_failures)

    # Lifecycle records index sub-agent start/complete by subSessionId
    starts: dict[str, Record] = {}
    completes: dict[str, Record] = {}
    for r in records:
        if r.kind == "sub_agent_start" and r.sub_session_id:
            starts[r.sub_session_id] = r
        elif r.kind == "sub_agent_complete" and r.sub_session_id:
            completes[r.sub_session_id] = r

    # Sub-executions: one file per sub-agent, filename == subSessionId
    sub_dir = session_dir / "sub-executions"
    sub_executions: list[SubExecution] = []
    seen_ids: set[str] = set()
    if sub_dir.is_dir():
        for sub_file in sorted(sub_dir.glob("*.jsonl")):
            sub_id = sub_file.stem
            seen_ids.add(sub_id)
            sub_records = _load_records(sub_file, parse_failures)
            sub_executions.append(
                _build_sub_execution(
                    sub_id, starts.get(sub_id), completes.get(sub_id), sub_records
                )
            )

    # Sub-agents referenced in the orchestrator stream but missing a file
    for sub_id, start in starts.items():
        if sub_id not in seen_ids:
            sub_executions.append(
                _build_sub_execution(sub_id, start, completes.get(sub_id), [])
            )

    _detect_overlaps(sub_executions)
    _link_subagent_timeouts(records, starts, completes, sub_executions)

    turns = _build_turns(records)
    tombstones = [r for r in records if r.kind == "tombstone"]

    return Transcript(
        session_id=session_id or session_dir.name,
        records=records,
        sub_executions=sub_executions,
        turns=turns,
        tombstones=tombstones,
        parse_failures=parse_failures,
        runs=_build_runs(records),
    )
