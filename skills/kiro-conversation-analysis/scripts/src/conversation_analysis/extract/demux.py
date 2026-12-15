# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# SPDX-License-Identifier: MIT-0

"""Adapt the normalized transcript into the per-sub-agent shape the pipeline expects.

Since the storage rework, the IDE already separates the orchestrator stream
(``messages.jsonl``) from each sub-agent (``sub-executions/<id>.jsonl``), so the
heavy "demux by subExecutionId" step is gone. This module now:

1. Wraps the normalized `Transcript` (from ``transcript.py``) into the
   `DemuxedSubAgent` / `DemuxedExecution` / `SessionTurn` / `DemuxResult`
   structures the extraction stages consume. These wrappers carry the normalized
   `Record` / `SubExecution` objects directly — there is no conversion to a
   loosely-typed dict shape. Every consumer reads typed fields (`rec.kind`,
   `rec.tool_name`, `rec.tool_args`, `rec.is_error`, …).
2. Retains the deterministic analyses that are format-independent:
   `detect_stuck_loops` (consecutive same-tool errors) and temporal-overlap
   info (computed in `transcript.py`, surfaced here).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from ..session_store import SessionMeta
from ..transcript import Record, SubExecution, Transcript, load_transcript

logger = logging.getLogger(__name__)


@dataclass
class DemuxedSubAgent:
    """A single sub-agent's work, wrapping its normalized SubExecution.

    ``records`` is the sub-agent's own action stream as normalized `Record`s.
    """

    subagent_id: str  # sub_session_id
    dispatch_prompt: str | None
    records: list[Record]
    status: Literal["completed", "aborted", "unknown"]
    first_timestamp: int | None  # epoch ms
    last_timestamp: int | None  # epoch ms
    overlapping_subagent_ids: list[str] = field(default_factory=list)

    @property
    def actions(self) -> int:
        return len(self.records)


@dataclass
class DemuxedExecution:
    """The orchestrator stream plus its dispatched sub-agents (one per session)."""

    execution_id: str
    orchestrator_records: list[Record]
    sub_agents: list[DemuxedSubAgent]
    parse_failures: list[str] = field(default_factory=list)


@dataclass
class SessionTurn:
    """A message the person typed, paired with the execution that responded to it.

    Workflow events, step outputs, notifications and empty turns that arrive
    before the next typed message are folded into this turn: they are part of
    the agent's response, not new requests. ``turn_index`` is the index of the
    message among all user-role records (the transcript's turns).
    ``run_outcomes`` lists how each run started in this turn ended
    (completed / infrastructure / stopped).
    """

    user_message: str
    execution_id: str
    timestamp: int  # epoch ms
    turn_index: int = 0
    is_human: bool = True
    run_outcomes: list[str] = field(default_factory=list)
    system_events: int = 0


@dataclass
class DemuxResult:
    """Complete adapter output for a session."""

    turns: list[SessionTurn]
    executions: list[DemuxedExecution]
    parse_failures: list[str] = field(default_factory=list)


@dataclass
class StuckLoop:
    """A detected stuck loop: 3+ consecutive same-tool failing results."""

    tool_name: str
    start_index: int
    count: int


def detect_stuck_loops(records: list[Record]) -> list[StuckLoop]:
    """Find 3+ consecutive failing tool_results for the same tool.

    Operates on the normalized record stream: pairs each ``tool_result`` with
    the tool that produced it (via the immediately preceding ``tool_call`` of
    the same ``tool_call_id``), and looks for runs of 3+ consecutive failures
    of the same tool. Non-tool records (assistant reasoning, steering) do not
    break a run.
    """
    # Map tool_call_id -> tool name from tool_call records
    tool_of: dict[str, str] = {}
    for r in records:
        if r.kind == "tool_call" and r.tool_call_id:
            tool_of[r.tool_call_id] = r.tool_name or r.action_type or "unknown"

    loops: list[StuckLoop] = []
    current_tool: str | None = None
    current_start = 0
    current_count = 0

    def _flush() -> None:
        nonlocal current_count
        if current_count >= 3 and current_tool is not None:
            loops.append(
                StuckLoop(
                    tool_name=current_tool,
                    start_index=current_start,
                    count=current_count,
                )
            )

    for i, r in enumerate(records):
        if r.kind != "tool_result":
            continue
        tool = tool_of.get(r.tool_call_id or "", "unknown")
        if r.is_error and tool == current_tool:
            current_count += 1
        elif r.is_error:
            _flush()
            current_tool = tool
            current_start = i
            current_count = 1
        else:
            _flush()
            current_tool = None
            current_start = 0
            current_count = 0

    _flush()
    return loops


def _sub_to_subagent(sub: SubExecution) -> DemuxedSubAgent:
    return DemuxedSubAgent(
        subagent_id=sub.sub_session_id,
        dispatch_prompt=sub.dispatch_prompt,
        records=sub.records,
        status=sub.status,
        first_timestamp=sub.first_timestamp_ms,
        last_timestamp=sub.last_timestamp_ms,
        overlapping_subagent_ids=list(sub.overlapping_sub_session_ids),
    )


def demux_transcript(transcript: Transcript) -> DemuxResult:
    """Adapt a normalized Transcript into DemuxResult for the extraction stages.

    - One synthetic DemuxedExecution (execution_id = session_id) holds the
      orchestrator record stream and all sub-agents.
    - Each sub-agent becomes a DemuxedSubAgent wrapping its SubExecution.
    - Each Turn becomes a SessionTurn over that single execution.
    """
    sub_agents = [_sub_to_subagent(s) for s in transcript.sub_executions]

    execution = DemuxedExecution(
        execution_id=transcript.session_id,
        orchestrator_records=transcript.records,
        sub_agents=sub_agents,
        parse_failures=list(transcript.parse_failures),
    )

    # Only messages a person typed open a turn. A session with none (a
    # workflow step session, whose brief arrives from the orchestrator) keeps
    # every non-empty message, flagged as not human.
    human = [i for i, t in enumerate(transcript.turns) if t.is_human]
    selected = human or [
        i for i, t in enumerate(transcript.turns) if t.user_message.strip()
    ]
    turns = []
    for n, i in enumerate(selected):
        t = transcript.turns[i]
        nxt = selected[n + 1] if n + 1 < len(selected) else len(transcript.turns)
        turns.append(
            SessionTurn(
                user_message=t.user_message,
                execution_id=transcript.session_id,
                timestamp=t.timestamp_ms,
                turn_index=i,
                is_human=t.is_human,
                run_outcomes=[
                    r.outcome
                    for r in transcript.runs_started_in(
                        i,
                        until_ms=(
                            transcript.turns[nxt].timestamp_ms
                            if nxt < len(transcript.turns)
                            else None
                        ),
                    )
                ],
                system_events=nxt - i - 1,
            )
        )

    return DemuxResult(
        turns=turns,
        executions=[execution],
        parse_failures=list(transcript.parse_failures),
    )


def load_demux(session_dir: Path, session_id: str | None = None) -> DemuxResult:
    """Load a session directory and adapt it into a DemuxResult."""
    transcript = load_transcript(session_dir, session_id)
    return demux_transcript(transcript)


def demux_meta(meta: SessionMeta) -> DemuxResult:
    """Adapt a session identified by SessionMeta into a DemuxResult."""
    return load_demux(meta.session_dir, meta.session_id)
