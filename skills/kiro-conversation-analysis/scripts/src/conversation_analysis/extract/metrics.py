# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# SPDX-License-Identifier: MIT-0

"""Mechanical metrics extraction from the normalized transcript.

Purely deterministic (no LLM). Reads the normalized `Transcript`:

- Credits come from ``usage_summary`` records (``promptTurnSummaries[].usage``).
  These records are emitted once per *turn*, not per model call, so counting
  them gives the turn count — the true model-request count comes from each
  summary's ``requestIds`` (when present), with the assistant-record count as
  an always-available fallback proxy.
- Peak context usage comes from ``session_metadata`` records with key
  ``contextUsage`` (``value.usagePercentage``).
- Tool usage counts are derived from actual ``tool_call`` records across the
  orchestrator and every sub-execution — more accurate than the flat
  ``usedTools`` list on the usage summary.
- Per-task model-call counts come from each sub-execution's assistant records.

Timing (for finding what consumed the most wall-clock time):

- Each agent run's time comes from ``usage_summary.elapsedTime`` (ms) and is
  attached to the user message that started the run; the wall-clock gap between
  user messages is used only for a session with no usage records at all.
- Per *task* (sub-agent) duration is the span of its own records
  (``last_timestamp_ms - first_timestamp_ms``). This is the practical "which
  task ran long" signal: Kiro dispatches roughly one sub-agent per task, so a
  task whose job was to run a slow test suite shows up as a long-duration row.
  It is surfaced both as a ranked column in the per-task table and in the
  ``--subagent`` view.

Per-*tool-call* / per-command timing is deliberately NOT reported: Kiro's
on-disk format does not record it. ``tool_result.durationMs`` is absent for
every substantive tool (``execute_bash``, ``read_file``, ``str_replace``, …),
and a ``tool_call`` and its ``tool_result`` carry an identical timestamp, so a
command's own runtime falls into a zero-width interval and cannot be recovered.
Inter-record gaps measure model generation + user wait-time, not command
runtime, so they would mislead rather than inform. For actual test-command
timing, use the test runner itself (e.g. ``pytest --durations``) — that data
lives at the source, not in the session store.

Note: the new format reports credits per *turn*, not per model call, so
per-task *credit* attribution is no longer derivable. We report per-task
*model-call* counts instead and keep credit totals at the turn/session level.
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote, urlparse

from ..transcript import Transcript, load_transcript
from .labels import EDIT_TOOL_NAMES, extract_task_label

logger = logging.getLogger(__name__)


@dataclass
class ToolUsage:
    """Invocation count for a single tool across the session."""

    tool_name: str
    call_count: int = 0
    total_credits: float = 0.0  # retained for output compatibility; 0 in new format


@dataclass
class SubAgentActivity:
    """Per-sub-agent activity summary — one row of the metrics leaderboard table.

    All fields are exact record counts (no LLM, no derived measures): a short
    label from the dispatch prompt, then the counts — ``assistant_texts``
    (assistant-prose records), ``tool_calls``, ``tool_results``, ``edits`` (the
    file-editing subset of tool calls), ``actions`` (total records) — plus the
    status and the sub-agent's wall-clock duration (the "which sub-agent ran
    long" signal).
    """

    subagent_id: str
    label: str = ""
    total_credits: float = 0.0  # not derivable per-sub-agent in the new format
    assistant_texts: int = 0
    tool_calls: int = 0
    tool_results: int = 0
    edits: int = 0
    actions: int = 0
    status: str = ""
    duration_ms: int | None = None
    timed_out: bool = False
    # Set only for a timed-out sub-agent that was left with a question to the
    # person: how long the question stayed open before the timeout, and its text.
    waited_on_question_ms: int | None = None
    open_question: str | None = None

    @property
    def duration_minutes(self) -> float | None:
        return None if self.duration_ms is None else self.duration_ms / 60000


@dataclass
class SubAgentMetrics:
    """Focused, mechanical metrics for a single sub-agent (the --subagent view).

    All fields come straight from the normalized sub-execution records — no LLM.
    All counts are exact record counts (no derived/approximate measures):
    ``assistant_texts`` = assistant-prose records, ``tool_calls`` = tool_call
    records, ``tool_results`` = tool_result records, ``edits`` = the file-editing
    subset of tool calls, ``actions`` = total records.
    """

    subagent_id: str
    label: str
    sub_agent_name: str | None
    status: str
    actions: int
    assistant_texts: int  # assistant-prose records (NOT total model invocations)
    tool_calls: int
    tool_results: int
    edits: int
    errors: int
    duration_ms: int | None
    overlap_count: int
    steering_count: int
    tool_usage: list[ToolUsage] = field(default_factory=list)
    error_message: str | None = None
    open_question: str | None = None
    waited_on_question_ms: int | None = None

    @property
    def duration_minutes(self) -> float | None:
        return None if self.duration_ms is None else self.duration_ms / 60000


@dataclass
class ExecutionMetrics:
    """One agent run (one ``usage_summary`` record).

    A run starts with a user message and may absorb later user-role messages
    (workflow notifications arrive that way), so runs are fewer than user
    messages. ``turn_index`` is the user turn that started the run.
    """

    execution_id: str
    workflow_type: str
    total_credits: float = 0.0
    model_call_count: int = 0
    context_usage_percentage: float | None = None
    elapsed_ms: int | None = None
    turn_index: int | None = None
    outcome: str = "completed"
    # When the run ended: the usage record's timestamp (epoch ms), None if absent.
    ended_ms: int | None = None


@dataclass
class TurnTiming:
    """Time and credits for one user message.

    The agent records time and credits per *run*, not per message. A run is
    shown on the message that started it; a message that arrived while a run was
    already in progress (a workflow notification, say) has no run of its own and
    shows none. ``elapsed_source`` is ``"reported"`` (the run's own elapsedTime),
    ``"wall_clock"`` (gap to the next user message, used only when the session
    has no usage records at all) or ``"none"``.
    """

    turn_index: int
    user_message: str
    timestamp_ms: int
    elapsed_ms: int | None = None
    elapsed_source: str = "none"
    # Credits this turn consumed (from its usage_summary); None when the turn
    # has no usage_summary record.
    credits: float | None = None
    # False for workflow events, step outputs, notifications and empty turns.
    is_human: bool = True
    # How the run(s) this message started ended: completed / infrastructure /
    # stopped; None when no run started here.
    outcome: str | None = None


@dataclass
class OutcomeTotals:
    """Runs and credits for one run outcome (completed / infrastructure / stopped)."""

    runs: int = 0
    credits: float = 0.0


@dataclass
class ModelSwitch:
    """A mid-session model change (a ``model_route`` record).

    ``turn_index`` is the user turn during which the switch happened (None when
    it precedes the first user message). ``handoff_mode`` records how history
    was carried over (e.g. ``compacted`` = summarised).
    """

    timestamp_ms: int
    turn_index: int | None
    from_model: str
    to_model: str
    reason: str
    handoff_mode: str


@dataclass
class PromptSection:
    """One tagged section of the system prompt (e.g. ``memories``) and its size."""

    name: str
    chars: int


@dataclass
class SteeringDoc:
    """One steering / rule document loaded into the context at start.

    ``identical_to`` names an earlier document with exactly the same text (so the
    same text was sent more than once), or None.
    """

    name: str
    scope: str
    source: str
    chars: int
    identical_to: str | None = None


@dataclass
class ContextAtStart:
    """The context an agent run started with (a ``session_start`` record).

    Sizes are character counts of the text sent, not tokens. The prompt is split
    into its tagged sections (largest first, with any text outside tags as the
    remainder), and every steering document is listed (largest first). Steering
    documents are separate from the prompt, so ``total_chars`` is their sum.
    """

    timestamp_ms: int
    agent_type: str
    prompt_chars: int
    steering_docs: int
    steering_chars: int
    prompt_sections: list[PromptSection] = field(default_factory=list)
    steering: list[SteeringDoc] = field(default_factory=list)

    @property
    def total_chars(self) -> int:
        return self.prompt_chars + self.steering_chars

    @property
    def duplicate_chars(self) -> int:
        """Characters in documents whose text was already sent by an earlier one."""
        return sum(d.chars for d in self.steering if d.identical_to)


_TAG_BLOCK = re.compile(r"<([A-Za-z_][\w\-]*)>.*?</\1>", re.DOTALL)
_UNTAGGED = "(text outside tags)"


def _prompt_sections(content: str) -> list[PromptSection]:
    """Size of each top-level ``<tag>...</tag>`` block in the prompt, largest first.

    Blocks with the same tag name are added together. Whatever is not inside a
    tag is reported as one remainder row, so the sections add up to the prompt.
    """
    sizes: Counter[str] = Counter()
    for match in _TAG_BLOCK.finditer(content):
        sizes[match.group(1)] += len(match.group(0))
    remainder = len(content) - sum(sizes.values())
    sections = [PromptSection(name, chars) for name, chars in sizes.items()]
    if remainder > 0:
        sections.append(PromptSection(_UNTAGGED, remainder))
    return sorted(sections, key=lambda sec: -sec.chars)


def _display_source(uri: object) -> str:
    """A steering document's file path, with the home directory shown as ``~``."""
    text = str(uri or "")
    path = unquote(urlparse(text).path) if text.startswith("file://") else text
    home = str(Path.home())
    return "~" + path[len(home):] if path.startswith(home + "/") else path


def _steering_docs(raw_docs: list) -> list[SteeringDoc]:
    """Every steering document, largest first, with identical copies marked."""
    first_by_text: dict[str, str] = {}
    docs: list[SteeringDoc] = []
    for d in raw_docs:
        name = str(d.get("displayName") or d.get("id") or "?")
        content = d.get("content")
        text = content if isinstance(content, str) else ""
        identical_to = None
        if text:
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            identical_to = first_by_text.get(digest)
            first_by_text.setdefault(digest, name)
        docs.append(
            SteeringDoc(
                name=name,
                scope=str(d.get("scope") or "?"),
                source=_display_source(d.get("id")),
                chars=len(text),
                identical_to=identical_to,
            )
        )
    return sorted(docs, key=lambda doc: -doc.chars)


@dataclass
class SessionMetrics:
    """Aggregated metrics for the entire session.

    Model-activity counts (the storage format aggregates usage per *turn*, not
    per inference call, so the honest counts are kept distinct):

    - ``total_turns`` — number of ``usage_summary`` records, i.e. agent runs.
      Fewer than the user messages when messages arrive during a run. NOT a
      model-activity count.
    - ``total_model_requests`` — sum of ``requestIds`` across usage summaries,
      the true count of underlying model requests. ``None`` when the field is
      absent (older/other sessions don't record it); reported as ``n/a`` then.
      This is the session's headline model-activity number.
    - ``total_assistant_texts`` — count of assistant-prose records across the
      orchestrator and all sub-agents. This is assistant *narration* turns only,
      NOT total model invocations (a turn that emitted only tool calls produces
      no assistant record), so it is reported as its own honest count rather than
      standing in for "model calls".
    """

    total_credits: float = 0.0
    total_turns: int = 0
    # Sum of the agent's reported run times. This is the "active time"; it
    # never includes the wall-clock gaps between user messages.
    total_active_ms: int = 0
    total_model_requests: int | None = None
    total_assistant_texts: int = 0
    executions: list[ExecutionMetrics] = field(default_factory=list)
    tool_usage: list[ToolUsage] = field(default_factory=list)
    sub_agents: list[SubAgentActivity] = field(default_factory=list)
    max_context_usage_percentage: float | None = None

    # Timing (wall-clock, mechanical). See module docstring. Per-turn elapsed
    # time; per-sub-agent duration lives on each SubAgentActivity row.
    turn_timing: list[TurnTiming] = field(default_factory=list)

    # Orchestrator-level only: model_route / session_start records are not
    # written into sub-agent streams.
    model_switches: list[ModelSwitch] = field(default_factory=list)
    context_at_start: list[ContextAtStart] = field(default_factory=list)

    # User-role records a person typed (the rest are workflow events,
    # notifications and empty turns).
    human_messages: int = 0
    # Runs and credits by outcome: completed / infrastructure / stopped.
    run_outcomes: dict[str, OutcomeTotals] = field(default_factory=dict)

    @property
    def subagent_timeouts(self) -> list[SubAgentActivity]:
        return [s for s in self.sub_agents if s.timed_out]


def _turn_index_at(turns, timestamp_ms: int) -> int | None:  # noqa: ANN001
    """Index of the last user turn that began at or before ``timestamp_ms``."""
    found: int | None = None
    for idx, turn in enumerate(turns):
        if turn.timestamp_ms <= timestamp_ms:
            found = idx
        else:
            break
    return found


def _text_len(value: object) -> int:
    return len(value) if isinstance(value, str) else 0


# A usage record's start (timestamp minus elapsed) is compared with user-turn
# start times; allow for the small lag between a message and the run starting.
_RUN_START_TOLERANCE_MS = 2_000


def _turn_containing(turns, record_index: int) -> int | None:  # noqa: ANN001
    for idx, turn in enumerate(turns):
        if turn.record_start_index <= record_index < turn.record_end_index:
            return idx
    return None


def _run_start_turn(
    turns,  # noqa: ANN001
    record_index: int,
    timestamp_ms: int,
    elapsed_ms: int | None,
) -> int | None:
    """Index of the user turn that started the run a usage record closes.

    A usage record is written when its run ends, and the run may have absorbed
    later user-role messages, so the turn the record sits in is not necessarily
    the one that started it. When the run's elapsed time is known, the start is
    ``timestamp - elapsed``, matched against turn start times. Otherwise (or if
    that would point past the record) fall back to the turn holding the record.
    """
    ended_in = _turn_containing(turns, record_index)
    if elapsed_ms is not None and timestamp_ms:
        started_at = timestamp_ms - elapsed_ms
        candidate = _turn_index_at(turns, started_at + _RUN_START_TOLERANCE_MS)
        if candidate is not None and (ended_in is None or candidate <= ended_in):
            return candidate
    return ended_in


def _sub_duration_ms(sub) -> int | None:  # noqa: ANN001 (SubExecution)
    """Wall-clock span of a sub-execution, or None if unknown.

    Normally the span of its own records. A timed-out sub-agent can stop writing
    records long before the timeout (it sat waiting), so its span runs from the
    orchestrator's start record to the timeout instead.
    """
    if getattr(sub, "timed_out", False) and sub.started_ms and sub.ended_ms:
        return sub.ended_ms - sub.started_ms
    if sub.first_timestamp_ms and sub.last_timestamp_ms:
        return sub.last_timestamp_ms - sub.first_timestamp_ms
    return None


def extract_metrics_from_transcript(transcript: Transcript) -> SessionMetrics:
    """Compute session metrics from a normalized Transcript."""
    metrics = SessionMetrics()

    # --- Credits & turn/request counts from usage_summary records -------------
    # usage_summary is emitted once per turn (NOT per model call). Credits sum
    # across turns; the true model-request count comes from requestIds when
    # present. Per-turn model_call_count = requestIds for that turn (fallback:
    # number of promptTurnSummaries) so the per-execution table is meaningful.
    any_request_ids = False
    request_id_total = 0
    outcome_at = {run.record_index: run.outcome for run in transcript.runs}
    for idx, (rec_index, rec) in enumerate(
        (i, r) for i, r in enumerate(transcript.records) if r.kind == "usage_summary"
    ):
        summaries = rec.extra.get("prompt_turn_summaries") or []
        turn_credits = sum(float(s.get("usage", 0) or 0) for s in summaries)

        request_ids = rec.payload.get("requestIds")
        if isinstance(request_ids, list):
            any_request_ids = True
            turn_requests = len(request_ids)
        else:
            turn_requests = len(summaries)
        request_id_total += turn_requests

        reported = rec.extra.get("elapsed_time")
        run_elapsed = int(reported) if isinstance(reported, (int, float)) else None
        metrics.executions.append(
            ExecutionMetrics(
                execution_id=f"{transcript.session_id}#run{idx}",
                workflow_type=rec.payload.get("status", "turn") or "turn",
                total_credits=turn_credits,
                model_call_count=turn_requests,
                elapsed_ms=run_elapsed,
                turn_index=_run_start_turn(
                    transcript.turns, rec_index, rec.timestamp_ms, run_elapsed
                ),
                outcome=outcome_at.get(rec_index, "completed"),
                ended_ms=rec.timestamp_ms or None,
            )
        )
        totals = metrics.run_outcomes.setdefault(
            outcome_at.get(rec_index, "completed"), OutcomeTotals()
        )
        totals.runs += 1
        totals.credits += turn_credits
        metrics.total_credits += turn_credits
        metrics.total_turns += 1
        metrics.total_active_ms += run_elapsed or 0

    metrics.total_model_requests = request_id_total if any_request_ids else None

    # Assistant-prose records across orchestrator + subs (narration turns only,
    # not total model invocations — a tool-call-only turn has no assistant record).
    metrics.total_assistant_texts = sum(
        1 for r in transcript.records if r.kind == "assistant"
    ) + sum(
        1 for s in transcript.sub_executions for r in s.records if r.kind == "assistant"
    )

    # --- Peak context usage from session_metadata(contextUsage) ---------------
    for rec in transcript.records:
        if rec.kind == "session_metadata" and rec.extra.get("key") == "contextUsage":
            value = rec.extra.get("value") or {}
            pct = value.get("usagePercentage")
            if isinstance(pct, (int, float)) and (
                metrics.max_context_usage_percentage is None
                or pct > metrics.max_context_usage_percentage
            ):
                metrics.max_context_usage_percentage = float(pct)

    # --- Tool usage counts from actual tool_call records ----------------------
    tool_counter: Counter[str] = Counter()
    for rec in transcript.records:
        if rec.kind == "tool_call":
            tool_counter[rec.tool_name or rec.action_type or "unknown"] += 1
    for sub in transcript.sub_executions:
        for rec in sub.records:
            if rec.kind == "tool_call":
                tool_counter[rec.tool_name or rec.action_type or "unknown"] += 1
    metrics.tool_usage = sorted(
        (ToolUsage(tool_name=name, call_count=count) for name, count in tool_counter.items()),
        key=lambda t: -t.call_count,
    )

    # --- Per-user-message time and credits ------------------------------------
    # Each run's reported elapsed time and credits are shown on the user message
    # that started it. A message that arrived during a run (e.g. a workflow
    # notification) has no run of its own. The wall-clock gap between user
    # messages is used only when the session has no usage records at all.
    runs_by_turn: dict[int, list[ExecutionMetrics]] = {}
    for run in metrics.executions:
        if run.turn_index is not None:
            runs_by_turn.setdefault(run.turn_index, []).append(run)
    has_runs = bool(metrics.executions)
    for idx, turn in enumerate(transcript.turns):
        runs = runs_by_turn.get(idx, [])
        elapsed_ms: int | None = None
        source = "none"
        credits: float | None = None
        if runs:
            credits = sum(r.total_credits for r in runs)
            reported_times = [r.elapsed_ms for r in runs if r.elapsed_ms is not None]
            if reported_times:
                elapsed_ms = sum(reported_times)
                source = "reported"
        elif not has_runs and idx + 1 < len(transcript.turns):
            gap = transcript.turns[idx + 1].timestamp_ms - turn.timestamp_ms
            if gap > 0:
                elapsed_ms = gap
                source = "wall_clock"
        outcomes = {r.outcome for r in runs}
        outcome = next(
            (o for o in ("infrastructure", "stopped", "completed") if o in outcomes), None
        )
        metrics.turn_timing.append(
            TurnTiming(
                turn_index=idx,
                user_message=turn.user_message,
                timestamp_ms=turn.timestamp_ms,
                elapsed_ms=elapsed_ms,
                elapsed_source=source,
                credits=credits,
                is_human=turn.is_human,
                outcome=outcome,
            )
        )
    metrics.human_messages = sum(1 for t in transcript.turns if t.is_human)

    # --- Model switches and starting-context size (orchestrator records) ------
    for rec in transcript.records:
        payload = rec.payload
        if rec.kind == "model_route":
            metrics.model_switches.append(
                ModelSwitch(
                    timestamp_ms=rec.timestamp_ms,
                    turn_index=_turn_index_at(transcript.turns, rec.timestamp_ms),
                    from_model=str(payload.get("fromModel") or "?"),
                    to_model=str(payload.get("toModel") or "?"),
                    reason=str(payload.get("reason") or "?"),
                    handoff_mode=str(payload.get("handoffMode") or "?"),
                )
            )
        elif rec.kind == "session_start":
            docs = [
                d for d in (payload.get("steeringDocuments") or []) if isinstance(d, dict)
            ]
            steering = _steering_docs(docs)
            prompt = payload.get("content")
            metrics.context_at_start.append(
                ContextAtStart(
                    timestamp_ms=rec.timestamp_ms,
                    agent_type=str(payload.get("agentType") or "?"),
                    prompt_chars=_text_len(prompt),
                    steering_docs=len(steering),
                    steering_chars=sum(doc.chars for doc in steering),
                    prompt_sections=_prompt_sections(prompt) if isinstance(prompt, str) else [],
                    steering=steering,
                )
            )

    # --- Per-sub-agent activity summary from each sub-execution (mechanical) --
    # Every count is an exact record count; no derived/approximate measures.
    subagent_rows: list[SubAgentActivity] = []
    for sub in transcript.sub_executions:
        assistant_texts = sum(1 for r in sub.records if r.kind == "assistant")
        tool_calls = sum(1 for r in sub.records if r.kind == "tool_call")
        tool_results = sum(1 for r in sub.records if r.kind == "tool_result")
        edits = sum(
            1
            for r in sub.records
            if r.kind == "tool_call" and r.tool_name in EDIT_TOOL_NAMES
        )
        subagent_rows.append(
            SubAgentActivity(
                subagent_id=sub.sub_session_id,
                label=extract_task_label(sub.dispatch_prompt),
                assistant_texts=assistant_texts,
                tool_calls=tool_calls,
                tool_results=tool_results,
                edits=edits,
                actions=len(sub.records),
                status="timed out" if sub.timed_out else sub.status,
                duration_ms=_sub_duration_ms(sub),
                timed_out=sub.timed_out,
                waited_on_question_ms=(
                    sub.ended_ms - sub.open_question_since_ms
                    if sub.open_question_since_ms and sub.ended_ms
                    else None
                ),
                open_question=sub.open_question,
            )
        )
    # Rank by wall-clock duration (the "which sub-agent ran long" signal) so the
    # slowest sub-agent — e.g. one running a long test suite — sits at the top.
    # Rows with no known duration sort last, then by tool-call count.
    metrics.sub_agents = sorted(
        subagent_rows,
        key=lambda t: (t.duration_ms if t.duration_ms is not None else -1, t.tool_calls),
        reverse=True,
    )

    return metrics


def extract_metrics(session_dir: Path, session_id: str | None = None) -> SessionMetrics:
    """Load a session directory and compute its metrics."""
    transcript = load_transcript(session_dir, session_id)
    return extract_metrics_from_transcript(transcript)


def _subagent_metrics_from_sub(sub) -> SubAgentMetrics:  # noqa: ANN001 (SubExecution)
    """Build focused SubAgentMetrics from a single normalized SubExecution."""
    tool_counter: Counter[str] = Counter()
    tool_calls = 0
    tool_results = 0
    edits = 0
    for r in sub.records:
        if r.kind == "tool_call":
            tool_calls += 1
            name = r.tool_name or r.action_type or "unknown"
            tool_counter[name] += 1
            if r.tool_name in EDIT_TOOL_NAMES:
                edits += 1
        elif r.kind == "tool_result":
            tool_results += 1

    return SubAgentMetrics(
        subagent_id=sub.sub_session_id,
        label=extract_task_label(sub.dispatch_prompt),
        sub_agent_name=sub.sub_agent_name,
        status="timed out" if sub.timed_out else sub.status,
        actions=len(sub.records),
        assistant_texts=sum(1 for r in sub.records if r.kind == "assistant"),
        tool_calls=tool_calls,
        tool_results=tool_results,
        edits=edits,
        errors=sum(1 for r in sub.records if r.is_error),
        duration_ms=_sub_duration_ms(sub),
        overlap_count=len(sub.overlapping_sub_session_ids),
        steering_count=sum(1 for r in sub.records if r.kind == "steering_inclusion"),
        tool_usage=sorted(
            (ToolUsage(tool_name=n, call_count=c) for n, c in tool_counter.items()),
            key=lambda t: -t.call_count,
        ),
        error_message=sub.error_message,
        open_question=sub.open_question,
        waited_on_question_ms=(
            sub.ended_ms - sub.open_question_since_ms
            if sub.open_question_since_ms and sub.ended_ms
            else None
        ),
    )


def extract_subagent_metrics(
    session_dir: Path, subagent_selector: str, session_id: str | None = None
) -> SubAgentMetrics:
    """Compute focused metrics for one sub-agent, resolved by id or id-prefix.

    Matches ``subagent_selector`` against each sub-execution's id (exact, then
    unique prefix). Raises SystemExit with a helpful message when the selector
    matches zero or multiple sub-agents.
    """
    transcript = load_transcript(session_dir, session_id)
    subs = transcript.sub_executions
    if not subs:
        raise SystemExit("This session has no sub-agents.")

    # Exact id match first
    for sub in subs:
        if sub.sub_session_id == subagent_selector:
            return _subagent_metrics_from_sub(sub)

    # Unique prefix match
    matches = [s for s in subs if s.sub_session_id.startswith(subagent_selector)]
    if len(matches) == 1:
        return _subagent_metrics_from_sub(matches[0])
    if len(matches) > 1:
        raise SystemExit(
            f"Sub-agent selector {subagent_selector!r} matches multiple sub-agents:\n"
            + "\n".join(f"  {m.sub_session_id}" for m in matches)
        )
    raise SystemExit(
        f"No sub-agent matches {subagent_selector!r}. "
        "Run `metrics <session>` to list sub-agent ids."
    )
