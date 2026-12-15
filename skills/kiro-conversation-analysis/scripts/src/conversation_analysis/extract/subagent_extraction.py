# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# SPDX-License-Identifier: MIT-0

"""Sub-agent episode extraction: context assembly and LLM-based structured extraction.

This module handles Step 2 of the pipeline — extracting structured
SubAgentEpisode records from demuxed sub-agent action streams using LLM-based
analysis.
"""

from __future__ import annotations

import logging

from ..transcript import Record
from .demux import DemuxedSubAgent, StuckLoop, detect_stuck_loops
from .llm import ExtractionLLM
from .models import (
    SubAgentEpisode,
    SubAgentEpisodeExtraction,
    SubAgentProvenance,
    SubAgentStatus,
)
from .prompts import SUBAGENT_EXTRACTION_PROMPT
from .labels import extract_task_label as _extract_task_label
from .signals import count_edits

logger = logging.getLogger(__name__)


async def extract_subagent_episode(
    subagent: DemuxedSubAgent,
    llm: ExtractionLLM,
    peer_subagents: list[DemuxedSubAgent] | None = None,
    execution_id: str = "",
) -> SubAgentEpisode:
    """Extract a single sub-agent episode from a demuxed sub-agent.

    Assembles context from the sub-agent's action stream, dispatch prompt,
    metadata, and concurrency information, then calls the LLM for structured
    extraction. On failure, produces a SubAgentEpisode with
    status=extraction_failed.
    """
    context = _build_subagent_context(subagent, peer_subagents)

    # Build provenance
    provenance = SubAgentProvenance(execution_id=execution_id) if execution_id else None

    extraction: SubAgentEpisodeExtraction | None = await llm.extract(
        prompt=context,
        output_model=SubAgentEpisodeExtraction,
    )

    if extraction is None:
        logger.warning(
            "Extraction failed for sub-agent %s, producing fallback episode",
            subagent.subagent_id,
        )
        prompt_chars = len(subagent.dispatch_prompt or "")
        return SubAgentEpisode(
            subagent_id=subagent.subagent_id,
            subagent_label=_extract_task_label(subagent.dispatch_prompt),
            dispatch_prompt_summary=(subagent.dispatch_prompt or "")[:500],
            dispatch_prompt_chars=prompt_chars,
            dispatch_prompt_tokens=prompt_chars // 4,
            intent=(subagent.dispatch_prompt or "Unknown intent")[:500],
            approach="Unable to determine — extraction failed.",
            outcome="Unable to determine — extraction failed.",
            assessment="Unable to assess — extraction failed.",
            status=SubAgentStatus.EXTRACTION_FAILED,
            edits=count_edits(subagent),
            concurrency_group=subagent.overlapping_subagent_ids
            if subagent.overlapping_subagent_ids
            else None,
            parallel_interference=None,
            actions=subagent.actions,
            provenance=provenance,
        )

    # Merge LLM result with mechanical data
    prompt_chars = len(subagent.dispatch_prompt or "")
    return SubAgentEpisode(
        subagent_id=subagent.subagent_id,
        subagent_label=_extract_task_label(subagent.dispatch_prompt),
        dispatch_prompt_summary=(subagent.dispatch_prompt or "")[:500],
        dispatch_prompt_chars=prompt_chars,
        dispatch_prompt_tokens=prompt_chars // 4,
        situation=extraction.situation,
        intent=extraction.intent,
        approach=extraction.approach,
        outcome=extraction.outcome,
        assessment=extraction.assessment,
        status=SubAgentStatus(subagent.status)
        if subagent.status != "unknown"
        else SubAgentStatus.ABORTED,
        edits=count_edits(subagent),
        concurrency_group=subagent.overlapping_subagent_ids
        if subagent.overlapping_subagent_ids
        else None,
        parallel_interference=None,
        actions=subagent.actions,
        provenance=provenance,
    )


def _build_subagent_context(
    subagent: DemuxedSubAgent,
    peer_subagents: list[DemuxedSubAgent] | None = None,
) -> str:
    """Assemble the prompt context for sub-agent extraction.

    Combines:
    - Dispatch prompt
    - Condensed action stream (with tool results truncated to 500 chars)
    - Sub-agent metadata (status, action count, duration)
    - Concurrency context (overlapping peer sub-agent summaries)
    - Stuck loop detection results
    - For aborted sub-agents: last 3 actions as interruption context
    """
    # Dispatch prompt
    dispatch_prompt = subagent.dispatch_prompt or "(No dispatch prompt available)"

    # Condensed action stream
    action_stream = _condense_action_stream(subagent.records)

    # For aborted sub-agents, append interruption context (last 3 records)
    if subagent.status == "aborted" and subagent.records:
        tail = subagent.records[-3:]
        interruption_lines = [
            "\n## Interruption Context (last 3 records before abort)\n"
        ]
        for rec in tail:
            label = rec.tool_name or rec.action_type or rec.kind
            detail = _truncate(_record_detail(rec), 200)
            state = "error" if rec.is_error else ""
            interruption_lines.append(f"- {label} | {detail} | {state}")
        action_stream += "\n".join(interruption_lines)

    # Sub-agent metadata
    duration = _compute_duration(subagent)

    # Concurrency context
    concurrency_context = ""
    if subagent.overlapping_subagent_ids and peer_subagents:
        concurrency_context = _format_concurrency_context(subagent, peer_subagents)

    # Stuck loop detection
    loops = detect_stuck_loops(subagent.records)
    stuck_loops = _format_stuck_loops(loops) if loops else ""

    return SUBAGENT_EXTRACTION_PROMPT.format(
        dispatch_prompt=dispatch_prompt,
        action_stream=action_stream,
        status=subagent.status,
        action_count=subagent.actions,
        duration=duration,
        concurrency_context=concurrency_context,
        stuck_loops=stuck_loops,
    )


def _summarize_tool_input(args: dict) -> str:
    """Extract a brief summary of a tool call's arguments."""
    if not isinstance(args, dict):
        return _truncate(str(args), 200)
    for key in ("path", "command", "query", "prompt", "targetFile"):
        if key in args and args[key]:
            return _truncate(str(args[key]), 200)
    if not args:
        return ""
    return _truncate(str(args), 200)


def _record_detail(rec: Record) -> str:
    """A short human-readable detail for a record (used in interruption tail)."""
    if rec.kind == "tool_call":
        return _summarize_tool_input(rec.tool_args)
    if rec.kind in ("tool_result", "assistant", "sub_agent_complete"):
        return rec.text
    return rec.raw_type


def _condense_action_stream(records: list[Record], max_result_chars: int = 300) -> str:
    """Condense a normalized record stream into a compact prompt fragment.

    - assistant narration: full text preserved (reasoning context)
    - tool_call: `tool_name | input_summary`, with its paired tool_result folded
      in as `| result: <text> | error?`
    - steering/session_metadata/turn markers: skipped for brevity
    """
    # Pair tool results to their calls by tool_call_id
    result_by_call: dict[str, Record] = {
        r.tool_call_id: r
        for r in records
        if r.kind == "tool_result" and r.tool_call_id
    }
    folded_result_ids = set(result_by_call)

    lines: list[str] = []
    for rec in records:
        if rec.kind == "assistant":
            if rec.text.strip():
                lines.append(f"[narration] {rec.text.strip()}")

        elif rec.kind == "tool_call":
            name = rec.tool_name or rec.action_type or "tool"
            input_summary = _summarize_tool_input(rec.tool_args)
            res = result_by_call.get(rec.tool_call_id or "")
            if res is not None:
                state = " | error" if res.is_error else ""
                result_summary = _truncate(res.text, max_result_chars)
                line = f"{name} | {input_summary}"
                if result_summary:
                    line += f" | result: {result_summary}"
                line += state
                lines.append(line)
            else:
                lines.append(f"{name} | {input_summary}")

        elif rec.kind == "tool_result":
            # Only render standalone results (no matching tool_call)
            if rec.tool_call_id in folded_result_ids:
                continue
            state = " | error" if rec.is_error else ""
            lines.append(f"result: {_truncate(rec.text, max_result_chars)}{state}")

        # steering_inclusion, session_metadata, turn_*, usage_summary, etc. skipped

    return "\n".join(lines)


def _truncate(text: str, max_chars: int) -> str:
    """Truncate text, keeping first and last portions if over limit.

    For texts exceeding max_chars, keeps the first half and last half
    of the budget with '...' in between. This preserves both the start
    (error type, command) and end (exit code, final status).
    """
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    return text[:half] + "..." + text[-half:]


def _compute_duration(subagent: DemuxedSubAgent) -> str:
    """Compute human-readable duration from sub-agent timestamps."""
    if subagent.first_timestamp is None or subagent.last_timestamp is None:
        return "unknown"

    duration_ms = subagent.last_timestamp - subagent.first_timestamp
    if duration_ms < 0:
        return "unknown"

    seconds = duration_ms / 1000
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes = seconds / 60
    if minutes < 60:
        return f"{minutes:.1f}m"
    hours = minutes / 60
    return f"{hours:.1f}h"


def _format_stuck_loops(loops: list[StuckLoop]) -> str:
    """Format stuck loops for prompt inclusion.

    Returns a formatted section describing detected stuck loops,
    or empty string if no loops detected.
    """
    if not loops:
        return ""

    lines = ["## Stuck Loops Detected\n"]
    for loop in loops:
        lines.append(
            f"- Tool `{loop.tool_name}`: {loop.count} consecutive errors "
            f"starting at action index {loop.start_index}"
        )
    return "\n".join(lines)


def _format_concurrency_context(
    subagent: DemuxedSubAgent, peers: list[DemuxedSubAgent]
) -> str:
    """Format concurrency context for overlapping sub-agents.

    Lists peer sub-agents that were running concurrently with this one,
    including their dispatch prompt summaries for context.
    """
    if not subagent.overlapping_subagent_ids or not peers:
        return ""

    # Build a lookup of peer sub-agents by subagent_id
    peer_lookup = {p.subagent_id: p for p in peers}

    lines = ["## Concurrency Context\n", "This sub-agent ran concurrently with:\n"]
    for peer_id in subagent.overlapping_subagent_ids:
        peer = peer_lookup.get(peer_id)
        if peer:
            prompt_summary = _truncate(peer.dispatch_prompt or "(no prompt)", 200)
            lines.append(
                f"- Sub-agent `{peer_id}` (status: {peer.status}): {prompt_summary}"
            )
        else:
            lines.append(f"- Sub-agent `{peer_id}` (no details available)")

    return "\n".join(lines)
