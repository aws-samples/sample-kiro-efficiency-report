# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# SPDX-License-Identifier: MIT-0

"""Session episode extraction — Step 3 of the episodic extraction pipeline.

Session episodes are extracted SEQUENTIALLY because each needs the previous
episode's context for inflection analysis (continuation, correction, new goal,
refinement).
"""

from __future__ import annotations

import logging

from ..transcript import Record
from .demux import DemuxedExecution, SessionTurn
from .llm import ExtractionLLM
from .models import (
    AgentResponse,
    PhaseEndReason,
    SessionEpisode,
    SessionEpisodeExtraction,
    SessionProvenance,
    SubAgentEpisode,
    SubAgentOutcome,
)
from .prompts import RUN_OUTCOME_TEXT, SESSION_EXTRACTION_PROMPT

logger = logging.getLogger(__name__)


async def extract_session_episodes(
    turns: list[SessionTurn],
    subagent_episodes: list[SubAgentEpisode],
    executions: list[DemuxedExecution],
    llm: ExtractionLLM,
    session_id: str = "",
) -> list[SessionEpisode]:
    """Extract all session episodes sequentially (each needs previous context).

    Each user message in the session history produces one session episode.
    The episodes are extracted in order because each episode's inflection
    analysis depends on knowing what the previous episode concluded.
    """
    # Build a lookup: execution_id → DemuxedExecution for orchestrator actions
    exec_lookup: dict[str, DemuxedExecution] = {
        ex.execution_id: ex for ex in executions
    }

    # Build a lookup: execution_id → list of SubAgentEpisodes in that execution
    subagent_episodes_by_exec: dict[str, list[SubAgentEpisode]] = {}
    for ex in executions:
        exec_subagent_ids = {s.subagent_id for s in ex.sub_agents}
        subagent_episodes_by_exec[ex.execution_id] = [
            se for se in subagent_episodes if se.subagent_id in exec_subagent_ids
        ]

    # Build a lookup: subagent_id → first_timestamp (from demux) for phase scoping
    subagent_start_times: dict[str, int] = {}
    for ex in executions:
        for s in ex.sub_agents:
            if s.first_timestamp is not None:
                subagent_start_times[s.subagent_id] = s.first_timestamp

    episodes: list[SessionEpisode] = []
    previous_episode_summary = "This is the first phase of the session."

    for episode_index, turn in enumerate(turns):
        # Get sub-agent episodes dispatched in this phase
        subagent_episodes_in_phase = subagent_episodes_by_exec.get(
            turn.execution_id, []
        )

        # Get orchestrator records for this execution.
        # Since the storage rework there is a single orchestrator stream per
        # session; turns are time-delimited spans within it.
        orchestrator_records: list[Record] = []
        if turn.execution_id in exec_lookup:
            ex = exec_lookup[turn.execution_id]
            all_orch_records = ex.orchestrator_records

            # Split orchestrator records by turn timestamp.
            # Each episode gets only the actions between this turn's timestamp
            # and the next turn's timestamp (or end of execution).
            turn_ts = turn.timestamp
            next_turn_ts = (
                turns[episode_index + 1].timestamp
                if episode_index + 1 < len(turns)
                and turns[episode_index + 1].execution_id == turn.execution_id
                else None
            )

            orchestrator_records = []
            for rec in all_orch_records:
                rec_ts = rec.timestamp_ms

                # Include records at or after this turn's timestamp
                if rec_ts < turn_ts and turn_ts > 0:
                    continue
                # Exclude records at or after the next turn's timestamp
                if next_turn_ts and rec_ts >= next_turn_ts:
                    break
                orchestrator_records.append(rec)

            # Fallback: if timestamp-based split yielded nothing, use all records
            if not orchestrator_records:
                orchestrator_records = all_orch_records

            # Also scope sub-agent episodes to this phase's time window
            if next_turn_ts and turn_ts > 0:
                subagent_episodes_in_phase = [
                    se
                    for se in subagent_episodes_in_phase
                    if turn_ts
                    <= subagent_start_times.get(se.subagent_id, turn_ts)
                    < (next_turn_ts or float("inf"))
                ]
            elif turn_ts > 0 and episode_index > 0:
                # Last phase: include sub-agents that started at or after this turn
                subagent_episodes_in_phase = [
                    se
                    for se in subagent_episodes_in_phase
                    if subagent_start_times.get(se.subagent_id, turn_ts) >= turn_ts
                ]

        episode = await _extract_single_session_episode(
            turn=turn,
            episode_index=episode_index,
            subagent_episodes_in_phase=subagent_episodes_in_phase,
            orchestrator_records=orchestrator_records,
            previous_episode_summary=previous_episode_summary,
            llm=llm,
            session_id=session_id,
            execution_id=turn.execution_id,
        )
        episodes.append(episode)

        # Update previous episode summary for next iteration
        completion_note = ""
        if episode.phase_end_reason.value == "completed":
            completion_note = " The work was completed successfully."
        elif episode.phase_end_reason.value == "aborted":
            completion_note = " The work was aborted (not completed)."

        previous_episode_summary = (
            f"Episode {episode_index}: User asked '{episode.user_message_summary}'. "
            f"Agent response: {episode.agent_response}. "
            f"Phase ended: {episode.phase_end_reason.value}.{completion_note}"
        )

    return episodes


async def _extract_single_session_episode(
    turn: SessionTurn,
    episode_index: int,
    subagent_episodes_in_phase: list[SubAgentEpisode],
    orchestrator_records: list[Record],
    previous_episode_summary: str,
    llm: ExtractionLLM,
    session_id: str = "",
    execution_id: str = "",
) -> SessionEpisode:
    """Extract a single session episode using LLM + mechanical data."""
    # Assemble context for LLM extraction
    subagent_summaries_text = _summarize_subagent_episodes(subagent_episodes_in_phase)
    orchestrator_narration = _extract_orchestrator_narration(orchestrator_records)

    context = _build_session_context(
        user_message=turn.user_message,
        previous_episode_summary=previous_episode_summary,
        subagent_episode_summaries=subagent_summaries_text,
        orchestrator_narration=orchestrator_narration,
        run_outcome=_describe_run_outcome(turn),
    )

    # Mechanical data computed without LLM
    phase_end_reason = _determine_phase_end_reason(subagent_episodes_in_phase)
    subagent_outcomes = [
        SubAgentOutcome(
            subagent_id=se.subagent_id,
            subagent_label=se.subagent_label,
            outcome=se.outcome,
        )
        for se in subagent_episodes_in_phase
    ]
    user_message_summary = turn.user_message[:500]

    # Compute mechanical counts from records (exact record counts)
    actions = len(orchestrator_records)
    tool_calls = sum(1 for r in orchestrator_records if r.kind == "tool_call")
    # assistant-prose (narration) turns
    assistant_texts = sum(1 for r in orchestrator_records if r.kind == "assistant")

    # Call LLM for structured extraction
    extraction = await llm.extract(
        prompt=context,
        output_model=SessionEpisodeExtraction,
    )

    # Build provenance. turn_index points at the message among all user-role
    # records, so it slices messages.jsonl the same way as before.
    provenance = SessionProvenance(
        session_id=session_id,
        turn_index=turn.turn_index,
        execution_id=execution_id,
        subagent_episode_ids=[se.subagent_id for se in subagent_episodes_in_phase],
    )
    mechanical = {
        "is_human": turn.is_human,
        "run_outcomes": list(turn.run_outcomes),
        "system_events": turn.system_events,
    }

    if extraction is None:
        # LLM extraction failed: no judgement is available, so say so rather
        # than defaulting to a label that reads as a verdict.
        logger.warning(
            "Session episode extraction failed for episode %d", episode_index
        )
        return SessionEpisode(
            episode_index=episode_index,
            user_message_summary=user_message_summary,
            user_intent="Extraction failed — unable to determine user intent.",
            agent_response=AgentResponse.INSUFFICIENT_EVIDENCE,
            agent_response_evidence="LLM extraction failed.",
            **mechanical,
            subagent_outcomes=subagent_outcomes,
            inflection_category=None,
            inflection_analysis=None,
            phase_end_reason=phase_end_reason,
            actions=actions,
            tool_calls=tool_calls,
            assistant_texts=assistant_texts,
            provenance=provenance,
        )

    agent_response, evidence = _reconcile_agent_response(
        extraction.agent_response, extraction.agent_response_evidence, turn.run_outcomes
    )

    # Merge LLM extraction with mechanical data
    return SessionEpisode(
        episode_index=episode_index,
        user_message_summary=user_message_summary,
        user_intent=extraction.user_intent,
        agent_response=agent_response,
        agent_response_evidence=evidence,
        **mechanical,
        subagent_outcomes=subagent_outcomes,
        inflection_category=extraction.inflection_category,
        inflection_analysis=extraction.inflection_analysis,
        phase_end_reason=phase_end_reason,
        actions=actions,
        tool_calls=tool_calls,
        assistant_texts=assistant_texts,
        provenance=provenance,
    )


def _build_session_context(
    user_message: str,
    previous_episode_summary: str,
    subagent_episode_summaries: str,
    orchestrator_narration: str,
    run_outcome: str = "Not recorded.",
) -> str:
    """Assemble the prompt context for session extraction."""
    return SESSION_EXTRACTION_PROMPT.format(
        user_message=user_message,
        previous_episode_summary=previous_episode_summary,
        subagent_episode_summaries=subagent_episode_summaries,
        orchestrator_narration=orchestrator_narration,
        run_outcome=run_outcome,
    )


def _describe_run_outcome(turn: SessionTurn) -> str:
    """Plain description of how the phase's runs ended and what else arrived."""
    if not turn.run_outcomes:
        text = "No agent run started for this message."
    else:
        parts = [
            f"Run {n + 1}: {RUN_OUTCOME_TEXT.get(o, o)}."
            for n, o in enumerate(turn.run_outcomes)
        ]
        text = " ".join(parts)
    if turn.system_events:
        text += (
            f" {turn.system_events} system event(s) (workflow events, step outputs, "
            "notifications) arrived during this phase; they are part of the agent's "
            "work, not user requests."
        )
    return text


def _reconcile_agent_response(
    label: AgentResponse, evidence: str, run_outcomes: list[str]
) -> tuple[AgentResponse, str]:
    """Apply mechanical facts the LLM label cannot override.

    A phase whose every run ended for an infrastructure reason is
    ``interrupted`` whatever the model said, and a label with no cited
    evidence is ``insufficient_evidence``.
    """
    if run_outcomes and all(o == "infrastructure" for o in run_outcomes):
        return (
            AgentResponse.INTERRUPTED,
            "Every run in this phase ended for an infrastructure reason "
            f"(session store). Model's view: {label.value} — {evidence}".strip(),
        )
    if label is AgentResponse.INTERRUPTED and "infrastructure" not in run_outcomes:
        # 'interrupted' is reserved for infrastructure. A run the person stopped
        # is recorded mechanically (run_outcomes); what the agent did before the
        # stop is not judged here.
        reason = (
            "The person stopped the run" if "stopped" in run_outcomes
            else "No infrastructure interruption recorded"
        )
        return AgentResponse.INSUFFICIENT_EVIDENCE, f"{reason}. Model's view: {evidence}".strip()
    if not (evidence or "").strip() and label is not AgentResponse.INSUFFICIENT_EVIDENCE:
        return AgentResponse.INSUFFICIENT_EVIDENCE, "No evidence cited."
    return label, evidence


def _summarize_subagent_episodes(episodes: list[SubAgentEpisode]) -> str:
    """Create a condensed summary of sub-agent episodes for context.

    Each sub-agent gets a brief entry with its ID, dispatch summary, status, and
    outcome.
    """
    if not episodes:
        return "No sub-agents were dispatched in this phase."

    lines: list[str] = []
    for se in episodes:
        lines.append(
            f"- **{se.subagent_id}** [{se.status.value}]: "
            f"{se.dispatch_prompt_summary}\n"
            f"  Outcome: {se.outcome}"
        )
    return "\n".join(lines)


def _extract_orchestrator_narration(records: list[Record]) -> str:
    """Extract assistant narration from the orchestrator record stream.

    Assistant records are where the orchestrator articulates its reasoning and
    planning between sub-agent dispatches — useful context for characterizing the
    agent's response in this phase.
    """
    if not records:
        return "No orchestrator narration available."

    narration_parts = [
        r.text.strip() for r in records if r.kind == "assistant" and r.text.strip()
    ]

    if not narration_parts:
        return "No orchestrator narration available."

    return "\n\n".join(narration_parts)


def _determine_phase_end_reason(
    subagent_episodes: list[SubAgentEpisode],
) -> PhaseEndReason:
    """Determine why a session phase ended based on sub-agent statuses.

    Rules:
    - "completed" if ALL sub-agents in the phase have status completed
    - "aborted" if NO sub-agents completed (all aborted or extraction_failed)
    - "interrupted" if SOME sub-agents completed but others did not
    """
    if not subagent_episodes:
        # No sub-agents dispatched — treat as completed (phase ended naturally)
        return PhaseEndReason.COMPLETED

    completed_count = sum(
        1 for se in subagent_episodes if se.status.value == "completed"
    )
    total = len(subagent_episodes)

    if completed_count == total:
        return PhaseEndReason.COMPLETED
    elif completed_count == 0:
        return PhaseEndReason.ABORTED
    else:
        return PhaseEndReason.INTERRUPTED
