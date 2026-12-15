# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# SPDX-License-Identifier: MIT-0

"""Session synthesis — Step 4 of the episodic extraction pipeline.

Produces the session-level synthesis from all sub-agent and session episodes,
combining LLM-extracted insights (root causes, patterns, recommendations)
with mechanically-computed statistics (sub-agent counts, intervention count).
"""

from __future__ import annotations

import logging

from .llm import ExtractionLLM
from .models import (
    InflectionCategory,
    SessionEpisode,
    SessionSummary,
    SessionSummaryExtraction,
    SubAgentEpisode,
    SubAgentStatus,
)
from .prompts import SYNTHESIS_PROMPT

logger = logging.getLogger(__name__)


async def synthesize_session(
    subagent_episodes: list[SubAgentEpisode],
    session_episodes: list[SessionEpisode],
    llm: ExtractionLLM,
) -> SessionSummary:
    """Produce the session-level synthesis from all episodes.

    Combines mechanically-computed statistics (sub-agent counts, intervention
    count) with LLM-extracted insights (root causes, patterns, recommendations).
    """
    stats = _compute_stats(subagent_episodes, session_episodes)

    context = _build_synthesis_context(subagent_episodes, session_episodes, stats)

    extraction = await llm.extract(
        prompt=context,
        output_model=SessionSummaryExtraction,
    )

    if extraction is None:
        logger.warning(
            "Session synthesis extraction failed — returning mechanical stats only"
        )
        return SessionSummary(
            total_subagents=stats["total_subagents"],
            completed_subagents=stats["completed_subagents"],
            failed_subagents=stats["failed_subagents"],
            aborted_subagents=stats["aborted_subagents"],
            intervention_count=stats["intervention_count"],
            intervention_root_causes=[],
            patterns=[],
            recommendations=["Extraction failed — unable to generate recommendations."],
        )

    return SessionSummary(
        total_subagents=stats["total_subagents"],
        completed_subagents=stats["completed_subagents"],
        failed_subagents=stats["failed_subagents"],
        aborted_subagents=stats["aborted_subagents"],
        intervention_count=stats["intervention_count"],
        intervention_root_causes=extraction.intervention_root_causes,
        patterns=extraction.patterns,
        recommendations=extraction.recommendations,
    )


def _build_synthesis_context(
    subagent_episodes: list[SubAgentEpisode],
    session_episodes: list[SessionEpisode],
    stats: dict,
) -> str:
    """Assemble synthesis prompt context."""
    session_episode_summaries = _format_session_episodes(session_episodes)
    subagent_episode_summaries = _format_subagent_episodes(subagent_episodes)
    parallel_interference_data = _format_parallel_interference(subagent_episodes)
    stuck_loop_summary = _format_stuck_loop_summary(subagent_episodes)

    return SYNTHESIS_PROMPT.format(
        session_episode_summaries=session_episode_summaries,
        subagent_episode_summaries=subagent_episode_summaries,
        total_subagents=stats["total_subagents"],
        completed_subagents=stats["completed_subagents"],
        failed_subagents=stats["failed_subagents"],
        aborted_subagents=stats["aborted_subagents"],
        intervention_count=stats["intervention_count"],
        parallel_interference_data=parallel_interference_data,
        stuck_loop_summary=stuck_loop_summary,
    )


def _compute_stats(
    subagent_episodes: list[SubAgentEpisode],
    session_episodes: list[SessionEpisode],
) -> dict:
    """Compute aggregated statistics mechanically."""
    total_subagents = len(subagent_episodes)
    completed_subagents = sum(
        1 for se in subagent_episodes if se.status == SubAgentStatus.COMPLETED
    )
    failed_subagents = sum(
        1 for se in subagent_episodes if se.status == SubAgentStatus.EXTRACTION_FAILED
    )
    aborted_subagents = sum(
        1 for se in subagent_episodes if se.status == SubAgentStatus.ABORTED
    )

    # Count interventions: messages a person typed (after the first) that
    # correct the agent's work. A new goal is ordinary progress, not an
    # intervention.
    intervention_count = sum(
        1
        for se in session_episodes
        if se.episode_index > 0
        and se.is_human
        and se.inflection_category == InflectionCategory.CORRECTION
    )

    return {
        "total_subagents": total_subagents,
        "completed_subagents": completed_subagents,
        "failed_subagents": failed_subagents,
        "aborted_subagents": aborted_subagents,
        "intervention_count": intervention_count,
    }


def _format_session_episodes(session_episodes: list[SessionEpisode]) -> str:
    """Format session episode summaries for the synthesis context."""
    if not session_episodes:
        return "No session episodes available."

    lines: list[str] = []
    for se in session_episodes:
        category = (
            se.inflection_category.value if se.inflection_category else "continuation"
        )
        lines.append(
            f"### Episode {se.episode_index}\n"
            f"- User intent: {se.user_intent}\n"
            f"- Agent response: {se.agent_response.value}"
            + (f" ({se.agent_response_evidence})" if se.agent_response_evidence else "")
            + f"\n- Inflection: {category}\n"
            f"- Run outcome(s): {', '.join(se.run_outcomes) or 'none'}\n"
            f"- Phase end: {se.phase_end_reason.value}"
        )
    return "\n\n".join(lines)


def _format_subagent_episodes(subagent_episodes: list[SubAgentEpisode]) -> str:
    """Format sub-agent episode summaries for the synthesis context."""
    if not subagent_episodes:
        return "No sub-agent episodes available."

    lines: list[str] = []
    for se in subagent_episodes:
        lines.append(
            f"- **{se.subagent_id}** [{se.status.value}]: "
            f"{se.dispatch_prompt_summary}\n"
            f"  Outcome: {se.outcome}\n"
            f"  Assessment: {se.assessment}"
        )
    return "\n".join(lines)


def _format_parallel_interference(subagent_episodes: list[SubAgentEpisode]) -> str:
    """Format parallel interference data for synthesis context."""
    interference_entries: list[str] = []

    for se in subagent_episodes:
        if se.parallel_interference:
            for pi in se.parallel_interference:
                interference_entries.append(
                    f"- Sub-agent {se.subagent_id} contested "
                    f"'{pi.contested_resource}' ({pi.nature}) with sub-agents: "
                    f"{', '.join(pi.other_subagent_ids)}"
                )

    if not interference_entries:
        return "No parallel interference detected."

    return "\n".join(interference_entries)


def _format_stuck_loop_summary(subagent_episodes: list[SubAgentEpisode]) -> str:
    """Summarize stuck loop detections across all sub-agents.

    Stuck loops are identified in the assessment field during sub-agent
    extraction. We look for sub-agents whose assessment mentions stuck loops or
    repeated failures.
    """
    stuck: list[str] = []

    for se in subagent_episodes:
        if se.assessment and "stuck loop" in se.assessment.lower():
            stuck.append(f"- Sub-agent {se.subagent_id}: {se.assessment[:200]}")

    if not stuck:
        return "No stuck loops detected across sub-agents."

    return "\n".join(stuck)
