# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# SPDX-License-Identifier: MIT-0

"""Episodic extraction pipeline.

Public API:
    run_extraction_pipeline(dump_folder, concurrency, model_id) -> EpisodesOutput
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from ..transcript import Record
from .demux import DemuxedSubAgent, DemuxResult, load_demux
from .llm import AnalysisMetrics as AnalysisMetrics
from .llm import ExtractionLLM
from .metrics import SessionMetrics, extract_metrics
from .models import EpisodesOutput, ParallelInterference, SubAgentEpisode
from .output import write_output
from .selection import SubAgentSelection, resolve_selection
from .signals import (
    classifier_model_id_for_region,
    classify_subagent_intent,
    is_intent_mismatch,
)
from .snapshots import analyze_snapshots
from .session_extraction import extract_session_episodes
from .synthesis import synthesize_session
from .subagent_extraction import extract_subagent_episode

DEFAULT_MODEL_ID = "global.anthropic.claude-sonnet-4-6"


def _resolve_session_id(session_dir: Path) -> str:
    """Extract session ID from session.json or fall back to the directory name."""
    session_path = session_dir / "session.json"
    if session_path.exists():
        try:
            data = json.loads(session_path.read_text(encoding="utf-8"))
            sid = data.get("id") or data.get("sessionId") or ""
            if sid:
                return sid
        except (json.JSONDecodeError, OSError):
            pass
    return session_dir.name


async def run_extraction_pipeline(
    session_dir: Path,
    out_dir: Path | None = None,
    concurrency: int = 5,
    model_id: str = DEFAULT_MODEL_ID,
    region: str | None = None,
    classifier_model_id: str | None = None,
    selection: SubAgentSelection | None = None,
) -> EpisodesOutput:
    """Run the full episodic extraction pipeline against a session directory.

    Orchestrates: load+adapt → sub-agent extraction (parallel) → session
    extraction (sequential) → synthesis → detect parallel interference →
    snapshot diffing → metrics → output.

    ``session_dir`` is a self-contained Kiro session directory (or a dump of
    one). ``region`` is required — the pipeline calls Amazon Bedrock; pass an
    explicit region or set AWS_REGION / AWS_DEFAULT_REGION before invoking.
    Progress is printed to stdout at each step transition.
    """
    if not region:
        raise ValueError(
            "region is required for Bedrock calls; pass region= explicitly or set "
            "AWS_REGION / AWS_DEFAULT_REGION."
        )

    # Nova Lite has only regional profiles — pick the one matching the region
    # unless the caller supplied an explicit classifier model id.
    if not classifier_model_id:
        classifier_model_id = classifier_model_id_for_region(region)

    session_id = _resolve_session_id(session_dir)
    # Analysis artifacts are written to out_dir, never into the live session
    # store. Defaults to session_dir only when reading a standalone dump.
    out_dir = out_dir or session_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Load transcript and adapt into the per-sub-agent shape
    print("load: reading session transcript...")
    demux_result: DemuxResult = load_demux(session_dir, session_id)

    subagent_count = sum(len(ex.sub_agents) for ex in demux_result.executions)
    print(
        f"demux: found {subagent_count} sub-agents across "
        f"{len(demux_result.executions)} executions",
    )

    # Collect all sub-agents with a flat list
    all_subagents: list[DemuxedSubAgent] = []
    subagent_execution_ids: dict[str, str] = {}  # subagent_id → execution_id
    for ex in demux_result.executions:
        for subagent in ex.sub_agents:
            all_subagents.append(subagent)
            subagent_execution_ids[subagent.subagent_id] = ex.execution_id

    # LLM clients: main (Sonnet) for episodes/synthesis, classifier (Nova) for intents.
    llm = ExtractionLLM(
        model_id=model_id, max_concurrency=concurrency, region=region
    )
    classifier = ExtractionLLM(
        model_id=classifier_model_id,
        max_concurrency=concurrency,
        region=region,
    )

    # Step 1b: Resolve sub-agent selection (scoped extraction). Zooms the
    # expensive per-sub-agent extraction onto a subset; session
    # extraction/synthesis still see only the selected episodes, so a scoped run
    # is a focused sub-analysis.
    selection = selection or SubAgentSelection()
    selected_subagents = await resolve_selection(all_subagents, selection, classifier)
    selected_count = len(selected_subagents)
    if selected_count != subagent_count:
        print(
            f"selection: {selected_count} of {subagent_count} sub-agents selected "
            f"for extraction",
        )

    # Step 2: Sub-agent extraction (parallel via asyncio.gather) over selection
    print(
        f"sub-agent extraction: 0/{selected_count} (concurrent: {concurrency})",
    )

    async def _extract_with_progress(
        subagent: DemuxedSubAgent, index: int
    ) -> SubAgentEpisode:
        """Extract a sub-agent episode and report progress."""
        # Find peer sub-agents (those that overlap temporally)
        peer_subagents = [
            s for s in all_subagents if s.subagent_id in subagent.overlapping_subagent_ids
        ]
        episode = await extract_subagent_episode(
            subagent,
            llm,
            peer_subagents or None,
            execution_id=subagent_execution_ids.get(subagent.subagent_id, ""),
        )
        print(
            f"sub-agent extraction: {index + 1}/{selected_count} "
            f"(concurrent: {concurrency})",
        )
        return episode

    # Run selected sub-agent extractions in parallel (semaphore limits concurrency)
    subagent_episodes: list[SubAgentEpisode] = list(
        await asyncio.gather(
            *[
                _extract_with_progress(subagent, i)
                for i, subagent in enumerate(selected_subagents)
            ]
        )
    )

    failed_count = sum(
        1 for se in subagent_episodes if se.status.value == "extraction_failed"
    )
    print(
        f"sub-agent extraction: {selected_count}/{selected_count} complete"
        + (f" ({failed_count} failed)" if failed_count else ""),
    )

    # Step 2b: Intent classification (cheap model) + intent/action mismatch signal.
    # Classify only the selected sub-agents (matches the episodes we produced).
    if selected_count:
        print(
            f"intent classification: {selected_count} sub-agents "
            f"(model: {classifier_model_id.split('.')[-1][:24]})",
        )
        episode_by_subagent = {se.subagent_id: se for se in subagent_episodes}
        intents = await asyncio.gather(
            *[
                classify_subagent_intent(subagent, classifier)
                for subagent in selected_subagents
            ]
        )
        mismatch_count = 0
        for subagent, subagent_intents in zip(selected_subagents, intents):
            episode = episode_by_subagent.get(subagent.subagent_id)
            if episode is None:
                continue
            episode.classified_intents = subagent_intents
            episode.intent_mismatch = is_intent_mismatch(
                subagent_intents, episode.edits
            )
            if episode.intent_mismatch:
                mismatch_count += 1
        print(
            f"intent classification: complete "
            f"({mismatch_count} intent/action mismatch(es))",
        )
    # Fold classifier usage (from selection and/or classification) into metrics
    llm.metrics.total_calls += classifier.metrics.total_calls
    llm.metrics.successful_calls += classifier.metrics.successful_calls
    llm.metrics.failed_calls += classifier.metrics.failed_calls
    llm.metrics.total_input_tokens += classifier.metrics.total_input_tokens
    llm.metrics.total_output_tokens += classifier.metrics.total_output_tokens

    # Step 3: Session extraction (sequential — each needs previous context)
    turn_count = len(demux_result.turns)
    print(f"session extraction: 0/{turn_count}")

    session_episodes = await extract_session_episodes(
        turns=demux_result.turns,
        subagent_episodes=subagent_episodes,
        executions=demux_result.executions,
        llm=llm,
        session_id=session_id,
    )

    print(f"session extraction: {turn_count}/{turn_count} complete")

    # Step 4: Synthesis
    print("synthesis: generating session summary...")

    session_summary = await synthesize_session(
        subagent_episodes=subagent_episodes,
        session_episodes=session_episodes,
        llm=llm,
    )

    print("synthesis: complete")

    # Step 5: Detect parallel interference
    _detect_parallel_interference(subagent_episodes, all_subagents)

    # Step 6: Annotate concurrency groups (already done during extraction, but
    # re-apply from demux overlap data to ensure consistency)
    _annotate_concurrency_groups(subagent_episodes, all_subagents)

    # Step 7: Extract usage metrics (mechanical, no LLM)
    print("metrics: extracting usage data...")
    metrics: SessionMetrics = extract_metrics(session_dir, session_id)
    if metrics.total_credits > 0:
        requests = (
            metrics.total_model_requests
            if metrics.total_model_requests is not None
            else "n/a"
        )
        print(
            f"metrics: {metrics.total_credits:.2f} credits, "
            f"{requests} model requests",
        )
    else:
        print("metrics: no usage data found")

    # Step 8: Snapshot-aware file-change analysis (mechanical, no LLM)
    print("snapshots: analyzing file changes...")
    snapshot_summary = analyze_snapshots(session_dir)
    print(
        f"snapshots: {snapshot_summary.files_touched} files, "
        f"{snapshot_summary.total_snapshots} snapshots",
    )

    # Step 9: Build output and write files
    result = EpisodesOutput(
        subagent_episodes=subagent_episodes,
        session_episodes=session_episodes,
        session_summary=session_summary,
    )

    print(
        f"output: writing episodes.json ({len(subagent_episodes)} sub-agent "
        f"episodes, {len(session_episodes)} session episodes)",
    )

    write_output(out_dir, result, metrics, snapshot_summary)

    print("output: wrote episodes.json")
    print("output: wrote summary.md")

    # Step 10: Write analysis metrics (LLM usage for the analysis itself)
    import json as json_mod

    analysis_metrics_path = out_dir / "analysis-metrics.json"
    analysis_metrics_path.write_text(
        json_mod.dumps(llm.metrics.to_dict(), indent=2) + "\n"
    )
    print(
        f"output: wrote analysis-metrics.json "
        f"({llm.metrics.successful_calls} calls, "
        f"{llm.metrics.total_tokens} tokens)",
    )

    return result


# --- File path extraction helpers for interference detection ---

# Tools that reference a file path via args.path (or args.paths list)
_PATH_TOOLS = frozenset(
    {
        "read_file",
        "read_files",
        "read_code",
        "fs_write",
        "fs_append",
        "str_replace",
        "get_diagnostics",
    }
)


def _extract_file_paths(records: list[Record]) -> set[str]:
    """Extract file paths referenced in a sub-agent's normalized record stream.

    Matches on the tool name (stable) and reads paths from the typed
    ``tool_args`` of each ``tool_call`` record.
    """
    paths: set[str] = set()

    for rec in records:
        if rec.kind != "tool_call":
            continue
        tool = rec.tool_name or ""
        args = rec.tool_args if isinstance(rec.tool_args, dict) else {}

        if tool in _PATH_TOOLS:
            path = args.get("path")
            if isinstance(path, str) and path:
                paths.add(path)
            path_list = args.get("paths")
            if isinstance(path_list, list):
                paths.update(p for p in path_list if isinstance(p, str))

        if tool == "delete_file":
            target = args.get("targetFile")
            if isinstance(target, str) and target:
                paths.add(target)

        if tool == "smart_relocate":
            for key in ("sourcePath", "destinationPath"):
                p = args.get(key)
                if isinstance(p, str) and p:
                    paths.add(p)

    return paths


def _detect_parallel_interference(
    subagent_episodes: list[SubAgentEpisode],
    all_subagents: list[DemuxedSubAgent],
) -> None:
    """Detect parallel interference between overlapping sub-agents.

    For each pair of temporally overlapping sub-agents, check if their action
    streams reference the same file paths. If they do, add
    ParallelInterference to both SubAgentEpisodes.
    """
    # Build lookups
    episode_lookup: dict[str, SubAgentEpisode] = {
        se.subagent_id: se for se in subagent_episodes
    }

    # Cache file paths per sub-agent
    paths_cache: dict[str, set[str]] = {}
    for subagent in all_subagents:
        paths_cache[subagent.subagent_id] = _extract_file_paths(subagent.records)

    # Check each pair of overlapping sub-agents for shared file paths
    processed_pairs: set[tuple[str, str]] = set()

    for subagent in all_subagents:
        if not subagent.overlapping_subagent_ids:
            continue

        subagent_paths = paths_cache.get(subagent.subagent_id, set())
        if not subagent_paths:
            continue

        for peer_id in subagent.overlapping_subagent_ids:
            # Avoid processing the same pair twice
            pair_key = tuple(sorted((subagent.subagent_id, peer_id)))
            if pair_key in processed_pairs:
                continue
            processed_pairs.add(pair_key)

            peer_paths = paths_cache.get(peer_id, set())
            contested = subagent_paths & peer_paths

            if not contested:
                continue

            # Add interference to both episodes
            for contested_path in contested:
                # Add to this sub-agent's episode
                episode_a = episode_lookup.get(subagent.subagent_id)
                if episode_a:
                    if episode_a.parallel_interference is None:
                        episode_a.parallel_interference = []
                    episode_a.parallel_interference.append(
                        ParallelInterference(
                            contested_resource=contested_path,
                            nature="read/write conflict",
                            other_subagent_ids=[peer_id],
                        )
                    )

                # Add to the peer sub-agent's episode
                episode_b = episode_lookup.get(peer_id)
                if episode_b:
                    if episode_b.parallel_interference is None:
                        episode_b.parallel_interference = []
                    episode_b.parallel_interference.append(
                        ParallelInterference(
                            contested_resource=contested_path,
                            nature="read/write conflict",
                            other_subagent_ids=[subagent.subagent_id],
                        )
                    )


def _annotate_concurrency_groups(
    subagent_episodes: list[SubAgentEpisode],
    all_subagents: list[DemuxedSubAgent],
) -> None:
    """Ensure concurrency_group on each SubAgentEpisode matches demux overlap data.

    Sub-agents with overlapping peers get their peer subagent_ids in
    concurrency_group. Sub-agents with no overlaps get None.
    """
    subagent_lookup: dict[str, DemuxedSubAgent] = {
        s.subagent_id: s for s in all_subagents
    }

    for episode in subagent_episodes:
        demux_subagent = subagent_lookup.get(episode.subagent_id)
        if demux_subagent and demux_subagent.overlapping_subagent_ids:
            episode.concurrency_group = demux_subagent.overlapping_subagent_ids
        else:
            episode.concurrency_group = None
