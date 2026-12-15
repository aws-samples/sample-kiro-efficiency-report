# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# SPDX-License-Identifier: MIT-0

"""Output writer for episodic extraction results.

Produces episodes.json (structured Pydantic serialization) and summary.md
(human-readable Markdown rendering).
"""

from pathlib import Path

from .metrics import SessionMetrics
from .models import EpisodesOutput, SubAgentStatus
from .snapshots import SnapshotSummary, render_snapshot_markdown


def write_output(
    out_dir: Path,
    result: EpisodesOutput,
    metrics: SessionMetrics | None = None,
    snapshots: SnapshotSummary | None = None,
) -> None:
    """Write episodes.json and summary.md to the output folder."""
    # episodes.json — validated Pydantic model serialized
    episodes_path = out_dir / "episodes.json"
    episodes_path.write_text(result.model_dump_json(indent=2) + "\n")

    # summary.md — human-readable rendering
    summary_path = out_dir / "summary.md"
    summary_path.write_text(render_summary_markdown(result, metrics, snapshots))


def render_summary_markdown(
    result: EpisodesOutput,
    metrics: SessionMetrics | None = None,
    snapshots: SnapshotSummary | None = None,
) -> str:
    """Render session summary as Markdown.

    Sections:
    - Statistics (total, completed, failed, aborted sub-agents + interventions)
    - Usage Metrics (credits, model requests, per-tool breakdown)
    - Intervention Root Causes (numbered list)
    - Patterns (bulleted list)
    - Recommendations (numbered list)
    """
    summary = result.session_summary
    lines: list[str] = []

    # Title
    lines.append("# Session Summary")
    lines.append("")

    # Statistics
    lines.append("## Statistics")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("| --- | --- |")
    lines.append(f"| Total Sub-agents | {summary.total_subagents} |")
    lines.append(f"| Completed | {summary.completed_subagents} |")
    lines.append(f"| Failed | {summary.failed_subagents} |")
    lines.append(f"| Aborted | {summary.aborted_subagents} |")
    lines.append(f"| Interventions | {summary.intervention_count} |")
    lines.append("")

    # Sub-agent status breakdown (compact)
    completed = [
        e for e in result.subagent_episodes if e.status == SubAgentStatus.COMPLETED
    ]
    aborted = [
        e for e in result.subagent_episodes if e.status == SubAgentStatus.ABORTED
    ]
    failed = [
        e
        for e in result.subagent_episodes
        if e.status == SubAgentStatus.EXTRACTION_FAILED
    ]
    if completed or aborted or failed:
        lines.append(
            f"Sub-agents: {len(completed)} completed, {len(failed)} failed, "
            f"{len(aborted)} aborted"
        )
        lines.append("")

    # Usage Metrics
    if metrics and metrics.total_credits > 0:
        lines.append("## Usage Metrics")
        lines.append("")
        lines.append("| Metric | Value |")
        lines.append("| --- | --- |")
        lines.append(f"| Total Credits | {metrics.total_credits:.2f} |")
        lines.append(f"| Turns | {metrics.total_turns} |")
        if metrics.total_model_requests is not None:
            lines.append(f"| Model Requests | {metrics.total_model_requests} |")
        else:
            lines.append("| Model Requests | n/a |")
        lines.append(f"| Assistant Texts | {metrics.total_assistant_texts} |")
        total_tool_calls = sum(t.call_count for t in metrics.tool_usage)
        lines.append(f"| Tool Calls | {total_tool_calls} |")
        if metrics.max_context_usage_percentage is not None:
            lines.append(
                f"| Peak Context Usage | {metrics.max_context_usage_percentage:.1f}% |"
            )
        if metrics.total_model_requests:
            avg = metrics.total_credits / metrics.total_model_requests
            lines.append(f"| Avg Credits/Model Request | {avg:.4f} |")
        lines.append("")

        # Per-tool breakdown (top 15 by invocation count)
        if metrics.tool_usage:
            lines.append("### Tool Usage")
            lines.append("")
            lines.append("| Tool | Calls |")
            lines.append("| --- | ---: |")
            for tool in metrics.tool_usage[:15]:
                lines.append(f"| {tool.tool_name} | {tool.call_count} |")
            lines.append("")

        # Per-sub-agent breakdown (top 10 by duration ranking).
        # Columns are exact record counts: assistant_texts (prose turns),
        # tool_calls, tool_results, edits (file-editing subset of tool_calls).
        if metrics.sub_agents:
            lines.append("### Activity by Sub-agent (top 10)")
            lines.append("")
            lines.append(
                "Counts are exact record counts. `Texts` = assistant-prose turns "
                "(NOT total model invocations — a turn that only calls tools has "
                "no text record); `Tool Calls` / `Tool Results` = tool records; "
                "`Edits` = the file-editing subset of tool calls."
            )
            lines.append("")
            lines.append(
                "| Sub-agent | Texts | Tool Calls | Tool Results | Edits | Status |"
            )
            lines.append("| --- | ---: | ---: | ---: | ---: | --- |")
            for sa in metrics.sub_agents[:10]:
                label = sa.label or sa.subagent_id[:12]
                lines.append(
                    f"| {label} | {sa.assistant_texts} | {sa.tool_calls} | "
                    f"{sa.tool_results} | {sa.edits} | {sa.status} |"
                )
            lines.append("")

    # Intervention Root Causes
    lines.append("## Intervention Root Causes")
    lines.append("")
    if summary.intervention_root_causes:
        for i, entry in enumerate(summary.intervention_root_causes, 1):
            lines.append(f"{i}. **{entry.category.value}**: {entry.justification}")
    else:
        lines.append("No interventions identified.")
    lines.append("")

    # Patterns
    lines.append("## Patterns")
    lines.append("")
    if summary.patterns:
        for pattern in summary.patterns:
            lines.append(f"- {pattern}")
    else:
        lines.append("No patterns identified.")
    lines.append("")

    # Recommendations
    lines.append("## Recommendations")
    lines.append("")
    if summary.recommendations:
        for i, rec in enumerate(summary.recommendations, 1):
            lines.append(f"{i}. {rec}")
    else:
        lines.append("No recommendations.")
    lines.append("")

    # Sub-agent signals (intent/action mismatch + prompt-length outliers)
    section = _render_subagent_signals(result)
    if section:
        lines.append(section)

    # File changes (snapshot-derived)
    if snapshots is not None:
        section = render_snapshot_markdown(snapshots)
        if section:
            lines.append(section)

    return "\n".join(lines)


def _render_subagent_signals(result: EpisodesOutput) -> str:
    """Render intent/action-mismatch flags and dispatch-prompt-length outliers."""
    subagents = result.subagent_episodes
    if not subagents:
        return ""

    lines: list[str] = ["## Sub-agent Signals", ""]

    mismatches = [s for s in subagents if s.intent_mismatch]
    lines.append(
        f"**Intent / action mismatches:** {len(mismatches)} "
        "(read-oriented sub-agent that performed substantive edits)"
    )
    lines.append("")
    if mismatches:
        lines.append("| Sub-agent | Intents | Edits | Actions |")
        lines.append("| --- | --- | ---: | ---: |")
        for s in sorted(mismatches, key=lambda x: -x.edits):
            intents = ", ".join(i.value for i in s.classified_intents) or "?"
            label = s.subagent_label or s.subagent_id[:12]
            lines.append(f"| {label} | {intents} | {s.edits} | {s.actions} |")
        lines.append("")

    # Dispatch-prompt-length outliers (top 5 by token estimate)
    sized = [s for s in subagents if s.dispatch_prompt_tokens]
    if sized:
        top = sorted(sized, key=lambda x: -x.dispatch_prompt_tokens)[:5]
        lines.append("### Largest dispatch prompts")
        lines.append("")
        lines.append("| Sub-agent | ~Tokens | Actions |")
        lines.append("| --- | ---: | ---: |")
        for s in top:
            label = s.subagent_label or s.subagent_id[:12]
            lines.append(
                f"| {label} | {s.dispatch_prompt_tokens} | {s.actions} |"
            )
        lines.append("")

    return "\n".join(lines)
