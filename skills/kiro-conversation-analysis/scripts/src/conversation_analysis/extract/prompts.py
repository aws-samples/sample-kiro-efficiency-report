# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# SPDX-License-Identifier: MIT-0

"""Prompt templates for LLM-based episodic extraction.

Each template uses `.format()` with named placeholders for dynamic content.
The extraction pipeline assembles context from demuxed data and passes it
through these templates to the LLM for structured extraction.

Field extraction guidance lives in Pydantic model Field descriptions (models.py),
NOT here. These prompts provide only context framing and data payloads.
"""

SUBAGENT_EXTRACTION_PROMPT = """\
You are analyzing a single sub-agent's work performed by an AI coding agent.

## Action State Semantics

- `Success` — tool call executed successfully
- `Canceled` — the model produced text narration instead of a tool call. \
This is NORMAL planning/communication behavior, NOT a failure. \
Do NOT interpret `Canceled` as an error or retry.
- `Error` — the action genuinely failed
- `Accepted` — passive action accepted (e.g., steering injection)

When assessing stuck loops, look for `Error` states and repeated identical tool \
invocations — not `Canceled` model actions.

## Sub-agent Dispatch Prompt

{dispatch_prompt}

## Condensed Action Stream

Each line: `action_type | tool_name_or_output | state`
Narration turns shown in full. Large tool results truncated to 500 chars.

{action_stream}

## Sub-agent Metadata

- Status: {status}
- Action count: {action_count}
- Duration: {duration}
{concurrency_context}
{stuck_loops}\
"""

SESSION_EXTRACTION_PROMPT = """\
You are analyzing one phase of a user-agent interaction within a coding \
session. A phase begins with a message the user typed and encompasses all \
agent work (task dispatches, orchestration, workflow runs) until the next \
message the user typed. Workflow events, step outputs and notifications that \
arrive during the phase are system events, not user requests; do not judge \
them as instructions.

## User Message

{user_message}

## How the Agent's Run Ended

{run_outcome}

## Previous Episode Context

{previous_episode_summary}

## Sub-agent Episode Summaries

{subagent_episode_summaries}

## Orchestrator Narration

{orchestrator_narration}\
"""

RUN_OUTCOME_TEXT = {
    "completed": "completed normally",
    "infrastructure": (
        "ended for an infrastructure reason (network drop, stalled model stream, "
        "a request that never reached the model, or the host process was lost); "
        "the agent did not choose to stop"
    ),
    "stopped": (
        "stopped by the user pressing stop before it finished; judge what the agent "
        "had done up to that point"
    ),
}

SYNTHESIS_PROMPT = """\
You are producing a session-level synthesis of an entire coding session. \
Identify patterns, root causes of user interventions, and actionable recommendations.

## Session Episode Summaries

{session_episode_summaries}

## Sub-agent Episode Summaries

{subagent_episode_summaries}

## Aggregated Statistics

- Total sub-agents: {total_subagents}
- Completed: {completed_subagents}
- Failed: {failed_subagents}
- Aborted: {aborted_subagents}
- User interventions (corrections of the agent's work): {intervention_count}

Runs with outcome 'infrastructure' ended for reasons outside the agent's and \
the user's control (network, stalled stream, lost host); attribute their \
retries to tool_limitation, not to the agent.

## Parallel Interference Data

{parallel_interference_data}

## Stuck Loop Summary

{stuck_loop_summary}\
"""
