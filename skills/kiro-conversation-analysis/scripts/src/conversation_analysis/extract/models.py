# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# SPDX-License-Identifier: MIT-0

"""Pydantic models for episodic conversation analysis.

The unit of analysis is a **sub-agent** (one dispatched sub-agent's action
stream — a ``sub-executions/<id>.jsonl`` file). This is deliberately NOT called a
"task": the analyzer runs on any conversation, including ones that never touched a
spec, so "task" (which reads as a spec task) would be wrong. One sub-agent often
corresponds to one unit of work, but the honest noun is sub-agent.

Extraction models (suffixed with `Extraction`) serve as structured output targets
for LLM calls via Strands. Their Field descriptions are passed to the LLM as part
of the JSON schema, providing extraction guidance without duplicating it in prompts.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field, model_validator


class SubAgentStatus(str, Enum):
    COMPLETED = "completed"
    ABORTED = "aborted"
    EXTRACTION_FAILED = "extraction_failed"


class PhaseEndReason(str, Enum):
    """Why a session phase ended.

    completed: All sub-agents in the phase finished successfully.
    aborted: No sub-agents reached completion.
    interrupted: Phase cut short (user sent another message while sub-agents were
        running, or some sub-agents completed but others did not).
    """

    COMPLETED = "completed"
    ABORTED = "aborted"
    INTERRUPTED = "interrupted"


class ParallelInterference(BaseModel):
    contested_resource: str = Field(description="File path, branch, or service")
    nature: str = Field(description="Read/write conflict, merge conflict, etc.")
    other_subagent_ids: list[str]


class SubAgentProvenance(BaseModel):
    """Source location for a sub-agent episode's raw data."""

    execution_id: str


class SessionProvenance(BaseModel):
    """Source locations for a session episode's raw data."""

    session_id: str
    turn_index: int = Field(ge=0)
    execution_id: str
    subagent_episode_ids: list[str] = Field(default_factory=list)


class SubAgentIntent(str, Enum):
    """Classified intent of a sub-agent's dispatch prompt.

    Each intent implies an expected action profile. The write-oriented intents
    (implement, test, test_adapt, fix) are expected to edit files; the
    read-oriented intents (verify, deploy, checkpoint) are expected to run
    commands and read files but not (or barely) edit them.

    implement: Write or change production code/config to build a feature.
    test: Author new tests (unit/property/integration).
    test_adapt: Update existing tests to match moved/renamed code.
    fix: Repair a specific identified defect.
    verify: Run checks/suites and confirm a state (gate, verification sub-agent).
    deploy: Deploy or provision infrastructure.
    checkpoint: Bookkeeping — record timestamps, collect stats, git branch.
    other: None of the above clearly apply.
    """

    IMPLEMENT = "implement"
    TEST = "test"
    TEST_ADAPT = "test_adapt"
    FIX = "fix"
    VERIFY = "verify"
    DEPLOY = "deploy"
    CHECKPOINT = "checkpoint"
    OTHER = "other"


# Intents where substantive file edits contradict the dispatched intent.
# A sub-agent classified as one of these that performs many edits is anomalous.
READ_ORIENTED_INTENTS = frozenset(
    {SubAgentIntent.VERIFY, SubAgentIntent.DEPLOY, SubAgentIntent.CHECKPOINT}
)


class SubAgentEpisode(BaseModel):
    """Structured record for one sub-agent's work."""

    subagent_id: str
    subagent_label: str = Field(
        default="",
        description="Short human-readable label extracted from the dispatch prompt.",
    )
    dispatch_prompt_summary: str = Field(max_length=500)
    dispatch_prompt_chars: int = Field(
        default=0, ge=0, description="Length of the full dispatch prompt in characters."
    )
    dispatch_prompt_tokens: int = Field(
        default=0, ge=0, description="Approximate dispatch prompt length in tokens (chars/4)."
    )
    intent: str
    approach: str
    outcome: str
    assessment: str
    situation: str = ""
    status: SubAgentStatus
    classified_intents: list[SubAgentIntent] = Field(
        default_factory=list,
        description="LLM-classified intent label(s) of the dispatch prompt (multi-label).",
    )
    edits: int = Field(
        default=0, ge=0, description="Number of file-editing tool calls in this sub-agent."
    )
    intent_mismatch: bool = Field(
        default=False,
        description=(
            "True when any read-oriented intent label (verify/deploy/checkpoint) was "
            "assigned yet the sub-agent performed substantive file edits — a scope/gating "
            "anomaly (e.g. a verification gate that also did remediation)."
        ),
    )
    concurrency_group: list[str] | None = Field(
        default=None,
        description="subagent_ids of temporally overlapping sub-agents, null if no overlap",
    )
    parallel_interference: list[ParallelInterference] | None = None
    actions: int = Field(ge=0)
    provenance: SubAgentProvenance | None = None


class SubAgentOutcome(BaseModel):
    subagent_id: str
    subagent_label: str = ""
    outcome: str


class AgentResponse(str, Enum):
    """How the agent responded to the user's request.

    followed_instruction: Agent did what was asked, or took a sensible step
        toward it (delegating to a workflow, asking a needed clarifying question,
        confirming before a risky or irreversible action).
    partially_addressed: Agent finished its turn having done only part of what
        was asked, with no reason given for stopping.
    deviated: Agent did something clearly different from what was asked.
        Use only with clear evidence of ignoring or misunderstanding.
    interrupted: The run ended for an infrastructure reason (network, stalled
        stream, lost host) before the agent could finish. Not the agent's fault.
    insufficient_evidence: The narration shown does not let you tell what the
        agent did. Prefer this over guessing.
    """

    FOLLOWED_INSTRUCTION = "followed_instruction"
    PARTIALLY_ADDRESSED = "partially_addressed"
    DEVIATED = "deviated"
    INTERRUPTED = "interrupted"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class InflectionCategory(str, Enum):
    """Classification of how a user message relates to the previous episode.

    continuation: User continues the same thread (confirming, providing input, answering a question).
    new_goal: User introduces a genuinely different topic/task unrelated to the previous episode.
    correction: User intervenes because the agent's work is wrong, stuck, or broken.
    refinement: User adds detail/constraints to same work without contradicting it.
    """

    CONTINUATION = "continuation"
    NEW_GOAL = "new_goal"
    CORRECTION = "correction"
    REFINEMENT = "refinement"


class SessionEpisode(BaseModel):
    """Structured record for one phase of user-agent interaction."""

    episode_index: int = Field(ge=0)
    user_message_summary: str = Field(max_length=500)
    user_intent: str
    agent_response: AgentResponse
    agent_response_evidence: str | None = None
    # Mechanical, from the session store: whether a person typed the message,
    # how the run(s) it started ended, and how many system events (workflow
    # events, notifications) arrived before the next typed message.
    is_human: bool = True
    run_outcomes: list[str] = Field(default_factory=list)
    system_events: int = Field(ge=0, default=0)
    subagent_outcomes: list[SubAgentOutcome] = Field(default_factory=list)
    inflection_category: InflectionCategory | None = None
    inflection_analysis: str | None = None
    phase_end_reason: PhaseEndReason
    actions: int = Field(ge=0, default=0)
    tool_calls: int = Field(ge=0, default=0)
    assistant_texts: int = Field(ge=0, default=0)
    provenance: SessionProvenance | None = None


class InterventionRootCause(str, Enum):
    """Root cause category for a user intervention.

    spec_underspecification: The user's request, spec or design lacked a constraint or detail the agent could not have known. Not for the agent's own mistakes.
    agent_reasoning_failure: The agent made a logic error, missed available context, stated or suggested something wrong (e.g. a command or flag that does not exist), or implemented something incorrectly.
    tool_limitation: A tool behaved unexpectedly or blocked execution due to environmental constraints.
    external_service_constraint: An AWS or third-party service rejected an approach that was valid per documentation.
    incomplete_implementation: The agent produced partial work that omitted required elements.
    uncategorized: None of the above clearly apply.
    """

    SPEC_UNDERSPECIFICATION = "spec_underspecification"
    AGENT_REASONING_FAILURE = "agent_reasoning_failure"
    TOOL_LIMITATION = "tool_limitation"
    EXTERNAL_SERVICE_CONSTRAINT = "external_service_constraint"
    INCOMPLETE_IMPLEMENTATION = "incomplete_implementation"
    UNCATEGORIZED = "uncategorized"


class SessionSummary(BaseModel):
    """Session-level synthesis across all episodes."""

    total_subagents: int = Field(ge=0)
    completed_subagents: int = Field(ge=0)
    failed_subagents: int = Field(ge=0)
    aborted_subagents: int = Field(ge=0)
    intervention_count: int = Field(ge=0)
    intervention_root_causes: list[InterventionRootCauseEntry] = Field(
        default_factory=list
    )
    patterns: list[str] = Field(default_factory=list, max_length=20)
    recommendations: list[str] = Field(default_factory=list, max_length=20)

    @model_validator(mode="after")
    def total_equals_sum(self) -> SessionSummary:
        expected = (
            self.completed_subagents + self.failed_subagents + self.aborted_subagents
        )
        if self.total_subagents != expected:
            raise ValueError(
                f"total_subagents ({self.total_subagents}) != completed + failed + "
                f"aborted ({expected})"
            )
        return self


class EpisodesOutput(BaseModel):
    """Top-level output schema for episodes.json."""

    subagent_episodes: list[SubAgentEpisode] = Field(default_factory=list)
    session_episodes: list[SessionEpisode] = Field(default_factory=list)
    session_summary: SessionSummary


# ---------------------------------------------------------------------------
# LLM Extraction Models
#
# These are the structured_output_model targets for Strands Agent calls.
# Field descriptions become part of the JSON schema sent to the LLM,
# providing extraction guidance directly in the schema constraint.
# ---------------------------------------------------------------------------


class SubAgentEpisodeExtraction(BaseModel):
    """LLM extraction target for a single sub-agent episode."""

    situation: str = Field(
        description=(
            "State of the codebase/environment when the sub-agent started. "
            "What preconditions or constraints were relevant?"
        ),
    )
    intent: str = Field(
        description="What the agent was trying to accomplish, derived from the dispatch prompt.",
    )
    approach: str = Field(
        description=(
            "How the agent tackled the work. Identify tools invoked (by name and count), "
            "incorporate the agent's stated reasoning from narration turns, and characterize "
            "the strategy as an ordered sequence of phases "
            "(e.g. 'read files → write code → run tests → fix errors')."
        ),
    )
    outcome: str = Field(
        description=(
            "Final result of the sub-agent. If aborted, describe what was left incomplete."
        ),
    )
    assessment: str = Field(
        description=(
            "Evaluation of the agent's reasoning quality. Consider: "
            "stuck loops (3+ consecutive identical failing attempts without changing approach), "
            "repeated failures (same error 2+ times), "
            "whether alternative approaches were explored after failure, "
            "and overall efficiency. "
            "Scale detail to sub-agent complexity — brief for simple work, thorough for complex."
        ),
    )


class SessionEpisodeExtraction(BaseModel):
    """LLM extraction target for a session phase."""

    user_intent: str = Field(
        description="One-sentence summary of what the user asked or directed.",
    )
    agent_response: AgentResponse = Field(
        description=(
            "How the agent responded to the user's request. Judge only what the "
            "narration and sub-agent summaries show. "
            "followed_instruction also covers sensible steps toward the request: "
            "delegating to a workflow, asking a needed clarifying question, or "
            "confirming before a risky or irreversible action (merging, deleting, "
            "deploying). partially_addressed means the agent ended its turn with "
            "part of the request undone and no such reason. "
            "Use 'interrupted' only when the run outcome says the run ended for an "
            "infrastructure reason; a run the user stopped is not interrupted. Use "
            "'insufficient_evidence' rather than guessing."
        ),
    )
    agent_response_evidence: str = Field(
        description=(
            "One sentence citing the specific agent action or narration (quote a "
            "short phrase) that supports the agent_response label. If you cannot "
            "cite anything concrete, the label must be insufficient_evidence."
        ),
    )
    inflection_category: InflectionCategory | None = Field(
        default=None,
        description=(
            "Relationship between this user message and the PREVIOUS episode. "
            "Set to null for episode 0 (first message)."
        ),
    )
    inflection_analysis: str | None = Field(
        default=None,
        description=(
            "Brief explanation of the inflection classification. "
            "Set to null for episode 0."
        ),
    )
    phase_end_reason: PhaseEndReason


class InterventionRootCauseEntry(BaseModel):
    """A single root cause entry for a user intervention."""

    category: InterventionRootCause
    justification: str = Field(description="One-sentence explanation.")


class SubAgentIntentClassification(BaseModel):
    """LLM classification target for a sub-agent's dispatched intent.

    Cheap, single-purpose call: read the dispatch prompt and classify what kind
    of work it asks for. Deliberately independent of the (expensive) episode
    extraction so it can run on a cheaper model.
    """

    intents: list[SubAgentIntent] = Field(
        description=(
            "ALL kinds of work the dispatch prompt asks for — a sub-agent may legitimately "
            "have more than one (e.g. a 'verification gate' prompt that also embeds a "
            "'known issue to FIX' is both 'verify' and 'fix'). List every intent the "
            "prompt INSTRUCTS, not what an agent might drift into. "
            "Definitions: 'verify' = run checks/suites and confirm a state; "
            "'deploy' = provision/deploy infrastructure; 'test' = author new tests; "
            "'test_adapt' = update existing tests to moved/renamed code; "
            "'fix' = repair a named defect; 'implement' = write/change production code; "
            "'checkpoint' = bookkeeping (timestamps, stats, branch creation); "
            "'other' only if genuinely unclear. Return at least one."
        )
    )
    reasoning: str = Field(
        description="One short sentence citing the phrase(s) in the prompt that determined the intent(s).",
    )


class SessionSummaryExtraction(BaseModel):
    """LLM extraction target for session synthesis."""

    intervention_root_causes: list[InterventionRootCauseEntry] = Field(
        default_factory=list,
        description="Root cause for each user intervention.",
    )
    patterns: list[str] = Field(
        default_factory=list,
        max_length=20,
        description=(
            "Patterns across the session: failure modes in 2+ sub-agents, "
            "successful strategies, correlations between parallel interference and failures. "
            "Up to 20, prioritized by impact."
        ),
    )
    recommendations: list[str] = Field(
        default_factory=list,
        max_length=10,
        description=(
            "1-10 actionable recommendations. Each must reference a specific finding "
            "(root cause or pattern) and specify a concrete change to spec quality, "
            "steering rules, sub-agent decomposition, or agent behavior."
        ),
    )
