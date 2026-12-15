# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# SPDX-License-Identifier: MIT-0

"""Sub-agent-level signals: intent classification and intent/action mismatch.

Two signals live here:

1. **Dispatch-prompt length** — a purely mechanical measure. Long prompts mark
   sub-agents the orchestrator treated as high-context/high-risk; useful to
   correlate with action counts and outcomes.

2. **Intent vs action-profile mismatch** — the higher-value signal. Each
   sub-agent's dispatch prompt is classified into a `SubAgentIntent` by a *cheap*
   LLM (keyword matching is too brittle across spec-authoring styles).
   Read-oriented intents (verify / deploy / checkpoint) that nonetheless perform
   substantive file edits are flagged: a "verification gate" that rewrites 40
   files has absorbed work the plan scoped elsewhere, which is exactly the
   drawn-out-implementation smell we want to surface.

The classifier is intentionally decoupled from the (expensive) episode
extraction so it can run on a small model. It reuses the same Strands-based
`ExtractionLLM` wrapper, just with a different model id.
"""

from __future__ import annotations

import logging

from .demux import DemuxedSubAgent
from .labels import EDIT_TOOL_NAMES
from .llm import ExtractionLLM
from .models import (
    READ_ORIENTED_INTENTS,
    SubAgentIntent,
    SubAgentIntentClassification,
)

logger = logging.getLogger(__name__)

# Default cheap model for classification: Nova Lite. It is ~20x cheaper than
# Haiku and, on our benchmark, agreed with Haiku on 89% of tasks while producing
# the more useful judgment on the one consequential disagreement (a bundled
# verify+fix gate). Structured output via Strands works the same way.
#
# Nova Lite has only *regional* inference profiles (us./eu./apac.), not a
# `global.` one, so the correct profile depends on the deployment region. Use
# ``classifier_model_id_for_region()`` to pick it rather than hardcoding a
# region — a hardcoded prefix would break for colleagues in other regions.
_NOVA_LITE_BY_GEO = {
    "us": "us.amazon.nova-lite-v1:0",
    "eu": "eu.amazon.nova-lite-v1:0",
    "ap": "apac.amazon.nova-lite-v1:0",
}
_DEFAULT_NOVA_LITE = "us.amazon.nova-lite-v1:0"


def classifier_model_id_for_region(region: str | None) -> str:
    """Pick the regional Nova Lite inference profile for ``region``.

    Maps the region's geo prefix (``us-``/``eu-``/``ap-``) to the matching
    cross-region profile. Falls back to the US profile for unknown/empty
    regions; callers may always override with an explicit model id.
    """
    geo = (region or "").split("-", 1)[0].lower()
    return _NOVA_LITE_BY_GEO.get(geo, _DEFAULT_NOVA_LITE)

# A read-oriented task performing more than this many edits is flagged.
# One or two incidental edits (e.g. bumping a version in tasks.md) are tolerated;
# the anomaly we care about is a gate that quietly does remediation work.
INTENT_MISMATCH_EDIT_THRESHOLD = 2

_CLASSIFY_PROMPT = """\
Classify the intent of the following spec-task dispatch prompt.

Judge by what the task INSTRUCTS the agent to do, not by what an agent might be
tempted to do along the way. For example, "run the test suites and confirm both
are green" is a verification task even though fixing failures might be tempting.

Dispatch prompt:
---
{dispatch_prompt}
---
"""


def count_edits(subagent: DemuxedSubAgent) -> int:
    """Count file-mutating tool calls in a sub-agent's normalized record stream."""
    return sum(
        1
        for r in subagent.records
        if r.kind == "tool_call" and r.tool_name in EDIT_TOOL_NAMES
    )


async def classify_subagent_intent(
    subagent: DemuxedSubAgent, llm: ExtractionLLM
) -> list[SubAgentIntent]:
    """Classify a sub-agent's dispatched intent(s) via the cheap LLM (multi-label).

    Returns [SubAgentIntent.OTHER] on classification failure so the pipeline is
    resilient — a missed classification never blocks extraction.
    """
    prompt = _CLASSIFY_PROMPT.format(
        dispatch_prompt=(subagent.dispatch_prompt or "(no dispatch prompt)")[:6000]
    )
    result = await llm.extract(
        prompt=prompt,
        output_model=SubAgentIntentClassification,
        timeout=60.0,
    )
    if result is None:
        logger.warning(
            "Intent classification failed for sub-agent %s", subagent.subagent_id
        )
        return [SubAgentIntent.OTHER]
    intents = list(result.intents)  # type: ignore[attr-defined]
    return intents or [SubAgentIntent.OTHER]


def is_intent_mismatch(intents: list[SubAgentIntent], edits: int) -> bool:
    """True when a read-oriented intent label was assigned yet the sub-agent edited files.

    Multi-label aware: if ANY assigned label is read-oriented
    (verify/deploy/checkpoint) and the sub-agent performed substantive edits, it
    is a mismatch — this catches bundled prompts (e.g. verify+fix) that a
    single-label classifier would let slip through under the write-oriented label.
    """
    if not intents:
        return False
    has_read_oriented = any(i in READ_ORIENTED_INTENTS for i in intents)
    return has_read_oriented and edits > INTENT_MISMATCH_EDIT_THRESHOLD
