# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# SPDX-License-Identifier: MIT-0

"""Sub-agent selection for scoped extraction.

The expensive part of the pipeline is per-sub-agent LLM episode extraction over
every sub-agent. When the metrics view has already pointed you at the interesting
sub-agents, you rarely want to pay for all of them. This module resolves a subset
of ``DemuxedSubAgent``s from cheap, mechanical criteria (plus one optional
cheap-LLM criterion), so ``extract`` can zoom in.

Criteria (combined as a union — a sub-agent is selected if it matches ANY given
criterion; with no criteria, all sub-agents are selected):

- ``subagent_prefixes`` — sub-session id prefixes (e.g. ``b2c718f9``).
- ``top``               — the N most active sub-agents by assistant-text turns.
- ``min_actions``       — sub-agents whose record count is at least N.
- ``mismatches_only``   — sub-agents flagged by the intent/action mismatch signal
                          (read-oriented intent + substantive edits). This is the
                          only criterion that needs the (cheap) classifier.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from .demux import DemuxedSubAgent
from .llm import ExtractionLLM
from .signals import classify_subagent_intent, count_edits, is_intent_mismatch


@dataclass
class SubAgentSelection:
    """Criteria for scoping which sub-agents get episode extraction.

    All-None / all-falsey means "select everything".
    """

    subagent_prefixes: tuple[str, ...] = ()
    top: int | None = None
    min_actions: int | None = None
    mismatches_only: bool = False

    @property
    def is_empty(self) -> bool:
        return not (
            self.subagent_prefixes
            or self.top
            or self.min_actions
            or self.mismatches_only
        )


def _assistant_texts(subagent: DemuxedSubAgent) -> int:
    """Activity proxy for ranking: assistant-prose turns in the sub-agent."""
    return sum(1 for r in subagent.records if r.kind == "assistant")


async def resolve_selection(
    subagents: list[DemuxedSubAgent],
    selection: SubAgentSelection,
    classifier: ExtractionLLM | None = None,
) -> list[DemuxedSubAgent]:
    """Resolve ``selection`` against ``subagents`` (order preserved).

    Returns the full list when no criteria are set. Criteria are unioned. The
    ``mismatches_only`` criterion classifies sub-agent intents via ``classifier``
    (required when that criterion is used).
    """
    if selection.is_empty:
        return list(subagents)

    selected_ids: set[str] = set()

    # Prefix match
    if selection.subagent_prefixes:
        for s in subagents:
            bare = s.subagent_id.replace("sess_", "")
            if any(
                s.subagent_id.startswith(p) or bare.startswith(p)
                for p in selection.subagent_prefixes
            ):
                selected_ids.add(s.subagent_id)

    # Top-N by activity
    if selection.top:
        ranked = sorted(subagents, key=_assistant_texts, reverse=True)
        selected_ids.update(s.subagent_id for s in ranked[: selection.top])

    # Minimum action count
    if selection.min_actions is not None:
        selected_ids.update(
            s.subagent_id for s in subagents if s.actions >= selection.min_actions
        )

    # Intent/action mismatches (needs the cheap classifier)
    if selection.mismatches_only:
        if classifier is None:
            raise ValueError(
                "mismatches_only selection requires a classifier LLM"
            )
        intents_list = await asyncio.gather(
            *[classify_subagent_intent(s, classifier) for s in subagents]
        )
        for s, intents in zip(subagents, intents_list):
            if is_intent_mismatch(intents, count_edits(s)):
                selected_ids.add(s.subagent_id)

    # Preserve original order
    return [s for s in subagents if s.subagent_id in selected_ids]
