# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# SPDX-License-Identifier: MIT-0

"""Classify how each typed message reacts to the agent's previous turn.

The person's own next message is the most direct evidence of whether the agent
got the last turn right: a message that says the agent was wrong or incomplete
is a correction, wherever the agent's narration was cut or misleading. This
module labels every typed message after the first with one small-model call,
seeing only the agent's closing narration before the message and the message
itself, so it is far cheaper than the full ``extract`` pipeline.

A retry after a run that ended for an infrastructure reason, or after the
person pressed stop, is labelled mechanically with no model call.
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from enum import Enum

from pydantic import BaseModel, Field

from ..transcript import Transcript
from .llm import ExtractionLLM


# On a manual review of six sessions, Haiku named what the agent got wrong
# precisely and caught corrections Nova Lite missed, while Nova Lite flagged
# the user's own typos and questions as corrections. The cost difference is
# small next to `extract`, so Haiku is the default.
CORRECTIONS_MODEL_ID = "global.anthropic.claude-haiku-5-5"


class ReactionKind(str, Enum):
    """How a typed message relates to the agent's previous turn."""

    CORRECTION = "correction"
    RETRY = "retry"
    REDIRECT = "redirect"
    ANSWER = "answer"
    REFINEMENT = "refinement"
    NEW_REQUEST = "new_request"


class MessageReactionExtraction(BaseModel):
    """Small-model classification target for one typed message."""

    kind: ReactionKind = Field(
        description=(
            "correction = the message says or implies the agent got something wrong, "
            "missed part of the request, misread it, or made an unneeded/unwanted "
            "move, and steers it back (e.g. 'no need to X', 'you forgot Y', "
            "'that's not what I meant', 'why didn't you…'). "
            "retry = asks the agent to try again or continue after an interruption. "
            "redirect = changes course or stops the agent for the user's own reasons, "
            "without saying the agent erred. "
            "answer = approves, confirms, answers the agent's question or picks an "
            "option it offered. "
            "refinement = adds detail or constraints to the same work without saying "
            "the agent was wrong. "
            "new_request = a different task. "
            "Choose correction only when the message itself shows THIS agent erred "
            "in its previous turn. Not corrections: the user fixing their own typo "
            "or changing their mind (redirect); agreeing with or choosing an option "
            "the agent recommended (answer); reporting what an external tool, scan "
            "or a different agent/conversation did (new_request or refinement); "
            "asking a question about the work (refinement)."
        ),
    )
    target: str = Field(
        description=(
            "For a correction: a few words naming what the agent got wrong. "
            "Empty otherwise."
        ),
    )
    evidence: str = Field(
        description="A short phrase quoted from the user's message that decided the label.",
    )


@dataclass
class MessageReaction:
    """The label for one typed message, with its position in the session."""

    turn_index: int
    message: str
    kind: ReactionKind | None
    target: str = ""
    evidence: str = ""
    source: str = "model"  # model | mechanical | failed
    previous_outcome: str | None = None


_RETRY = re.compile(
    r"^\W*(please\s+)?(try\s+again|continue|retry|resume|go\s+on|carry\s+on)\b", re.I
)

_PROMPT = """\
Classify the user's message by how it reacts to the AI coding agent's \
previous turn. Judge from the user's words; the agent's closing narration is \
there so you can tell an answer to its question from a correction of its work.

## The user's previous request (for context)
{previous_request}

## How the agent's previous run ended
{previous_outcome}

## The agent's closing narration before the message
{agent_tail}

## The user's message
{message}
"""

_OUTCOME_TEXT = {
    "completed": "completed normally",
    "infrastructure": "ended for an infrastructure reason (network, stalled stream, lost host)",
    "stopped": "the user pressed stop",
    None: "no run recorded",
}


def _agent_tail(transcript: Transcript, start: int, end: int, limit: int) -> str:
    """The agent's last narration between two record indexes, newest last."""
    parts: list[str] = []
    size = 0
    for rec in reversed(transcript.records[start:end]):
        if rec.kind != "assistant":
            continue
        text = rec.text.strip()
        if not text or text == "...":
            continue
        parts.append(text)
        size += len(text)
        if size >= limit:
            break
    tail = "\n\n".join(reversed(parts))
    return tail[-limit:] if tail else "(no narration recorded)"


def _previous_outcome(transcript: Transcript, prev_turn: int, this_turn: int) -> str | None:
    runs = transcript.runs_started_in(
        prev_turn, until_ms=transcript.turns[this_turn].timestamp_ms
    )
    outcomes = {r.outcome for r in runs}
    return next((o for o in ("infrastructure", "stopped", "completed") if o in outcomes), None)


async def classify_reactions(
    transcript: Transcript,
    llm: ExtractionLLM,
    narration_chars: int = 1500,
    message_chars: int = 1500,
) -> list[MessageReaction]:
    """Label every typed message after the first; see the module docstring."""
    human = [i for i, t in enumerate(transcript.turns) if t.is_human]
    pending: list[tuple[MessageReaction, str]] = []
    reactions: list[MessageReaction] = []
    for prev, cur in zip(human, human[1:]):
        turn = transcript.turns[cur]
        outcome = _previous_outcome(transcript, prev, cur)
        reaction = MessageReaction(
            turn_index=cur, message=turn.user_message, kind=None, previous_outcome=outcome
        )
        reactions.append(reaction)
        if outcome in ("infrastructure", "stopped") and _RETRY.search(turn.user_message):
            reaction.kind = ReactionKind.RETRY
            reaction.source = "mechanical"
            continue
        prompt = _PROMPT.format(
            previous_request=transcript.turns[prev].user_message[:400],
            previous_outcome=_OUTCOME_TEXT.get(outcome, outcome),
            agent_tail=_agent_tail(
                transcript,
                transcript.turns[prev].record_start_index,
                turn.record_start_index,
                narration_chars,
            ),
            message=turn.user_message[:message_chars],
        )
        pending.append((reaction, prompt))

    results = await asyncio.gather(
        *[llm.extract(prompt=p, output_model=MessageReactionExtraction, timeout=60.0) for _, p in pending]
    )
    for (reaction, _), result in zip(pending, results):
        if result is None:
            reaction.source = "failed"
            continue
        reaction.kind = result.kind  # type: ignore[attr-defined]
        reaction.target = result.target if reaction.kind is ReactionKind.CORRECTION else ""  # type: ignore[attr-defined]
        reaction.evidence = result.evidence  # type: ignore[attr-defined]
    return reactions


def correction_rate(reactions: list[MessageReaction]) -> float | None:
    """Corrections per labelled typed message (failed labels excluded)."""
    labelled = [r for r in reactions if r.kind is not None]
    if not labelled:
        return None
    return sum(1 for r in labelled if r.kind is ReactionKind.CORRECTION) / len(labelled)
