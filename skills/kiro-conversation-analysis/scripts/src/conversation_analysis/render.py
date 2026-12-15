# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# SPDX-License-Identifier: MIT-0

"""Render a normalized transcript to human-readable Markdown (no LLM).

This is a fast, deterministic view of a session — useful on its own for
reading a conversation and as a quick way to validate that the reader
(`transcript.py`) is interpreting the on-disk format correctly.
"""

from __future__ import annotations

from datetime import datetime, timezone

from .session_store import SessionMeta
from .transcript import Record, SubExecution, Transcript


def _ts(ms: int) -> str:
    if not ms:
        return ""
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime(
        "%Y-%m-%d %H:%M:%S"
    )


def _truncate(text: str, limit: int) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + " …"


def _render_record(rec: Record, tool_max: int) -> list[str]:
    """Render a single orchestrator record as Markdown lines."""
    lines: list[str] = []

    if rec.kind == "user":
        lines.append(f"### 🧑 User · {_ts(rec.timestamp_ms)}")
        lines.append("")
        lines.append(rec.text.strip() or "_(empty)_")
        lines.append("")

    elif rec.kind == "assistant":
        if rec.text.strip():
            lines.append(rec.text.strip())
            lines.append("")

    elif rec.kind == "tool_call":
        name = rec.tool_name or rec.action_type or "tool"
        arg_hint = ""
        for key in ("path", "command", "query", "targetFile"):
            if key in rec.tool_args:
                arg_hint = f" `{_truncate(str(rec.tool_args[key]), 100)}`"
                break
        lines.append(f"- 🔧 **{name}**{arg_hint}")

    elif rec.kind == "tool_result":
        marker = "❌" if rec.tool_success is False else "✅"
        body = _truncate(rec.text, tool_max)
        if body:
            lines.append(f"  - {marker} {body}")
        else:
            lines.append(f"  - {marker}")

    elif rec.kind == "sub_agent_start":
        lines.append(
            f"- 🤖 **sub-agent** `{rec.sub_agent_name}` "
            f"({(rec.sub_session_id or '')[:8]}) dispatched"
        )

    elif rec.kind == "sub_agent_complete":
        marker = "✅" if rec.status == "success" else "❌"
        note = f" — {_truncate(rec.error_message or '', 200)}" if rec.is_error else ""
        lines.append(
            f"- {marker} sub-agent ({(rec.sub_session_id or '')[:8]}) "
            f"{rec.status}{note}"
        )

    elif rec.kind == "tombstone":
        meta = rec.extra.get("metadata", {})
        n = meta.get("truncatedMessageCount", "?")
        lines.append(
            f"> ✂️ _Context summarized — {n} earlier messages truncated._"
        )
        lines.append("")

    elif rec.kind == "pending_interaction":
        lines.append(f"- ⏸️ _awaiting user_: {_truncate(rec.text, 120)}")

    elif rec.kind == "interaction_resolved":
        lines.append(
            f"  - ▶️ resolved: {rec.extra.get('selected_option') or rec.extra.get('outcome')}"
        )

    elif rec.kind == "hook_invoked":
        lines.append(f"- 🪝 hook `{rec.text}` ({rec.status})")

    # steering_inclusion, session_metadata, turn_start/end, session_event,
    # usage_summary, session_start, agent_note, model_route are intentionally
    # omitted from the readable transcript.

    return lines


def _render_sub_execution(sub: SubExecution, tool_max: int) -> list[str]:
    lines: list[str] = []
    marker = "✅" if sub.status == "completed" else "❌"
    label = (sub.dispatch_prompt or "").strip().splitlines()
    title = label[0] if label else sub.sub_session_id
    lines.append(f"### {marker} Sub-agent `{sub.sub_agent_name}` — {sub.sub_session_id[:8]}")
    lines.append("")
    lines.append(f"**Dispatch:** {_truncate(title, 300)}")
    lines.append("")
    if sub.status == "aborted" and sub.error_message:
        lines.append(f"**Aborted:** {_truncate(sub.error_message, 300)}")
        lines.append("")
    if sub.response:
        lines.append(f"**Result:** {_truncate(sub.response, 500)}")
        lines.append("")

    # Condensed action stream
    for rec in sub.records:
        lines.extend(_render_record(rec, tool_max))
    lines.append("")
    return lines


def render_transcript_markdown(
    transcript: Transcript,
    meta: SessionMeta | None = None,
    tool_result_max: int = 300,
    include_sub_executions: bool = True,
) -> str:
    """Render a full transcript to Markdown."""
    lines: list[str] = []

    # Header
    title = meta.title if meta else transcript.session_id
    lines.append(f"# {title}")
    lines.append("")
    if meta:
        lines.append(f"- **Session:** `{meta.session_id}`")
        lines.append(f"- **Agent mode:** {meta.agent_mode}")
        lines.append(f"- **Model:** {meta.model_id}")
        lines.append(f"- **Created:** {_ts(meta.created_at_ms)}")
        lines.append(f"- **Workspace:** {meta.workspace}")
        if meta.description:
            lines.append(f"- **Outcome:** {meta.description}")
    lines.append(
        f"- **Records:** {len(transcript.records)} · "
        f"**Sub-agents:** {len(transcript.sub_executions)} · "
        f"**Turns:** {len(transcript.turns)}"
    )
    if transcript.tombstones:
        lines.append(
            f"- **Note:** transcript was summarized "
            f"({len(transcript.tombstones)} truncation marker(s)); "
            "earlier messages may be absent."
        )
    lines.append("")
    lines.append("---")
    lines.append("")

    # Orchestrator conversation
    lines.append("## Conversation")
    lines.append("")
    for rec in transcript.records:
        lines.extend(_render_record(rec, tool_result_max))
    lines.append("")

    # Sub-agent detail
    if include_sub_executions and transcript.sub_executions:
        lines.append("---")
        lines.append("")
        lines.append("## Sub-agent Executions")
        lines.append("")
        for sub in transcript.sub_executions:
            lines.extend(_render_sub_execution(sub, tool_result_max))

    return "\n".join(lines)
