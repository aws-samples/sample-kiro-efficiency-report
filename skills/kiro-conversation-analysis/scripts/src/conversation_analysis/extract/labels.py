# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# SPDX-License-Identifier: MIT-0

"""Mechanical short-label extraction from a sub-agent dispatch prompt.

Deterministic, no LLM. Used by both the metrics view (to make the per-task
table readable) and task-episode extraction. Kept dependency-free so any module
can import it without cycles.
"""

from __future__ import annotations

import re

# Tools that mutate files, matched on the normalized tool name. Shared by the
# signals (mismatch detection) and metrics (per-task edit counts) modules so
# there is a single source of truth for what counts as an "edit".
EDIT_TOOL_NAMES = frozenset(
    {"str_replace", "fs_write", "fs_append", "delete_file", "smart_relocate"}
)

# A spec task heading: "Task 3.9: <title>", "Execute task 12.2: ...", or
# 'Execute Task "11.1 Record the end timestamp"'. Anchored so it only matches a
# real heading — the number must be immediately followed by ':' or (inside a
# quote) a space — never a possessive ("Task 9.1's") or a paren ("task 5.4)")
# buried in prose.
_TASK_HEADING_RE = re.compile(
    r'(?:^|\n)\s*(?:Execute\s+)?Task\s+(\d+(?:\.\d+)?)\s*:\s*([^\n]+)',
    re.IGNORECASE,
)
_TASK_HEADING_QUOTED_RE = re.compile(
    r'(?:Execute\s+)?Task\s+"(\d+(?:\.\d+)?)\s+([^"\n]+)"',
    re.IGNORECASE,
)

# "Phase P2 test-adaptation task.", "Phase P4 consumer wiring (...)." — the
# descriptor the task runner puts on the opening line. Good fallback label.
_PHASE_DESCRIPTOR_RE = re.compile(
    # Stop at sentence end (". " or newline), but allow decimals like "9.1".
    r"Phase\s+P\d(?:\.(?!\s)|[^.\n])*",
    re.IGNORECASE,
)

# Boilerplate opening fragments to strip/skip.
_BOILERPLATE_PREFIXES = (
    "execute this single spec task and nothing more",
    "execute this task and nothing more",
    "execute this single fix task and nothing more",
    "spec path:",
    "workspace root:",
    "mandatory:",
    "context:",
    "read design.md",
    "read requirements.md",
)


def _clean(text: str, max_len: int) -> str:
    return " ".join(text.split()).strip(" .:\"")[:max_len]


def extract_task_label(dispatch_prompt: str | None, max_len: int = 100) -> str:
    """Return a short, human-readable label for a task's dispatch prompt.

    Preference order:
    1. An explicit spec task heading — "3.9: Run the runtime and agent unit suites".
    2. The "Phase Px <descriptor>" opening tag — "Phase P2 test-adaptation task".
    3. The first non-boilerplate line, truncated.
    """
    if not dispatch_prompt:
        return ""

    m = _TASK_HEADING_RE.search(dispatch_prompt) or _TASK_HEADING_QUOTED_RE.search(
        dispatch_prompt
    )
    if m:
        return _clean(f"{m.group(1)}: {m.group(2)}", max_len)

    m = _PHASE_DESCRIPTOR_RE.search(dispatch_prompt)
    if m:
        return _clean(m.group(0), max_len)

    for raw in dispatch_prompt.splitlines():
        line = raw.strip()
        if not line:
            continue
        low = line.lower()
        # Strip a leading boilerplate sentence, keep any real content after it.
        for pref in _BOILERPLATE_PREFIXES:
            if low.startswith(pref):
                line = line[len(pref):].lstrip(" .:")
                break
        if line:
            return _clean(line, max_len)

    return ""
