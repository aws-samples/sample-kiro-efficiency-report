# Kiro Data Structure — Reverse-Engineered Reference

Last updated: 2026-09-01

This document captures how the Kiro IDE persists chat/agent sessions on disk. This is not a public API — the layout changes between Kiro versions. A 2026 storage rework moved sessions out of the VS Code global-storage area into a dedicated `~/.kiro/sessions/` tree with a per-session directory and JSONL streams. The current format is documented first; the previous format is preserved at the end as a historical appendix (the skill no longer reads it).

## Storage Location

Sessions live in a per-workspace, per-session directory tree:

```
~/.kiro/sessions/<workspaceHash>/<sessionId>/
```

- `<workspaceHash>` — an opaque hex hash bucketing sessions by workspace (e.g. `33946a7464587c5c`). Reserved buckets `_global` and `cli` are not per-workspace session collections and are skipped by the reader.
- `<sessionId>` — the session id, prefixed `sess_` (e.g. `sess_<uuid>`). Some older/other agents write bare-UUID session dirs without the prefix.

There is **no central `sessions.json` index** anymore. Discovery is a glob over `~/.kiro/sessions/*/*/session.json`.

> Note: the VS Code global-storage SQLite DBs still hold small pieces of session-adjacent state — the per-workspace `state.vscdb` `kiro.kiroAgent` key records `sessionPanels.entries` (the sidebar panel id→title list), and `agentSessions.*` caches — but the conversation content itself lives in the `~/.kiro/sessions/` tree described here.

## Per-Session Directory Layout

```
~/.kiro/sessions/<workspaceHash>/<sessionId>/
├── session.json              # session metadata
├── messages.jsonl            # orchestrator transcript, one JSON record per line
├── sub-executions/
│   └── <subSessionId>.jsonl  # one file per sub-agent, same record shape
├── snapshots/
│   └── <snapshotId>/
│       ├── .hash             # content hash of the snapshotted file
│       └── <workspace-relative-path>   # the file's content at that point
├── publish.cursor            # sync bookkeeping (ignored)
└── publish-sub.cursor        # sync bookkeeping (ignored)
```

Key structural change from the previous format: **the IDE now separates the orchestrator stream from each sub-agent into distinct files**. There is no `subExecutionId` demux to perform and no `specAgent`/`invokeSubAgent` child-following across a shared account directory — each sub-agent's action stream is its own `sub-executions/<subSessionId>.jsonl`.

## `session.json`

Session metadata (no leaked global app state, unlike the previous format).

```json
{
  "schemaVersion": "1.0.0",
  "dataModelVersion": 1,
  "id": "sess_<uuid>",
  "title": "Example session title",
  "agentMode": "spec",
  "workspacePaths": ["/path/to/workspace"],
  "rootPaths": ["/path/to/workspace"],
  "createdAt": "2026-08-29T22:14:25.847Z",
  "lastModifiedAt": "2026-08-30T10:30:21.317Z",
  "modelId": "auto",
  "autopilot": true,
  "status": "idle",
  "description": "Auto-generated outcome summary ..."
}
```

| Field              | Description                                                          |
| ------------------ | -------------------------------------------------------------------- |
| `id`               | Session id (the `sess_...` directory name)                           |
| `title`            | Conversation title (matches the sidebar panel title)                 |
| `agentMode`        | `"spec"` or `"vibe"`                                                 |
| `workspacePaths`   | Array of workspace paths; first entry is the primary workspace       |
| `createdAt`        | ISO 8601 creation timestamp                                          |
| `lastModifiedAt`   | ISO 8601 last-modified timestamp                                     |
| `modelId`          | Model selection (`"auto"` or a concrete id)                          |
| `status`           | Session status (`"idle"`, …)                                         |
| `description`      | Auto-generated outcome summary (present on completed sessions)       |
| `schemaVersion`    | Schema version string (e.g. `"1.0.0"`)                               |
| `dataModelVersion` | Integer data-model version — **gate on this** to detect future drift |

**Version gating:** the reader records `dataModelVersion` and warns when it exceeds the version it was validated against, rather than silently returning no data (the pre-rework failure mode, where a format change surfaced only as "No sessions found").

## Record Shape (JSONL)

Both `messages.jsonl` and every `sub-executions/<id>.jsonl` are newline-delimited JSON. **Each line is a wrapper** carrying the id, timestamp, and a typed payload:

```json
{"id": "dc365ee7-...", "timestamp": "2026-08-29T22:14:26.013Z", "payload": { "type": "user", "content": "..." }}
```

- **The timestamp is on the wrapper**, not inside the payload. (In the previous format, timing lived on the action objects as `emittedAt`/`startTime`.)
- `payload.type` discriminates the record.

### Payload types

| `payload.type`          | Key fields                                                                   | Notes                                                            |
| ----------------------- | ---------------------------------------------------------------------------- | ---------------------------------------------------------------- |
| `user`                  | `content`                                                                    | A user message (turn boundary)                                   |
| `assistant`             | `content`, `operationType`, `executionId`                                    | Agent narration / text output                                    |
| `tool_call`             | `toolCallId`, `toolName`, `actionType`, `args`, `kind`, `status`             | A tool invocation. `toolName` is the stable identity (see below) |
| `tool_result`           | `toolCallId`, `content`, `success` (bool), `durationMs`                      | Result of a tool call; `success:false` marks a failure           |
| `sub_agent_start`       | `subSessionId`, `subAgentName`, `prompt`, `parentExecutionId`, `explanation` | Dispatch of a sub-agent; `subSessionId` names its jsonl file     |
| `sub_agent_complete`    | `subSessionId`, `status`, `response`, `errorMessage`                         | Sub-agent completion; `status != "success"` = aborted/error      |
| `turn_start`            | `executionId`                                                                | Start of an agent turn                                           |
| `turn_end`              | `executionId`, `stopReason`                                                  | End of an agent turn                                             |
| `usage_summary`         | `promptTurnSummaries[]`, `elapsedTime`, `requestIds`, `status`               | Per-turn credit/tool usage (orchestrator stream only). See below |
| `session_metadata`      | `key`, `value`                                                               | Misc metadata; `key == "contextUsage"` → `value.usagePercentage` |
| `steering_inclusion`    | `documents[]`                                                                | Steering documents injected into context                         |
| `pending_interaction`   | `toolCallId`, `interactionType`, `question`, `options[]`                     | Awaiting a user decision (e.g. tool approval)                    |
| `interaction_resolved`  | `toolCallId`, `outcome`, `selectedOption`                                    | Resolution of a pending interaction                              |
| `ContextualHookInvoked` | `hookId`, `name`, `hookActionType`, `status`                                 | An agent hook fired                                              |
| `session_event`         | `category`, `context`                                                        | Lifecycle events (e.g. `session_pause`)                          |
| `tombstone`             | `kind`, `effectiveFromMessageId`, `metadata`                                 | Summarization/truncation marker (see below)                      |

### `tool_call` identity: `toolName` vs `actionType`

A `tool_call` carries **both** a `toolName` (the tool's stable name, e.g. `str_replace`, `fs_write`, `execute_bash`, `read_file`) and an `actionType` (the semantic verb, e.g. `replace`, `create`, `run_command`, `read_files`). These are **not** interchangeable:

| `toolName`     | `actionType`       |
| -------------- | ------------------ |
| `str_replace`  | `replace`          |
| `fs_write`     | `create` / `write` |
| `delete_file`  | `delete`           |
| `execute_bash` | `run_command`      |
| `read_file`    | `read_files`       |
| `grep_search`  | `search`           |
| `read_code`    | `readCode`         |

**Always key mechanical predicates (edit detection, path extraction, tool-usage counts) on `toolName`.** Matching a tool-name set against `actionType` silently matches nothing — this was the cause of a real `count_edits`-returns-zero bug during the rewrite.

### `tool_call` ↔ `tool_result` correlation

A result is paired to its call by `toolCallId`. An error is `tool_result.success == false`. A sub-agent failure is `sub_agent_complete.status != "success"` (e.g. `"error"` with an `errorMessage` such as a timeout/abort).

### `usage_summary`

Present in the **orchestrator** stream only (not per sub-execution), one record per turn:

```json
{
  "type": "usage_summary",
  "promptTurnSummaries": [
    { "unit": "credit", "unitPlural": "credits", "usage": 737.83, "usedTools": ["task_list", "..."] }
  ],
  "elapsedTime": 37000,
  "requestIds": ["..."],
  "status": "success"
}
```

- `promptTurnSummaries[].usage` is the credit cost; sum across records for the session total.
- `usedTools` is a flat list aggregated across the whole turn (including sub-agents).
- **Per-model-call credit breakdown is no longer available.** Unlike the previous format (one `usageSummary` entry per `model` action, demuxable by `subExecutionId`), credits are now reported per turn. Per-task *credit* attribution is therefore not derivable; the skill reports per-task **model-call counts** (from each sub-execution's `assistant` records) instead.

### Context usage

There is no top-level `contextUsagePercentage` field. Context usage is emitted as repeated `session_metadata` records with `key == "contextUsage"` and `value.usagePercentage` (a float 0–100). Peak context = max over those records.

### `tombstone` (summarization)

When a session's context is auto-compacted, a `tombstone` record marks the truncation:

```json
{ "type": "tombstone", "kind": "summarization", "effectiveFromMessageId": "dc365ee7-...", "metadata": { "truncatedMessageCount": 882, "truncatedAt": "2026-08-30T10:17:55.250Z" } }
```

This means `messages.jsonl` may not contain the full early history — earlier messages were summarized away. The reader surfaces this so downstream analysis knows the transcript is partial.

## Data Linkage Model

The linkage is far simpler than the previous format — no cross-file scanning, no runtime-only IDs.

```
session.json (id: sess_<uuid>)
    │
    ▼
messages.jsonl  (orchestrator stream)
    ├── user                         ← turn boundary
    ├── assistant / tool_call / tool_result / ...
    ├── sub_agent_start   { subSessionId: "21a7a28e-..." }  ─────┐
    ├── ...                                                      │
    └── sub_agent_complete { subSessionId: "21a7a28e-...", status } 
                                                                 ▼
                          sub-executions/21a7a28e-....jsonl  (that sub-agent's own stream)
                              ├── steering_inclusion
                              ├── assistant / tool_call / tool_result / ...
                              └── (records also carry subExecutionId + _meta.kiro.agentSubtaskId)
```

| From                 | To                   | Attribute                                      | Notes                                            |
| -------------------- | -------------------- | ---------------------------------------------- | ------------------------------------------------ |
| orchestrator record  | sub-agent stream     | `sub_agent_start.subSessionId`                 | Equals the `sub-executions/<id>.jsonl` filename  |
| sub-agent completion | sub-agent stream     | `sub_agent_complete.subSessionId`              | Same id; carries final `status` + `errorMessage` |
| sub-agent record     | its owning sub-agent | `subExecutionId` / `_meta.kiro.agentSubtaskId` | Redundant with the filename                      |

### Turns

A **turn** is the span of orchestrator records from one `user` record up to the next `user` record (or end of stream). There is a single orchestrator stream per session — no `chat-agent` → `spec-generation` wrapper indirection.

### Traversal

**Session → all streams:** read `messages.jsonl`; for each `sub_agent_start`, open `sub-executions/<subSessionId>.jsonl`. Sub-agent files with no matching `sub_agent_start` (rare) are still included best-effort.

**Sub-agent → session:** the sub-agent file lives inside the session directory; its parent execution id is on `sub_agent_start.parentExecutionId`.

**Temporal overlap (parallel sub-agents):** compare sub-executions' first/last record timestamps. Overlapping time ranges indicate concurrently-running sub-agents (used for parallel-interference detection). Attribution no longer requires demuxing an interleaved array — each sub-agent's records are already in their own file.

## Snapshots

`snapshots/<snapshotId>/` is a content-addressed capture of a single workspace file at a point in time:

- `.hash` — the content hash (enables dedup of no-op re-snapshots).
- `<workspace-relative-path>` — the file's content (one file per snapshot dir).

The same logical path is snapshotted repeatedly as the session edits it, so the ordered sequence of snapshots for a path is that file's within-session edit history. This enables per-file change counts and diffs between consecutive versions — a capability the previous execution-log format could not support cleanly. Ordering is by snapshot-dir mtime with the snapshot id as a stable tiebreaker (mtime is unreliable for checked-in fixtures).

## Example: a spec-mode session

- `session.json`: `agentMode: spec`, `modelId: auto`, an auto-generated title
- `messages.jsonl`: 1046 records, 3 turns, 47 `sub_agent_start` / 47 `sub_agent_complete`, 1 `tombstone` (882 messages truncated by summarization)
- `sub-executions/`: 47 files (46 completed, 1 aborted on a 3,600,000 ms timeout)
- `snapshots/`: 303 snapshots across ~50 distinct files
- Peak context usage: 80.3% (from `session_metadata` `contextUsage` records)
- Total credits: ~743 (summed from `usage_summary` `promptTurnSummaries`)

## Glossary

**Session directory** — `~/.kiro/sessions/<workspaceHash>/<sessionId>/`, the self-contained home of one conversation: `session.json`, `messages.jsonl`, `sub-executions/`, `snapshots/`.

**Orchestrator stream** — `messages.jsonl`, the top-level agent conversation (user turns, assistant narration, tool calls/results, sub-agent lifecycle, usage, metadata).

**Sub-execution** — one sub-agent's action stream, stored as `sub-executions/<subSessionId>.jsonl`. Named by the `subSessionId` on the dispatching `sub_agent_start`.

**Record** — one line of a JSONL stream: `{id, timestamp, payload}`. The `timestamp` (ISO 8601) is on the wrapper; `payload.type` discriminates the record.

**Turn** — the span of orchestrator records between consecutive `user` records.

**Tombstone** — a `summarization` marker indicating earlier messages were compacted out of `messages.jsonl`; the transcript from that point back is incomplete.

**`toolName` vs `actionType`** — a `tool_call` carries both; `toolName` is the stable tool identity (`str_replace`), `actionType` the semantic verb (`replace`). Key mechanical logic on `toolName`.

**Snapshot** — a content-addressed capture (`snapshots/<id>/.hash` + one file) of a workspace file at a point in time; the ordered snapshots for a path form its within-session edit history.

**`dataModelVersion`** — integer version in `session.json`; gate on it to detect future format drift loudly instead of silently reading nothing.

---

# Appendix: Previous Format (pre-2026 rework) — HISTORICAL

The layout below is **no longer used** and the skill no longer reads it. It is retained because (a) old sessions on long-lived machines may still exist in this form, and (b) it documents what changed and why the reader was rewritten.

## Previous storage location

| Platform | Path                                                                    |
| -------- | ----------------------------------------------------------------------- |
| macOS    | `~/Library/Application Support/Kiro/User/globalStorage/kiro.kiroagent/` |
| Linux    | `~/.kiro-server/data/User/globalStorage/kiro.kiroagent/`                |

Referred to as `KIRO_ROOT`. Contained `workspace-sessions/<base64url-workspace>/sessions.json` (a session index) + `<sessionId>.json` (full session state, mixed with leaked global app UI state), plus per-`<accountHash>` storage namespaces:

| Hash                               | Purpose                                                                    |
| ---------------------------------- | -------------------------------------------------------------------------- |
| `414d1636299d2b9e4ce7e17fb11f63e9` | Execution logs — full action streams, one extensionless file per execution |
| `74a08cf8613c7dec4db7b264470db812` | File content cache — workspace file snapshots used for agent context       |
| `b74907e363f71d10019976f9d968adcd` | Spec metadata — spec document state                                        |
| `f62de366d0006e17ea00a01f6624aabf` | Execution index — compact list of executions with type/status/timing       |

## What changed (previous → current)

| Concern               | Previous format                                                                                                | Current format                                                          |
| --------------------- | -------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------- |
| Location              | `globalStorage/kiro.kiroagent/`                                                                                | `~/.kiro/sessions/<wsHash>/<sessionId>/`                                |
| Session index         | `workspace-sessions/<ws>/sessions.json`                                                                        | none — glob `*/*/session.json`                                          |
| Session metadata      | `<sessionId>.json` (+ leaked global UI state)                                                                  | clean `session.json`                                                    |
| Transcript            | `history[]` in the session file + separate execution-log files                                                 | `messages.jsonl` (JSONL wrapper records)                                |
| Orchestrator vs turns | `chat-agent` wrapper → `specAgent` → `spec-generation` file (multi-file indirection)                           | single `messages.jsonl`; turns delimited by `user` records              |
| Sub-agents            | **inlined + interleaved** in the parent action array, demuxed by `subExecutionId`                              | **one file per sub-agent** (`sub-executions/<subSessionId>.jsonl`)      |
| Sub-agent linkage     | `invokeSubAgent.output.subExecutionId` (runtime-only, no file); `specAgent.output.executionId` (separate file) | `sub_agent_start.subSessionId` = the sub-execution filename             |
| Execution discovery   | regex-scan multi-MB extensionless files for `chatSessionId`; execution index to target account dir             | read the session directory directly                                     |
| Timing                | `emittedAt` / `startTime` on each action                                                                       | `timestamp` on each JSONL wrapper record                                |
| Credits               | `usageSummary` 1:1 with `model` actions → per-task attribution via `subExecutionId`                            | `usage_summary` per turn; per-task credits **not** derivable            |
| Context usage         | top-level `contextUsagePercentage` scalar                                                                      | repeated `session_metadata` `contextUsage` records                      |
| Tool identity         | `actionType` (e.g. `runCommand`, `replace`)                                                                    | `tool_call` carries both `toolName` (stable) and `actionType` (verb)    |
| File snapshots        | opaque `74a0...` content cache (context files)                                                                 | `snapshots/<id>/` per-session, content-addressed, per-file edit history |

The net effect: the IDE now does the demux the skill previously had to do, discovery is a directory read instead of a multi-gigabyte scan, and the record model is uniform JSONL. The reader (`session_store.py` + `transcript.py`) is the only code that understands this layout; everything downstream consumes a normalized model.
