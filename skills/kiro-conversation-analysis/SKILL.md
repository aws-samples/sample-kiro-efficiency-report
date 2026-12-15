---
name: kiro-conversation-analysis
description: Analyze a Kiro conversation to surface structural anomalies — repeated file overwrites, duplicate commands, parallel-write collisions, and cost outliers — that guide efficient investigation of large sessions, and report Kiro credit spend and its cost against a code repository's git commits (credits and cost per commit type, commit counts, activity days). Use when the user asks for a retrospective, debugging-session review, or post-mortem of a Kiro session, or wants to know what Kiro credits produced in a project.
---

## Purpose

Analyze a Kiro conversation (typically the current session, optionally another by id or title) to produce structured episode records and a session synthesis. The pipeline combines mechanical signal extraction with LLM-based episodic analysis to produce actionable findings: what worked, what failed, why user interventions were needed, and what to improve next time.

## When to Activate

- User says "retrospective", "retro this session", "post-mortem", "what went wrong", "review my debugging session", "analyze this conversation"
- User completes a spec implementation and the spec has a final retrospective task
- User wants to understand cross-cutting issues across a long session
- User asks what Kiro credits produced in a project: spend per repository, credits or cost (USD, priced with a monthly plan such as Power) per commit type (feat, fix, docs, …), commit counts or activity days

## Storage Model

Kiro stores each session as a self-contained directory on disk:

```
~/.kiro/sessions/<workspaceHash>/<sessionId>/
    session.json             — metadata (title, agentMode, timestamps, model, status)
    messages.jsonl           — orchestrator transcript, one {id, timestamp, payload} per line
    sub-executions/
        <subSessionId>.jsonl — one file per sub-agent (same record shape)
    snapshots/<hash>/        — content-addressed file snapshots (.hash + the file)
    *.cursor                 — sync bookkeeping (ignored)
```

Two modules own all knowledge of this on-disk format: `session_store.py` (discovery + `session.json`) and `transcript.py` (the `messages.jsonl` / `sub-executions` adapter that produces the normalized model everything else consumes). If Kiro changes its storage format, those are the only files that need to change; the checked-in format-contract test (`tests/test_format_contract.py`) and the runtime `validate` command both fail loudly rather than silently returning no data.

## Why read from the on-disk store (not the agent chat)

This skill deliberately reads the session directory on disk rather than asking the agent to reflect on the live conversation. An agent _can_ introspect its own chat — and for a simple single-agent session with no sub-agents, that self-analysis can be fairly complete. But chat-based introspection is capped at what the orchestrator saw, so it breaks down as soon as work is delegated to sub-agents — the detailed execution leaves the orchestrator's view and only a summary comes back.

- **The orchestrator is blind to what sub-agents actually did.** In complex sessions — spec implementations especially — the top-level agent acts as an orchestrator that dispatches work to sub-agents. It never sees each sub-agent's detailed transcript: the tool loops, the retries, the stuck spots, the dead ends. All it receives is a short success summary when a task completes.
- **So asking the orchestrator "what went wrong?" is useless.** From its point of view almost everything was "smooth sailing" — the struggle happened one level down, in streams it never read. The honest answer lives in the `sub-executions/<id>.jsonl` files, not in the orchestrator's memory.

Reading the store directly is what lets this skill recover those per-sub-agent action streams the orchestrator can't — the ground truth that self-reflection misses. It is also exactly why the on-disk format must stay readable, which is what the `validate` subcommand guards.

## Tooling

The skill ships a Python CLI at `scripts/`, next to this file. A wrapper script handles the UV invocation. Call it by the path of the directory this skill is installed in — `~/.kiro/skills/kiro-conversation-analysis/` for a user install, `<repo>/.kiro/skills/kiro-conversation-analysis/` for a repo install:

```
<skill-dir>/scripts/conversation-analysis.sh <subcommand> [options]
```

**Subcommands, selectors, flags, filters, and output paths are documented in the CLI's own help output.** Run `conversation-analysis.sh --help`, and `<subcommand> --help` before using a subcommand for the first time. Do not infer invocation details from this skill document — the `--help` output is the source of truth.

**`extract` costs LLM tokens, `corrections` costs a little (one small-model call per message the person typed), and the other subcommands are free.** Prefer a cost-effective triage-then-zoom approach: run `metrics` (free) to find the tasks that matter, `corrections` to see where the person had to correct the agent, then scope `extract` to the tasks worth explaining. Reserve a full, unscoped `extract` for when you've deliberately decided a whole-session retrospective is worth the cost.

### Metrics glossary

The terms in the `metrics` output, defined (all mechanical, no LLM):

- **Credits** — usage cost summed across agent runs (from `usage_summary` records). Reported only at the session and per-run level, and shown on the user message that started each run; per-task credit attribution is _not_ derivable in the current storage format, which is why the per-task table shows model calls instead.
- **Agent runs** — number of `usage_summary` records: continuous stretches of agent work, each started by a user message. A run can absorb later user-role messages (workflow notifications arrive that way), so a session has fewer runs than user messages. Don't mistake this for model activity.
- **Model Requests** — the true count of underlying model requests (sum of `requestIds` across usage summaries). Shows `n/a` when the session didn't record request ids.
- **Model Inference Turns** — count of assistant records across the orchestrator and every sub-agent. An always-available proxy for model activity; use this when Model Requests is `n/a`.
- **Tool Calls** — total `tool_call` records across the orchestrator and all sub-agents.
- **Peak Context Usage** — the highest context-window fill percentage observed during the session.
- **Run time per user message** — a run's time and credits are attached to the message that started it, found as the usage record's timestamp minus its reported `elapsedTime`. `src`/`elapsed_source` is `rpt`/`reported` for that; a message that arrived during a run shows none. `wall`/`wall_clock` (the gap to the next user message, which includes idle time) is used only when a session has no usage records at all.
- **Messages you typed** — user-role records a person wrote (tagged as a prompt). The rest of the user-role records are workflow events, step outputs, notifications and empty turns (`from` = `sys` in the user-messages table). In workflow-heavy sessions only a third of user records may be human, so count the person's messages, not user records.
- **Run outcome** (`end` column, run totals) — how each run ended: `ok`; `infra` = the run failed (network drop, stalled model stream, a request that never reached the model) or was aborted after losing its host process; `stop` = aborted with no interruption marker, i.e. the person pressed stop. Credits in `infra` runs are spend the person did not cause.
- **Sub-agent timeouts** — sub-agents that hit their time limit, listed with the question to the person that was still unanswered at that point, if any. A timeout with an open question means the sub-agent sat blocked on the person, not that it researched for an hour.
- **Duration** (per task) — the sub-agent's wall-clock span (`last − first` record timestamp; for a timed-out sub-agent, start to timeout). **The per-task table is ranked by this**, so the longest-running task sits at the top. Because Kiro dispatches ~one sub-agent per task, this is the practical way to spot a task that ran a slow test suite — then `--subagent <id>` to inspect it. Rows with no recoverable timestamps show `—` and sort last.
- **Actions** (per task) — total records in a sub-agent's stream (every model turn, tool call, etc.).
- **Edits** (per task) — the subset of tool calls that were file-editing operations.
- **Overlap count** (per task, `--subagent` view) — how many other sub-agents ran concurrently (overlapping in time) with this one; a signal for parallel-write contention.
- **Steering inclusions** (per task, `--subagent` view) — how many steering files were pulled into that sub-agent's context.

> **Timing limitation — no per-command / per-tool-call time.** The metrics command reports only the two wall-clock signals Kiro's storage actually records: per-run elapsed time and per-task (sub-agent) duration. It does **not** report how long an individual tool call ran, because that data isn't in the session store: a `tool_call` and its `tool_result` are written with an identical timestamp (so a command's own runtime is a zero-width interval), and `tool_result.durationMs` is absent for every substantive tool (`execute_bash`, `read_file`, `str_replace`, …) — only a couple of internal framework tools ever populate it. Inter-record gaps don't help either: they measure model generation + user wait-time, not command runtime. **To time a slow test suite, use the test runner itself** (e.g. `pytest --durations`, or the per-test timings in its JUnit XML report) — that's where test timing lives. Within a session, the per-task **Duration** ranking tells you _which task_ was slow, which is usually the pointer you need.

### Zooming in: metrics → scoped extract

`extract` is the expensive Bedrock subcommand, so triage first: `metrics` ranks every task mechanically, then scope `extract` to the tasks that matter (see `extract --help` for the selection flags and the required AWS region). Scoping affects only the task-episode stage; session-level metrics and snapshot analysis still cover the whole session, so a scoped run is a focused sub-analysis, not a full retrospective.

## Pipeline Overview

The `extract` subcommand runs the episodic extraction pipeline:

1. **Load + adapt** — `transcript.py` parses `messages.jsonl` and every `sub-executions/<id>.jsonl` into a normalized model; the adapter maps each sub-agent to a task and each user message to a turn. (The IDE now pre-separates orchestrator and sub-agent streams into files, so no `subExecutionId` demux is needed.)

2. **Task Episode Extraction** — for each sub-agent task, assembles context (dispatch prompt, condensed action stream, stuck-loop detection, concurrency info) and uses Strands Agents SDK with structured output to produce a `TaskEpisode`: situation, intent, approach, outcome, assessment.

3. **Session Episode Extraction** — for each message the person typed (session phase; workflow events and notifications are folded into the phase they arrive in), produces a `SessionEpisode` capturing user intent, agent-response characterization with cited evidence, and inflection analysis (continuation, correction, new goal, refinement). The model is told how the phase's runs ended; a phase whose runs all ended for an infrastructure reason is labelled `interrupted` mechanically, and a label without evidence becomes `insufficient_evidence`. Runs sequentially since each episode depends on the previous. The summary's **Interventions** count is the person's corrections only.

4. **Session Synthesis** — produces a `SessionSummary` with intervention root causes (categorized), repeated patterns, and actionable recommendations.

5. **Mechanical analyses (no LLM)** — usage metrics and snapshot-based file-change analysis are folded into the output.

## Output

The pipeline writes to the output folder, never into the live session store. By default this is a per-session subdir of the system temp directory — `<tmp>/kiro-conversation-analysis/<timestamp>_<sid>/` (honors `$TMPDIR`) — so behavior is the same for any user regardless of workspace layout. Override with `--out <dir>` (per run) or the `CONVERSATION_ANALYSIS_OUT_DIR` environment variable (persistent base). The folder contains:

- **`episodes.json`** — structured data with `task_episodes`, `session_episodes`, and `session_summary` arrays
- **`summary.md`** — human-readable rendering with Statistics, Usage Metrics, Intervention Root Causes, Patterns, Recommendations, and File Changes sections
- **`analysis-metrics.json`** — token/latency/credit usage of the analysis run itself

## Workflow

0. **Choose the command by the shape of the question.** Many sessions ("where did my credits or time go?") → `list` with `--sort` / `--group-by` (see `list --help`); one code repository ("what did the credits produce?") → `repo <path>` (see `repo --help` for how sessions and commits are linked and how credits are split); one session ("what happened inside it?") → `metrics`; the words themselves → `transcript`; where the person had to correct the agent → `corrections`; why it went that way → `extract`. Report only what the numbers say: grouping by `root` adds up a conversation and the workflow step sessions linked to it, and says nothing about what the work was.

1. **Consider `transcript` and `metrics` first.** Both are instant and LLM-free. `transcript` gives you the readable conversation; `metrics` gives cost/tool-usage signal, the per-user-message time and credits table, and the per-task activity table **ranked by duration**. These often answer the question without a full extraction — and the metrics table tells you _which_ tasks are worth extracting. **To investigate wall-clock time (e.g. a task that ran for ages), read the per-task Duration ranking** — the longest-running sub-agent sits at the top, and `--subagent <id>` narrows to it. Note the timing limitation above: per-_command_ time (how long a specific test run took) isn't in the session store; use the test runner's own timing for that.

2. **Run the extraction.** For a full retrospective: `conversation-analysis.sh extract <selector>`. To zoom in on the tasks the metrics table flagged (cheaper and faster), scope it with the selection flags in `extract --help`. It reads the session directly (no separate dump needed) and writes to the output folder.

3. **Read `summary.md` first** — statistics, root causes, patterns, recommendations, and the file-change table.

4. **Dive into `episodes.json` for details.** Task episodes contain per-task assessments (stuck loops, reasoning quality, approach). Session episodes contain inflection analysis showing where user corrections were needed.

5. **Discuss findings in chat** conversationally.

## Deep Dives Using Provenance

Each episode in `episodes.json` includes a `provenance` field linking back to the raw source data.

**For a task episode** — the episode's top-level `task_id` field is the sub-agent's `subSessionId` (its `provenance` carries the parent `execution_id`). Read that sub-agent's raw action stream directly using `task_id`:

```bash
cat <session-dir>/sub-executions/<task_id>.jsonl | jq -c '.payload | {type, toolName, success}'
```

**For a session episode** — `provenance` carries `session_id`, `turn_index`, `execution_id`, and `task_episode_ids` (the task episodes belonging to that phase). Use `turn_index` to slice the orchestrator stream (`messages.jsonl`) between that turn's user message and the next:

```bash
cat <session-dir>/messages.jsonl | jq -c 'select(.payload.type == "user") | {id, timestamp, text: .payload.content}'
```

**Following the reference chain:** session episode → `task_episode_ids` → individual task episode → its `task_id` (== `subSessionId`) → `sub-executions/<task_id>.jsonl`.

The session directory is `~/.kiro/sessions/<workspaceHash>/<sessionId>/` (find it via `list`), or a `dump` output folder, which mirrors the same layout.

## Development

The CLI is a standalone UV project under `scripts/`. Run its tests with:

```
cd <skill-dir>/scripts && uv run python -m pytest -q
```

The format-contract tests in `tests/test_format_contract.py` run against the checked-in fixture at `tests/fixtures/sample-session/` and are the guardrail against future Kiro storage-format drift.
