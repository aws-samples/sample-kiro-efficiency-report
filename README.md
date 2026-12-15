# Kiro Conversation Analysis

A [Kiro](https://kiro.dev) skill that analyzes Kiro sessions. It finds where a session went wrong (repeated file overwrites, duplicate commands, parallel-write collisions, stuck sub-agents), shows where credits and time went, and reports what Kiro credits produced in a code repository, broken down by git commit type.

The skill reads the session files Kiro writes to `~/.kiro/sessions/` and combines mechanical signal extraction with optional LLM-based analysis.

## What it can do

| Question | Subcommand | Uses an LLM |
| --- | --- | --- |
| Which sessions cost the most credits or time? | `list` | No |
| What did the credits in a repository produce, per commit type? | `repo` | No |
| Where did credits and time go inside one session? | `metrics` | No |
| What was said in a session? | `transcript` | No |
| Where did I have to correct the agent? | `corrections` | Yes, one small call per message you typed |
| Why did the session go the way it did? | `extract` | Yes, one call per sub-agent plus synthesis |
| Is the session readable by this tool's format reader? | `validate` | No |
| Archive a session directory | `dump` | No |

Run `metrics` first to find the tasks that matter, then scope `extract` to them. `<subcommand> --help` documents every option.

## Requirements

- Kiro (IDE or CLI) with sessions stored under `~/.kiro/sessions/`.
- [uv](https://docs.astral.sh/uv/) and bash. uv installs Python and the dependencies on first run, into `~/.cache/kiro-conversation-analysis/`.
- For `extract` and `corrections` only: AWS credentials and [Amazon Bedrock](https://aws.amazon.com/bedrock/) model access in the AWS Region you choose (`--region`, `AWS_REGION` or `AWS_DEFAULT_REGION`). Models are selectable with `--model-id`. All other subcommands run offline.

## Install

### Kiro IDE

1. Open the **Agent Steering & Skills** section in the Kiro panel.
2. Select **+**, then **Import a skill**, then **Import skill from a repository URL**.
3. Enter the URL of the skill folder:

   ```
   https://github.com/aws-samples/sample-kiro-conversation-analysis/tree/main/skills/kiro-conversation-analysis
   ```

### Manual

Copy the skill folder into the skills directory Kiro reads:

```bash
git clone https://github.com/aws-samples/sample-kiro-conversation-analysis.git
cp -R sample-kiro-conversation-analysis/skills/kiro-conversation-analysis ~/.kiro/skills/
```

Use `<repo>/.kiro/skills/` instead to install for one project only.

## Use

Ask Kiro, for example:

- "Run a retrospective on this session."
- "Where did the credits go in my last five sessions?"
- "What did Kiro credits produce in this repository, per commit type?"

Or run the command line tool directly:

```bash
~/.kiro/skills/kiro-conversation-analysis/scripts/conversation-analysis.sh --help
~/.kiro/skills/kiro-conversation-analysis/scripts/conversation-analysis.sh list --help
```

## Privacy and cost

- The tool reads session files from your machine. Nothing is uploaded by `list`, `repo`, `metrics`, `transcript`, `validate` or `dump`.
- `extract` and `corrections` send excerpts of the session (your messages, the agent's narration and tool actions) to Amazon Bedrock in your own AWS account. They consume model tokens, which are billed to that account.
- Results are written to a folder under your system temporary directory unless you pass `--out`. They contain content from your sessions, so treat them accordingly.

## Limitations

Kiro's on-disk session format is not a public API and can change between versions. The `validate` subcommand and the format-contract tests fail loudly when the format drifts, instead of returning empty results.

## Tests

```bash
cd skills/kiro-conversation-analysis/scripts
uv run python -m pytest -q
```

## Security

See [CONTRIBUTING](CONTRIBUTING.md#security-issue-notifications) for more information.

## License

This library is licensed under the MIT-0 License. See the [LICENSE](LICENSE) file.
