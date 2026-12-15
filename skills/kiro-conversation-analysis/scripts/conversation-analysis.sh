#!/usr/bin/env bash

# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# SPDX-License-Identifier: MIT-0

# Wrapper script for conversation-analysis CLI.
# Uses the skill's own virtualenv, isolated from any active workspace venv, so
# running the skill never mutates the surrounding project's environment. `uv run
# --directory` treats this dir as its own UV project and manages the virtualenv
# against scripts/uv.lock. The virtualenv lives in the user cache directory, not
# in the skill directory, so an installed or checked-out skill stays free of
# build artifacts. Override the location with KIRO_CONVERSATION_ANALYSIS_VENV.
# Invoke from anywhere: <skill-dir>/scripts/conversation-analysis.sh <subcommand> [options]
#
# Because `uv run --directory` changes the process cwd to this script's
# directory, a RELATIVE `--out` path would otherwise resolve against the skill
# folder rather than where the user actually ran the command. To keep the
# intuitive behaviour ("relative to my current directory"), we resolve a
# relative `--out` value to an absolute path against the caller's cwd BEFORE
# handing off to uv. Absolute `--out` values and all other args pass through
# untouched.

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CALLER_PWD="$PWD"

# Rewrite a relative --out path (both "--out X" and "--out=X" forms) to an
# absolute path anchored at the caller's cwd. Everything else is preserved.
args=()
i=1
n=$#
while [ "$i" -le "$n" ]; do
    arg="${!i}"
    case "$arg" in
        --out)
            args+=("$arg")
            i=$((i + 1))
            if [ "$i" -le "$n" ]; then
                val="${!i}"
                case "$val" in
                    /*) ;;  # already absolute
                    *) val="$CALLER_PWD/$val" ;;
                esac
                args+=("$val")
            fi
            ;;
        --out=*)
            val="${arg#--out=}"
            case "$val" in
                /*) ;;  # already absolute
                *) val="$CALLER_PWD/$val" ;;
            esac
            args+=("--out=$val")
            ;;
        *)
            args+=("$arg")
            ;;
    esac
    i=$((i + 1))
done

# Other relative paths (the `repo <path>` argument) are resolved by the CLI
# against the caller's cwd, which it reads from this variable.
export CONVERSATION_ANALYSIS_CALLER_PWD="$CALLER_PWD"
export UV_PROJECT_ENVIRONMENT="${KIRO_CONVERSATION_ANALYSIS_VENV:-${XDG_CACHE_HOME:-$HOME/.cache}/kiro-conversation-analysis/venv}"
exec uv run --directory "$SCRIPT_DIR" conversation-analysis "${args[@]}"
