# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# SPDX-License-Identifier: MIT-0
"""Test configuration shared by every test module.

Keeps the Hypothesis example database in the user cache directory so that
running the tests leaves no artifacts in the skill directory.
"""

import os
from pathlib import Path

_cache_root = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
os.environ.setdefault(
    "HYPOTHESIS_STORAGE_DIRECTORY",
    str(_cache_root / "kiro-conversation-analysis" / "hypothesis"),
)
