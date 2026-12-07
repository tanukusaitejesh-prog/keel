"""Showing the deployed version on the about page."""
from __future__ import annotations

import subprocess


def last_commit(repo: str, branch: str = "main") -> str:
    """The subject line of the last commit on `branch` (a query parameter of the about page)."""
    out = subprocess.run(
        ["git", "-C", repo, "log", "-1", "--format=%s", branch, "--"],
        capture_output=True, text=True, check=True,
    )
    return out.stdout.strip()
