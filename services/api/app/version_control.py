"""Local Git snapshots for accepted delivery cycles."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Literal

SnapshotStatus = Literal["created", "unchanged", "unavailable", "failed"]
GIT_COMMAND_TIMEOUT_SECONDS = 15
# Repository, status, stage, diff, commit and HEAD. Early exits use fewer calls.
GIT_SNAPSHOT_SUBPROCESS_SECONDS = 6 * GIT_COMMAND_TIMEOUT_SECONDS


class SnapshotCertainty(StrEnum):
    KNOWN = "known"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class VersionSnapshot:
    status: SnapshotStatus
    revision: str | None
    message: str
    certainty: SnapshotCertainty = SnapshotCertainty.KNOWN


class LocalGitVersionControl:
    """Create one local commit for a stable, evaluator-approved cycle."""

    def __init__(self, workspace_root: Path | None = None) -> None:
        self.workspace_root = (workspace_root or Path.cwd()).resolve()

    def snapshot(
        self,
        *,
        run_id: str,
        cycle: int,
        workspace_root: str | Path | None = None,
    ) -> VersionSnapshot:
        return self._snapshot(run_id, cycle, workspace_root, stop_on_uncertainty=False)

    def snapshot_durable(
        self,
        *,
        run_id: str,
        cycle: int,
        workspace_root: str | Path | None = None,
    ) -> VersionSnapshot:
        return self._snapshot(run_id, cycle, workspace_root, stop_on_uncertainty=True)

    def _snapshot(
        self,
        run_id: str,
        cycle: int,
        workspace_root: str | Path | None,
        *,
        stop_on_uncertainty: bool,
    ) -> VersionSnapshot:
        certainty = SnapshotCertainty.KNOWN

        def run(root: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
            nonlocal certainty
            try:
                result = self._run(root, *arguments)
            except (OSError, subprocess.TimeoutExpired) as error:
                certainty = SnapshotCertainty.UNKNOWN
                return subprocess.CompletedProcess(
                    ["git", *arguments], 1, "", f"Unable to run Git: {error}"
                )
            if result.returncode != 0 and arguments[0] in {"status", "add", "commit"}:
                # A failed Git writer can leave index or hook side effects.
                certainty = SnapshotCertainty.UNKNOWN
            return result

        def head(root: Path) -> str | None:
            result = run(root, "rev-parse", "HEAD")
            return result.stdout.strip() if result.returncode == 0 else None

        def snapshot() -> VersionSnapshot:
            nonlocal certainty
            start = Path(workspace_root).resolve() if workspace_root else self.workspace_root
            repository = run(start, "rev-parse", "--show-toplevel")
            if repository.returncode != 0:
                return VersionSnapshot(
                    "unavailable", None, "Local Git repository is not initialized."
                )
            root = Path(repository.stdout.strip())
            status = run(root, "status", "--porcelain")
            if stop_on_uncertainty and certainty is SnapshotCertainty.UNKNOWN:
                return VersionSnapshot("failed", None, self._error(status))
            if status.stdout.strip() == "":
                return VersionSnapshot(
                    "unchanged", head(root), "Workspace is already represented by HEAD."
                )
            staged = run(root, "add", "--all")
            if staged.returncode != 0:
                return VersionSnapshot("failed", head(root), self._error(staged))
            difference = run(root, "diff", "--cached", "--quiet")
            if difference.returncode not in {0, 1}:
                certainty = SnapshotCertainty.UNKNOWN
            if stop_on_uncertainty and certainty is SnapshotCertainty.UNKNOWN:
                return VersionSnapshot("failed", None, self._error(difference))
            if difference.returncode == 0:
                return VersionSnapshot(
                    "unchanged", head(root), "No staged workspace changes to commit."
                )
            commit = run(
                root, "commit", "-m", f"teamswarm: stable run {run_id[:8]} cycle {cycle}",
            )
            if commit.returncode != 0:
                return VersionSnapshot("failed", head(root), self._error(commit))
            return VersionSnapshot(
                "created", head(root), f"Saved stable delivery cycle {cycle} to local Git."
            )

        result = snapshot()
        if certainty is SnapshotCertainty.UNKNOWN:
            return replace(result, certainty=certainty)
        return result

    @staticmethod
    def _error(result: subprocess.CompletedProcess[str]) -> str:
        return result.stderr.strip() or result.stdout.strip() or "Git command failed."

    @staticmethod
    def _run(root: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *arguments],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=GIT_COMMAND_TIMEOUT_SECONDS,
            check=False,
        )
