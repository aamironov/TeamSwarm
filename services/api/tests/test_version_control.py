import subprocess
from pathlib import Path

import pytest

from services.api.app.version_control import (
    GIT_COMMAND_TIMEOUT_SECONDS,
    GIT_SNAPSHOT_SUBPROCESS_SECONDS,
    LocalGitVersionControl,
    SnapshotCertainty,
)
from services.worker.durable_contracts import TimeoutClass


def _git(root: Path, *arguments: str) -> str:
    result = subprocess.run(
        ["git", *arguments],
        cwd=root,
        capture_output=True,
        check=True,
        text=True,
    )
    return result.stdout.strip()


def test_snapshot_targets_the_runs_selected_workspace(tmp_path: Path) -> None:
    service_root = tmp_path / "service"
    service_root.mkdir()
    target = tmp_path / "target"
    target.mkdir()
    _git(target, "init", "-b", "main")
    _git(target, "config", "user.name", "TeamSwarm Test")
    _git(target, "config", "user.email", "teamswarm-test@local")
    (target / "feature.txt").write_text("before", encoding="utf-8")
    _git(target, "add", "--all")
    _git(target, "commit", "-m", "baseline")
    (target / "feature.txt").write_text("after", encoding="utf-8")

    snapshot = LocalGitVersionControl(service_root).snapshot(
        run_id="12345678-test",
        cycle=2,
        workspace_root=target,
    )

    assert snapshot.status == "created"
    assert snapshot.revision == _git(target, "rev-parse", "HEAD")
    assert _git(target, "status", "--porcelain") == ""


@pytest.mark.parametrize("error", ["os_error", "timeout", "git_exit"])
def test_git_diff_uncertainty_preserves_local_result_and_fences_durable_commit(
    tmp_path, monkeypatch, error,
):
    calls = []

    def git(arguments, **kwargs):
        assert kwargs["cwd"] == tmp_path and kwargs["timeout"] == GIT_COMMAND_TIMEOUT_SECONDS
        args = arguments[1:]
        calls.append(tuple(args))
        code, output, stderr = 0, "", ""
        if args == ["rev-parse", "--show-toplevel"]:
            output = str(tmp_path)
        elif args == ["status", "--porcelain"]:
            output = " M example.txt"
        elif args[0] == "diff":
            if error == "os_error":
                raise OSError("process spawn failed")
            if error == "timeout":
                raise subprocess.TimeoutExpired(arguments, kwargs["timeout"])
            code, stderr = 2, "index read failed"
        elif args == ["rev-parse", "HEAD"]:
            output = "synthetic-head"
        return subprocess.CompletedProcess(arguments, code, output, stderr)

    monkeypatch.setattr(subprocess, "run", git)
    control = LocalGitVersionControl(tmp_path)
    local = control.snapshot(run_id="synthetic-run", cycle=1)
    assert local.status == "created" and local.certainty is SnapshotCertainty.UNKNOWN
    assert [args[0] for args in calls] == [
        "rev-parse", "status", "add", "diff", "commit", "rev-parse",
    ]
    assert len(calls) * GIT_COMMAND_TIMEOUT_SECONDS == GIT_SNAPSHOT_SUBPROCESS_SECONDS
    assert GIT_SNAPSHOT_SUBPROCESS_SECONDS < TimeoutClass.FINALIZER_5M.value

    calls.clear()
    durable = control.snapshot_durable(run_id="synthetic-run", cycle=1)
    assert durable.status == "failed" and durable.certainty is SnapshotCertainty.UNKNOWN
    assert [args[0] for args in calls] == ["rev-parse", "status", "add", "diff"]


@pytest.mark.parametrize("phase", ["repository", "status", "add", "commit", "head"])
@pytest.mark.parametrize("error", ["os_error", "timeout"])
def test_git_suppressed_errors_are_unknown_while_local_status_stays_compatible(
    tmp_path, monkeypatch, phase, error,
):
    expected = {
        "repository": "unavailable", "status": "unchanged", "add": "failed",
        "commit": "failed", "head": "created",
    }[phase]

    def git(args, **kwargs):
        command = args[1]
        if command == "rev-parse":
            command = "head" if args[-1] == "HEAD" else "repository"
        if command == phase:
            if error == "os_error":
                raise OSError("process spawn failed")
            raise subprocess.TimeoutExpired(args, kwargs["timeout"])
        code, output = {
            "repository": (0, str(tmp_path)),
            "status": (0, " M example.txt"),
            "diff": (1, ""),
            "head": (0, "synthetic-head"),
        }.get(command, (0, ""))
        return subprocess.CompletedProcess(args, code, output, "")

    monkeypatch.setattr(subprocess, "run", git)
    control = LocalGitVersionControl(tmp_path)
    local = control.snapshot(run_id="synthetic-run", cycle=1)
    assert local.status == expected and local.certainty is SnapshotCertainty.UNKNOWN
    durable = control.snapshot_durable(run_id="synthetic-run", cycle=1)
    assert durable.certainty is SnapshotCertainty.UNKNOWN
