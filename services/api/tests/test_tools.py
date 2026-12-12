from hashlib import sha256
from pathlib import Path
from subprocess import TimeoutExpired

import pytest

from services.api.app.tools import ToolCertainty, ToolGateway, ToolRequest


def test_gateway_denies_undeclared_and_unapproved_write_tools(tmp_path: Path) -> None:
    gateway = ToolGateway(tmp_path)
    request = ToolRequest(
        name="workspace.write_file",
        arguments={"path": "new.txt", "content": "hello"},
        idempotency_key="write-1",
    )

    undeclared = gateway.execute(request, [], write_approved=True)
    unapproved = gateway.execute(
        request, ["tool:workspace.write_file"], write_approved=False
    )

    assert undeclared.status == "denied"
    assert unapproved.status == "denied"
    assert not (tmp_path / "new.txt").exists()


def test_gateway_writes_inside_workspace_with_approval(tmp_path: Path) -> None:
    gateway = ToolGateway(tmp_path)

    result = gateway.execute(
        ToolRequest(
            name="workspace.write_file",
            arguments={"path": "src/new.txt", "content": "hello"},
            idempotency_key="write-1",
        ),
        ["tool:workspace.write_file"],
        write_approved=True,
    )

    assert result.status == "succeeded"
    assert result.side_effect is True
    assert result.approval_state == "approved"
    assert (tmp_path / "src/new.txt").read_text(encoding="utf-8") == "hello"


def test_gateway_invalid_write_preimage_still_raises_value_error(tmp_path):
    request = ToolRequest(
        name="workspace.write_file", arguments={"content": "hello"}, idempotency_key="write-1",
    )

    with pytest.raises(ValueError, match="path must be a non-empty string"):
        ToolGateway(tmp_path).execute(request, ["tool:workspace.write_file"], True)
    assert not list(tmp_path.iterdir())


def test_gateway_rejects_workspace_escape_and_arbitrary_commands(tmp_path: Path) -> None:
    gateway = ToolGateway(tmp_path)

    escaped = gateway.execute(
        ToolRequest(name="workspace.read_file", arguments={"path": "../secret.txt"}),
        ["tool:workspace.read_file"],
        write_approved=False,
    )
    command = gateway.execute(
        ToolRequest(
            name="workspace.run_command",
            arguments={"command": ["sh", "-c", "echo unsafe"]},
        ),
        ["tool:workspace.run_command"],
        write_approved=False,
    )
    glob_escape = gateway.execute(
        ToolRequest(name="workspace.list_files", arguments={"glob": "../**/*"}),
        ["tool:workspace.list_files"],
        write_approved=False,
    )

    assert escaped.status == "failed"
    assert "escapes" in escaped.output
    assert command.status == "failed"
    assert "allowlist" in command.output
    assert glob_escape.status == "failed"
    assert "inside the workspace" in glob_escape.output
    assert escaped.certainty is command.certainty is glob_escape.certainty is ToolCertainty.KNOWN


@pytest.mark.parametrize("error", [OSError("disk error"), ValueError("late bad value")])
@pytest.mark.parametrize("rollback", [False, True])
def test_partial_write_has_unknown_certainty(tmp_path, monkeypatch, error, rollback):
    gateway = ToolGateway(tmp_path)
    file = tmp_path / "file.txt"
    file.write_text("postimage")
    write_text = Path.write_text

    def partial(path, content, *args, **kwargs):
        write_text(path, content[:2], *args, **kwargs)
        raise error

    monkeypatch.setattr(Path, "write_text", partial)
    if rollback:
        result = gateway.rollback({
            "path": "file.txt", "before": "before", "existed": True,
            "after_hash": sha256(b"postimage").hexdigest(),
        })
        assert file.read_text() == "be"
    else:
        result = gateway.execute(
            ToolRequest(name="workspace.write_file", idempotency_key="one",
                        arguments={"path": "file.txt", "content": "replacement"}),
            ["tool:workspace.write_file"], True,
        )
        assert file.read_text() == "re"
    assert result.status == "failed" and result.output == str(error)
    assert result.side_effect and result.certainty is ToolCertainty.UNKNOWN


@pytest.mark.parametrize("error", [OSError("IO error"), TimeoutExpired(["npm"], 1), ValueError()])
@pytest.mark.parametrize("name", ["workspace.run_command", "git.status"])
def test_command_errors_after_dispatch_entry_are_unknown(tmp_path, monkeypatch, name, error):
    def fail(self, argv, cwd):
        (cwd / "entered.txt").write_text("entered")
        raise error

    monkeypatch.setattr(ToolGateway, "_run", fail)
    result = ToolGateway(tmp_path).execute(
        ToolRequest(name=name, arguments={"command": ["npm", "test"]}), [f"tool:{name}"], False,
    )
    assert (tmp_path / "entered.txt").exists()
    assert result.status == "failed" and result.output == (str(error) or type(error).__name__)
    assert not result.side_effect and result.certainty is ToolCertainty.UNKNOWN


def test_rollback_conflict_and_input_denial_are_known(tmp_path):
    file = tmp_path / "file.txt"
    file.write_text("edited")
    gateway = ToolGateway(tmp_path)
    invalid = gateway.rollback({"path": "file.txt"})
    conflict = gateway.rollback({
        "path": "file.txt", "before": "before", "existed": True,
        "after_hash": sha256(b"old").hexdigest(),
    })
    assert invalid.status == "failed" and conflict.status == "conflict"
    assert invalid.certainty is conflict.certainty is ToolCertainty.KNOWN
    assert file.read_text() == "edited"
