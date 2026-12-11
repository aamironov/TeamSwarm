"""Run offline pytest against an allowlisted private workspace copy."""

import argparse
import os
import shutil
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_FILES = (
    "pyproject.toml",
    "uv.lock",
    "README.md",
    "MVP.md",
    "ARCHITECTURE.md",
    "LICENSE",
    "apps/web/package.json",
    "apps/web/package-lock.json",
    "apps/web/tsconfig.json",
    "apps/web/next-env.d.ts",
)
SOURCE_DIRS = {
    "services": {".py"},
    "scripts": {".py"},
    "benchmarks": {".py", ".md"},
    "skills": {".md"},
    "evals": {".yaml", ".md"},
    "docs": {".md"},
    "apps/web/app": {".css", ".ts", ".tsx", ".mts", ".js", ".mjs", ".json"},
    "apps/web/tests": {".mjs", ".js", ".ts"},
}
EXCLUDED_DIRS = {"__pycache__", "node_modules", "generated", "dist", "build", "coverage"}


def copy_private_source(source: Path, destination: Path) -> None:
    """Copy source and test assets, including current readable untracked source."""
    destination.mkdir(mode=0o700)

    def copy(path: Path) -> None:
        relative = path.relative_to(source)
        if any(part.startswith(".") or part in EXCLUDED_DIRS for part in relative.parts):
            return
        if path.is_symlink() or not path.is_file() or path.resolve() != source.resolve() / relative:
            return
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)

    for name in REPO_FILES:
        copy(source / name)
    for directory, suffixes in SOURCE_DIRS.items():
        for path in (source / directory).rglob("*"):
            if path.suffix in suffixes:
                copy(path)


def isolated_test_environment(source: Path, state: Path) -> dict[str, str]:
    """Return an allowlisted environment for offline or separately gated fixtures.

    A service fixture owns any validation and injection of explicit generated
    service settings after this step. This helper never consumes inherited URLs.
    """
    state.mkdir(mode=0o700)
    workspace = state / "workspace"
    workspace.mkdir(mode=0o700)
    return {
        "PATH": os.pathsep.join((str(Path(sys.executable).parent), os.defpath)),
        "TMPDIR": str(state),
        "PYTHONPATH": str(source),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUTF8": "1",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_TERMINAL_PROMPT": "0",
        "TEAMSWARM_DATABASE_URL": f"sqlite+aiosqlite:///{state / 'application.sqlite'}",
        "TEAMSWARM_PROVIDER_MODE": "mock",
        "TEAMSWARM_WORKFLOW_BACKEND": "local",
        "TEAMSWARM_PROJECT_CONTEXT_ROOTS": str(workspace),
        "TEAMSWARM_SKILL_ROOTS": str(source / "skills"),
    }


def install_offline_tripwires() -> None:
    """Guard Python Internet sockets and native Temporal SDK service entrypoints."""
    from temporalio.bridge import temporal_sdk_bridge
    from temporalio.bridge.client import Client as BridgeClient
    from temporalio.bridge.testing import EphemeralServer
    from temporalio.client import Client
    from temporalio.service import ServiceClient
    from temporalio.testing import WorkflowEnvironment

    async def blocked(*args, **kwargs):
        raise RuntimeError("Offline verification blocked Temporal service access.")

    Client.connect = staticmethod(blocked)
    ServiceClient.connect = staticmethod(blocked)
    BridgeClient.connect = staticmethod(blocked)
    WorkflowEnvironment.start_local = staticmethod(blocked)
    WorkflowEnvironment.start_time_skipping = staticmethod(blocked)
    EphemeralServer.start_dev_server = staticmethod(blocked)
    EphemeralServer.start_test_server = staticmethod(blocked)
    temporal_sdk_bridge.start_dev_server = blocked
    temporal_sdk_bridge.start_test_server = blocked

    def guard_socket(event: str, args: tuple) -> None:
        if event in {"socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr"}:
            raise RuntimeError("Offline verification blocked network lookup.")
        if event in {"socket.connect", "socket.bind", "socket.sendto", "socket.sendmsg"}:
            if args[0].family in {socket.AF_INET, socket.AF_INET6}:
                raise RuntimeError("Offline verification blocked Internet sockets.")

    sys.addaudithook(guard_socket)


def write_offline_bootstrap(state: Path) -> Path:
    bootstrap = state / "offline"
    bootstrap.mkdir(mode=0o700)
    (bootstrap / "sitecustomize.py").write_text(
        "try:\n"
        "    from scripts.verify_local import install_offline_tripwires\n"
        "    install_offline_tripwires()\n"
        "except Exception as exc:\n"
        "    raise SystemExit('Offline verification tripwire setup failed.') from exc\n",
        encoding="utf-8",
    )
    return bootstrap


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pytest_args", nargs=argparse.REMAINDER)
    args = parser.parse_args().pytest_args
    if args[:1] == ["--"]:
        args = args[1:]
    root = Path(__file__).resolve().parent.parent
    with tempfile.TemporaryDirectory(prefix="teamswarm-verify-") as temp:
        scratch = Path(temp)
        source = scratch / "source"
        state = scratch / "state"
        copy_private_source(root, source)
        env = isolated_test_environment(source, state)
        bootstrap = write_offline_bootstrap(state)
        env["PYTHONPATH"] = os.pathsep.join((str(bootstrap), str(source)))
        return subprocess.run(
            [sys.executable, "-m", "pytest", "-p", "pytest_asyncio.plugin", *args],
            cwd=source,
            env=env,
            check=False,
        ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
