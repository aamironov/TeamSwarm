"""Opt-in supervisor for owned, disposable durable-execution service tests."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import hmac
import json
import os
import re
import secrets
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlencode
from uuid import uuid4

TEMPORAL_DIR = Path("/private/tmp/teamswarm-durable-temporal-cli-1.10.2")
TEMPORAL_BINARY = TEMPORAL_DIR / "temporal"
TEMPORAL_ARCHIVE = TEMPORAL_DIR / "temporal_cli_1.10.2_darwin_arm64.tar.gz"
ARCHIVE_SHA256 = "517b60d811253a8e2b109896ae6fbbd2f261d67bd07f8da85ba78e331f2bc0dc"
BINARY_SHA256 = "72c75889cf9ac8445d1a60ea93879538c47e7fa076d2617d2a83ab5eadc7be37"
PG_BIN = Path("/opt/homebrew/Cellar/postgresql@17/17.12/bin")
LSOF = Path("/usr/sbin/lsof")
SCRATCH = Path("/tmp").resolve()
LOOPBACK = "127.0.0.1"
PORT_MIN = 49152
PORT_MAX = 65535
PG_PORT = 55432  # Unix socket basename only. PostgreSQL has no TCP listener.
ESCALATE_AFTER = 45
AUTH_FLAG = "--authorize-owned-services"
API_GROUP = "services/api/tests"
INTEGRATION = "services/integration_tests"
TEST_ENV_KEYS = {
    "postgres-schema": "TEAMSWARM_TEST_POSTGRES_SCHEMA_URL",
    "postgres-legacy-queue": "TEAMSWARM_TEST_POSTGRES_URL",
    "postgres-legacy-plan": "TEAMSWARM_TEST_POSTGRES_PLAN_URL",
}
PG_COMPATIBILITY = (
    "test_durable_schema.py", "test_durable_state.py", "test_durable_admission.py",
    "test_durable_ownership.py", "test_durable_effects.py", "test_durable_finalization.py",
    "test_durable_dispatch.py", "test_durable_api.py", "test_durable_controls.py",
    "test_durable_activities.py",
)
SERVICE_KEYS = {"DATABASE_URL", "TEMPORAL_ADDRESS", "TEMPORAL_NAMESPACE", "TEMPORAL_TASK_QUEUE"}
TOKEN_PATTERN = re.compile(r"[0-9a-f]{32}")
EVENT_PATTERN = re.compile(r"[a-z][a-z0-9_]{0,47}")


class PreflightError(RuntimeError):
    """A fixed local diagnosis that contains no environment values."""


def reject_inherited_services(environment: Mapping[str, str]) -> None:
    for variable in environment:
        key = variable.upper()
        if (
            key in SERVICE_KEYS
            or key.startswith(("PG", "TEAMSWARM_TEST_", "TEAMSWARM_TEMPORAL_",
                               "TEAMSWARM_DURABLE_IT_"))
            or key == "TEAMSWARM_DATABASE_URL"
        ):
            raise PreflightError("Clear inherited fixture and database or Temporal settings.")


def _plain_file(path: Path, *, executable: bool = False) -> None:
    try:
        info = path.lstat()
    except OSError as error:
        raise PreflightError("Required fixture file is absent.") from error
    if (
        not stat.S_ISREG(info.st_mode) or path != path.resolve()
        or info.st_uid not in {0, os.getuid()} or info.st_mode & 0o022
        or (executable and not info.st_mode & 0o100)
    ):
        raise PreflightError("Required fixture file is unsafe.")


def _check_digest(path: Path, expected: str) -> None:
    _plain_file(path)
    with path.open("rb") as file:
        actual = hashlib.file_digest(file, "sha256").hexdigest()
    if not hmac.compare_digest(actual, expected):
        raise PreflightError("Pinned Temporal artifact digest mismatch.")


def preflight(tier: str) -> None:
    """Read files only. There are no binary execution or socket probes here."""
    if tier in {"all", "temporal"}:
        _plain_file(TEMPORAL_BINARY, executable=True)
        _plain_file(TEMPORAL_DIR / "LICENSE")
        _plain_file(TEMPORAL_DIR / "provenance.json")
        try:
            record = json.loads((TEMPORAL_DIR / "provenance.json").read_text())
            pins = (record["release"], record["platform"], record["archive_sha256"],
                    record["binary_sha256"])
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise PreflightError("Temporal provenance is invalid.") from error
        if pins != ("v1.10.2", "darwin_arm64", ARCHIVE_SHA256, BINARY_SHA256):
            raise PreflightError("Temporal provenance disagrees with the approved pins.")
        _check_digest(TEMPORAL_ARCHIVE, ARCHIVE_SHA256)
        _check_digest(TEMPORAL_BINARY, BINARY_SHA256)
        _plain_file(LSOF, executable=True)
    if tier in {"all", "postgres"}:
        for name in ("initdb", "postgres", "createdb"):
            _plain_file(PG_BIN / name, executable=True)


def check_port(port: int) -> int:
    if type(port) is not int or not PORT_MIN <= port <= PORT_MAX:
        raise PreflightError("Loopback port must be an owned ephemeral port.")
    return port


def reserve_loopback(port: int = 0) -> socket.socket:
    """Called only under explicit authorization. Never reuse a bound port."""
    if port:
        check_port(port)
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind((LOOPBACK, port))
        check_port(sock.getsockname()[1])
        sock.listen()
        return sock
    except BaseException:
        sock.close()
        raise


def private_root(root: Path) -> Path:
    if root.parent != SCRATCH or not re.fullmatch(r"tsdur-[a-z0-9_]{8}", root.name):
        raise PreflightError("Fixture root is outside the private temporary location.")
    try:
        info = root.lstat()
    except OSError as error:
        raise PreflightError("Fixture root is missing.") from error
    if root != root.resolve() or info.st_uid != os.getuid() or (
        not stat.S_ISDIR(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o700
    ):
        raise PreflightError("Fixture root is not a private owned directory.")
    return root


def _private_file(path: Path) -> None:
    _plain_file(path)
    info = path.lstat()
    if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o600:
        raise PreflightError("Fixture marker must be private and owned.")


def new_private_file(path: Path, content: str) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as file:
        file.write(content)


def postgres_url(root: Path, database: str) -> str:
    private_root(root)
    if not re.fullmatch(r"teamswarm_[0-9a-f]{16}", database):
        raise PreflightError("Invalid generated PostgreSQL database name.")
    query = urlencode({"host": str(root / "pgsock"), "port": PG_PORT})
    return f"postgresql+asyncpg://teamswarm@/{database}?{query}"


def read_marker(environment: Mapping[str, str], tier: str, *, parent_pid=None) -> dict:
    root = private_root(Path(environment.get("TEAMSWARM_DURABLE_IT_ROOT", "")))
    supplied = environment.get("TEAMSWARM_DURABLE_IT_TOKEN", "")
    if not TOKEN_PATTERN.fullmatch(supplied):
        raise PreflightError("Explicit supervised fixture authorization is required.")
    marker = root / "owned.json"
    _private_file(marker)
    try:
        data = json.loads(marker.read_text())
        owner_pid = data["supervisor"]
        token = data["token"]
        valid = (
            type(owner_pid) is int and owner_pid > 1
            and owner_pid == (os.getppid() if parent_pid is None else parent_pid)
            and isinstance(token, str) and hmac.compare_digest(token, supplied)
            and data["tier"] in {tier, "all"}
        )
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise PreflightError("Fixture authorization marker is invalid.") from error
    if not valid:
        raise PreflightError("Fixture marker does not authorize this process or tier.")
    if tier == "temporal":
        address = data.get("address", "")
        if not isinstance(address, str) or not re.fullmatch(r"127\.0\.0\.1:[0-9]{5}", address):
            raise PreflightError("Fixture Temporal address is not owned loopback.")
        check_port(int(address.rsplit(":", 1)[1]))
        for field in ("namespace", "queue"):
            if not re.fullmatch(r"tsdur-[0-9a-f]{32}", str(data.get(field, ""))):
                raise PreflightError("Fixture Temporal route label is invalid.")
    service_pid = data.get(f"{tier}_pid")
    if type(service_pid) is not int or service_pid <= 1 or service_pid in {owner_pid, os.getpid()}:
        raise PreflightError("Fixture service PID is invalid.")
    data["root"] = root
    return data


def wait_until(probe: Callable, *, timeout: float, description: str):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = probe()
        if result:
            return result
        time.sleep(0.05)
    raise AssertionError(description)


async def eventually(probe, *, timeout=45, description="Fixture condition did not occur"):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = await probe()
        if result:
            return result
        await asyncio.sleep(0.10)
    raise AssertionError(description)


class OwnedProcesses:
    """Hold direct child handles. Signals never accept caller-supplied PIDs."""

    def __init__(self, *, popen=subprocess.Popen, new_session=True):
        self.popen = popen
        self.new_session = new_session
        self.children = {}
        self.stopping = False

    def start(self, label: str, arguments, *, cwd: Path, env: dict, pass_fds=()):
        if self.stopping or label in self.children:
            raise PreflightError("Owned child label is already in use or stopping.")
        child = self.popen(
            [str(part) for part in arguments], cwd=cwd, env=env,
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            start_new_session=self.new_session, pass_fds=pass_fds,
        )
        if child.pid <= 1 or child.pid == os.getpid():
            raise PreflightError("Owned child returned an unsafe PID.")
        self.children[label] = child
        return child

    def stop(self, label: str, *, crash=False, fast=False):
        child = self.children[label]
        if child.poll() is None:
            if crash:
                child.kill()
            elif fast:
                child.send_signal(signal.SIGINT)
            else:
                child.terminate()
        try:
            child.wait(timeout=ESCALATE_AFTER)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=10)
        if child.poll() is None:
            raise PreflightError("Owned process termination could not be verified.")
        self.children.pop(label)
        return child.returncode

    def close(self):
        self.stopping = True
        errors = []
        for label in reversed(tuple(self.children)):
            try:
                self.stop(label, fast=label == "postgres")
            except Exception as error:
                errors.append(error)
        if errors:
            raise ExceptionGroup("Owned process cleanup is incomplete.", errors)


class Barriers:
    """Only fixed event labels and PIDs cross this file-backed test boundary."""

    def __init__(self, root: Path):
        self.root = root

    @staticmethod
    def _name(point: str) -> str:
        if not EVENT_PATTERN.fullmatch(point):
            raise PreflightError("Invalid fixture barrier event name.")
        return point

    def count(self, point: str) -> int:
        return len(list(self.root.glob(f"{self._name(point)}.event.*")))

    def record(self, point: str) -> None:
        name = self._name(point)
        new_private_file(self.root / f"{name}.event.{uuid4().hex}", str(os.getpid()))

    def arm(self, point: str):
        new_private_file(self.root / f"{self._name(point)}.hold", "")

    def held(self, point: str) -> bool:
        return (self.root / f"{self._name(point)}.hold").is_file()

    def release(self, point: str):
        (self.root / f"{self._name(point)}.hold").unlink(missing_ok=True)

    def release_all(self):
        for path in self.root.glob("*.hold"):
            self.release(path.stem)

    def pause(self, point: str):
        self.record(point)
        occurrence = f"{point}_{self.count(point)}"
        wait_until(
            lambda: not (self.held(point) or self.held(occurrence)),
            timeout=90, description="Barrier not released",
        )

    async def apause(self, point: str):
        return await asyncio.to_thread(self.pause, point)


def temporal_command(root: Path, port: int, namespace: str) -> list[str]:
    return [str(TEMPORAL_BINARY), "server", "start-dev", "--ip", LOOPBACK,
            "--port", str(check_port(port)), "--headless", "--namespace", namespace,
            "--db-filename", str(root / "temporal.sqlite"), "--log-level", "error"]


def postgres_command(root: Path) -> list[str]:
    return [str(PG_BIN / "postgres"), "-D", str(root / "pgdata"),
            "-c", "listen_addresses=", "-c", f"unix_socket_directories={root / 'pgsock'}",
            "-c", "unix_socket_permissions=0700", "-p", str(PG_PORT)]


def _checked_command(arguments, cwd: Path, env: dict, *, timeout=60):
    result = subprocess.run(
        [str(part) for part in arguments], cwd=cwd, env=env, check=False,
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        timeout=timeout,
    )
    if result.returncode:
        raise PreflightError(f"Owned {Path(arguments[0]).name} command failed.")


def wait_temporal_listener(child, root: Path, port: int, env: dict):
    """Check the child owns the listener before allowing a gRPC connection."""
    def listening():
        if child.poll() is not None:
            raise PreflightError("Owned Temporal server exited before readiness.")
        result = subprocess.run(
            [str(LSOF), "-nP", "-a", "-p", str(child.pid), f"-iTCP:{port}",
             "-sTCP:LISTEN", "-Fn"], env=env, cwd=root,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False, timeout=5,
        )
        names = [line for line in result.stdout.decode().splitlines() if line.startswith("n")]
        if names and names != [f"n{LOOPBACK}:{port}"]:
            raise PreflightError("Temporal listener has an unexpected bind address.")
        return bool(names)

    wait_until(listening, timeout=35, description="Owned Temporal listener did not appear")


def wait_postgres_socket(child, root: Path):
    endpoint = root / "pgsock" / f".s.PGSQL.{PG_PORT}"

    def listening():
        if child.poll() is not None:
            raise PreflightError("Owned PostgreSQL server exited before readiness.")
        try:
            info = endpoint.lstat()
            rows = (root / "pgdata" / "postmaster.pid").read_text().splitlines()
        except FileNotFoundError:
            return False
        if (
            not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.getuid()
            or not rows or rows[0] != str(child.pid)
        ):
            raise PreflightError("Unexpected PostgreSQL socket or owner.")
        return len(rows) >= 8 and rows[7].strip() == "ready"

    wait_until(listening, timeout=25, description="Owned PostgreSQL socket did not appear")


def _pytest_arguments(group: str) -> list[str]:
    files = {
        "temporal": [f"{INTEGRATION}/test_durable_temporal_server.py"],
        "postgres-schema": [
            f"{INTEGRATION}/test_durable_postgres.py",
            *(f"{API_GROUP}/{name}" for name in PG_COMPATIBILITY),
        ],
        "postgres-legacy-queue": [f"{API_GROUP}/test_queue_concurrency.py"],
        "postgres-legacy-plan": [f"{API_GROUP}/test_db.py"],
    }
    return [
        sys.executable, "-m", "pytest", "-p", "pytest_asyncio.plugin",
        "-p", "services.integration_tests.durable_process_fixture",
        "-p", "no:terminal", *files[group],
    ]


def show_plan(tier: str) -> None:
    example_root = Path("/private/tmp/tsdur-XXXXXXXX")
    print("Read-only preflight verified required local files. No commands were executed.")
    print("Run creates one private 0700 scratch root and an allowlisted source copy.")
    print(f"Run requires {AUTH_FLAG}. No downloader, dotenv, or inherited DSN.")
    if tier in {"all", "temporal"}:
        print("Temporal commands and plan-time placeholders")
        print(f"{TEMPORAL_BINARY} server start-dev --help")
        command = temporal_command(example_root, PORT_MIN, "tsdur-AUTO")
        command[command.index("--port") + 1] = "<generated-loopback-port>"
        print(" ".join(command))
        print("lsof verifies the exact child PID owns the 127.0.0.1 listener before RPCs.")
        print(" ".join(_pytest_arguments("temporal")))
        print("pytest spawns production API and worker processes of the copied harness.")
        print("API uses an inherited reserved loopback listener. SQLite and workspace persist.")
        print("Raw Start/Signal/Describe/cancel/terminate/delete target owned test histories.")
        print("Fault tests shift synthetic proof timestamps, preserving the proof interval.")
        print("Crash tests terminate owned API/worker children and restart against the same state.")
    if tier in {"all", "postgres"}:
        print("PostgreSQL processes and commands")
        print(f"{PG_BIN / 'initdb'} -D {example_root / 'pgdata'} "
              "--username=teamswarm --auth-local=trust --auth-host=reject --no-locale")
        print(" ".join(postgres_command(example_root)))
        print(f"{PG_BIN / 'createdb'} -h {example_root / 'pgsock'} -p {PG_PORT} "
              "-U teamswarm <distinct-generated-database-per-group>")
        for group in TEST_ENV_KEYS:
            print(" ".join(_pytest_arguments(group)))
    print("Supervisor releases barriers and signals only handles it spawned.")
    print("Pytest has a 25-minute watchdog. Confirm owned PIDs stopped before scratch removal.")
    print("Service logs are discarded. No Temporal histories or credentials are written to logs.")


def _private_source(repo: Path, root: Path) -> tuple[Path, dict]:
    # Import only after CLI verification, with an explicit path for python -I.
    sys.path.insert(0, str(repo))
    from scripts.verify_local import copy_private_source, isolated_test_environment

    source, state = root / "source", root / "state"
    copy_private_source(repo, source)
    environment = isolated_test_environment(source, state)
    home = root / "home"
    home.mkdir(mode=0o700)
    environment.update({
        "HOME": str(home), "LANG": "C", "LC_ALL": "C",
        "TEAMSWARM_DURABLE_IT_ROOT": str(root),
    })
    return source, environment


def _run_postgres(root, source, env, owned):
    (root / "pgsock").mkdir(mode=0o700)
    _checked_command([PG_BIN / "initdb", "-D", root / "pgdata", "--username=teamswarm",
                      "--auth-local=trust", "--auth-host=reject", "--no-locale"], root, env)
    child = owned.start("postgres", postgres_command(root), cwd=root, env=env)
    wait_postgres_socket(child, root)
    databases = {}
    for group in (*TEST_ENV_KEYS, "postgres-migration"):
        key = TEST_ENV_KEYS.get(group)
        database = f"teamswarm_{secrets.token_hex(8)}"
        _checked_command(
            [PG_BIN / "createdb", "-h", root / "pgsock", "-p", PG_PORT,
             "-U", "teamswarm", database], root, env,
        )
        url = postgres_url(root, database)
        databases[group] = database
        if key:
            env[key] = url
        new_private_file(root / f"{group}.url", url)
    env["TEAMSWARM_TEST_FIXTURE_ROOT"] = str(root)
    return {"databases": databases, "postgres_pid": child.pid}


def _run_temporal(root, env, owned):
    _checked_command([TEMPORAL_BINARY, "server", "start-dev", "--help"], root, env, timeout=15)
    with reserve_loopback() as reservation:
        port = reservation.getsockname()[1]
    namespace, queue = f"tsdur-{uuid4().hex}", f"tsdur-{uuid4().hex}"
    child = owned.start(
        "temporal", temporal_command(root, port, namespace), cwd=root, env=env,
    )
    wait_temporal_listener(child, root, port, env)
    return {"address": f"{LOOPBACK}:{port}", "namespace": namespace,
            "queue": queue, "temporal_pid": child.pid}


@contextmanager
def _supervisor_interruptible():
    previous = signal.getsignal(signal.SIGTERM)

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def release_case_barriers(root: Path) -> None:
    for area in root.glob("case-*"):
        if (area / "barriers").is_dir():
            Barriers(area / "barriers").release_all()


def wait_test_group_shutdown(child, *, probe=os.killpg, timeout=55) -> None:
    """Verify the test controller and all its session's descendants stopped."""
    if child.pid <= 1 or child.poll() is None:
        raise PreflightError("Test controller shutdown could not be confirmed.")

    def no_group():
        try:
            probe(child.pid, 0)  # Existence check only. Never signal a read or reused PID.
        except ProcessLookupError:
            return True
        except PermissionError as error:
            raise PreflightError("Owned group shutdown could not be verified.") from error
        return False

    try:
        wait_until(no_group, timeout=timeout, description="Owned test child group remains alive")
    except AssertionError as error:
        raise PreflightError("Owned test child group shutdown remains unconfirmed.") from error


def finish_test_group(child, root: Path) -> None:
    release_case_barriers(root)
    if child.poll() is None:
        child.send_signal(signal.SIGINT)
        try:
            child.wait(timeout=ESCALATE_AFTER + 15)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=10)
    wait_test_group_shutdown(child)


def _run_test_group(group, root, source, env):
    print(f"Running required group {group}", flush=True)
    run_env = env.copy()
    run_env["TEAMSWARM_DURABLE_IT_GROUP"] = group
    # A separate session contains the direct child and its spawned test processes.
    pending = root / f"{group}.shutdown.pending"
    new_private_file(pending, "")
    child = subprocess.Popen(
        _pytest_arguments(group), cwd=source, env=run_env, stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
    )
    try:
        result = child.wait(timeout=1500)
        verdict = root / f"{group}.verdict"
        if verdict.is_file():
            _private_file(verdict)
            print(verdict.read_text(), flush=True)
        else:
            print(f"{group} exited {result} without an attested verdict", flush=True)
            return result or 1
        return result
    finally:
        finish_test_group(child, root)
        pending.unlink()


def run_authorized(tier: str) -> int:
    root = private_root(Path(tempfile.mkdtemp(prefix="tsdur-", dir=SCRATCH)))
    owned = OwnedProcesses()
    try:
        repo = Path(__file__).resolve().parents[2]
        source, env = _private_source(repo, root)
        token = secrets.token_hex(16)
        env["TEAMSWARM_DURABLE_IT_TOKEN"] = token
        marker = {"tier": tier, "token": token, "supervisor": os.getpid()}
        groups = []
        if tier in {"all", "temporal"}:
            marker.update(_run_temporal(root, env, owned))
            groups.append("temporal")
        if tier in {"all", "postgres"}:
            marker.update(_run_postgres(root, source, env, owned))
            groups.extend(TEST_ENV_KEYS)
        new_private_file(root / "owned.json", json.dumps(marker))
        result = 0
        for group in groups:
            result = _run_test_group(group, root, source, env) or result
        return result
    finally:
        # Prefer graceful descendants shutdown before stopping the owned servers.
        # Retain private state if any group shutdown remains unconfirmed.
        release_case_barriers(root)
        owned.close()
        if list(root.glob("*.shutdown.pending")):
            print(f"Retained {root} pending owned test group shutdown confirmation.",
                  file=sys.stderr)
            raise PreflightError("Owned process termination remains unconfirmed.")
        if (root / "pgsock" / f".s.PGSQL.{PG_PORT}").exists():
            raise PreflightError("PostgreSQL shutdown socket remains. Fixture root retained.")
        shutil.rmtree(root)


class RequiredVerdicts:
    def __init__(self, path: Path):
        self.path = path
        self.skipped = 0
        self.passed = 0
        self.failed = set()

    def pytest_runtest_logreport(self, report):
        self.skipped += report.skipped
        self.passed += report.when == "call" and report.passed
        if report.failed:
            name = report.nodeid.split("[", 1)[0].rsplit("::", 1)[-1]
            if re.fullmatch(r"test_[a-z0-9_]+", name):
                self.failed.add(name)

    def pytest_sessionfinish(self, session, exitstatus):
        if self.skipped or not self.passed or self.passed != session.testscollected:
            if not exitstatus:
                session.exitstatus = 1
        new_private_file(self.path, json.dumps({
            "collected": session.testscollected, "passed": self.passed,
            "skipped": self.skipped, "exit": int(session.exitstatus),
            "failed_test_names": sorted(self.failed),
        }))


def pytest_configure(config):
    """Loaded explicitly by the supervised runner, never by ordinary collection."""
    if config.option.collectonly:
        return
    group = os.environ.get("TEAMSWARM_DURABLE_IT_GROUP", "")
    if group not in {"temporal", *TEST_ENV_KEYS}:
        raise PreflightError("No owned native pytest group was specified.")
    data = read_marker(os.environ, "temporal" if group == "temporal" else "postgres")
    if group != "temporal":
        for name, key in TEST_ENV_KEYS.items():
            target = data["root"] / f"{name}.url"
            _private_file(target)
            expected = postgres_url(data["root"], data["databases"][name])
            if expected != target.read_text() or expected != os.environ.get(key):
                raise PreflightError("PostgreSQL URL is not an owned generated resource.")
    config.pluginmanager.register(RequiredVerdicts(data["root"] / f"{group}.verdict"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "run"])
    parser.add_argument("--tier", choices=["all", "temporal", "postgres"], required=True)
    parser.add_argument(AUTH_FLAG, action="store_true")
    parser.add_argument("--temporal-binary", type=Path, default=TEMPORAL_BINARY)
    parser.add_argument("--temporal-sha256", default=BINARY_SHA256)
    parser.add_argument("--postgres-bin", type=Path, default=PG_BIN)
    options = parser.parse_args()
    try:
        if (options.temporal_binary, options.temporal_sha256, options.postgres_bin) != (
            TEMPORAL_BINARY, BINARY_SHA256, PG_BIN,
        ):
            raise PreflightError("Executable assertions must match the reviewed bundle.")
        reject_inherited_services(os.environ)
        if options.action == "run" and not options.authorize_owned_services:
            raise PreflightError("Owned service startup needs explicit operator authorization.")
        if options.action == "plan" and options.authorize_owned_services:
            raise PreflightError("The offline plan does not accept a service authorization flag.")
        preflight(options.tier)
        if options.action == "plan":
            show_plan(options.tier)
            return 0
        with _supervisor_interruptible():
            return run_authorized(options.tier)
    except (PreflightError, KeyboardInterrupt) as error:
        print(str(error) or "Owned integration run interrupted.", file=sys.stderr)
        return 2


def _case_directory(root: Path, case: str) -> Path:
    if not re.fullmatch(r"case-[0-9a-f]{16}", case):
        raise PreflightError("Invalid private fixture case name.")
    path = root / case
    if (
        not path.is_dir() or path.is_symlink() or path.stat().st_uid != os.getuid()
        or stat.S_IMODE(path.stat().st_mode) != 0o700
    ):
        raise PreflightError("Invalid private fixture case directory.")
    return path


class ApplicationCase:
    """Two production entry points with distinct owned PID handles."""

    def __init__(
        self, marker: dict, *, provider_script="complete", database_url=None, max_attempts=2,
        api_listener=True,
    ):
        self.marker = marker
        self.root = marker["root"]
        self.path = self.root / f"case-{secrets.token_hex(8)}"
        self.path.mkdir(mode=0o700)
        self.workspace = self.path / "workspace"
        self.workspace.mkdir(mode=0o700)
        barriers = self.path / "barriers"
        barriers.mkdir(mode=0o700)
        self.barriers = Barriers(barriers)
        self.owned = OwnedProcesses(new_session=False)
        self.database_url = database_url or f"sqlite+aiosqlite:///{self.path / 'case.sqlite'}"
        self.provider_script = provider_script
        if max_attempts not in (1, 2):
            raise PreflightError("Invalid fixture attempt cap.")
        self.max_attempts = max_attempts
        self.reservation = reserve_loopback() if api_listener and "address" in marker else None
        self.port = self.reservation.getsockname()[1] if self.reservation else None
        self.queue = f"{marker.get('queue', 'private-native')}-{self.path.name}"
        self.source = Path(__file__).resolve().parents[2]

    def env(self, backend):
        values = {
            key: value for key, value in os.environ.items()
            if key in {"PATH", "HOME", "TMPDIR", "PYTHONPATH", "PYTHONUTF8", "LANG", "LC_ALL",
                       "PYTHONDONTWRITEBYTECODE", "GIT_CONFIG_GLOBAL", "GIT_CONFIG_NOSYSTEM",
                       "GIT_TERMINAL_PROMPT", "TEAMSWARM_DURABLE_IT_ROOT",
                       "TEAMSWARM_DURABLE_IT_TOKEN"}
        }
        values.update({
            "TEAMSWARM_DURABLE_IT_PARENT": str(os.getpid()),
            "TEAMSWARM_DURABLE_IT_SUPERVISOR": str(self.marker["supervisor"]),
            "TEAMSWARM_DATABASE_URL": self.database_url,
            "TEAMSWARM_PROJECT_CONTEXT_ROOTS": str(self.workspace),
            "TEAMSWARM_SKILL_ROOTS": str(self.source / "skills"),
            "TEAMSWARM_PROVIDER_MODE": "mock", "TEAMSWARM_WORKFLOW_BACKEND": backend,
            "TEAMSWARM_TEMPORAL_ADDRESS": self.marker.get("address", "127.0.0.1:49152"),
            "TEAMSWARM_TEMPORAL_NAMESPACE": self.marker.get("namespace", "private-native"),
            "TEAMSWARM_TEMPORAL_TASK_QUEUE": self.queue,
            "TEAMSWARM_TEMPORAL_RECONCILE_SECONDS": "1",
            "TEAMSWARM_TEMPORAL_DISPATCH_POLL_SECONDS": "0.15",
            "TEAMSWARM_TEMPORAL_RELAY_LEASE_SECONDS": "3",
            "TEAMSWARM_TEMPORAL_RELAY_CONCURRENCY": "1",
            "TEAMSWARM_TASK_LEASE_SECONDS": "4", "TEAMSWARM_MAX_TOOL_CALLS_PER_TASK": "2",
            "TEAMSWARM_MAX_TASK_ATTEMPTS": str(self.max_attempts),
            "TEAMSWARM_RESPONSE_CACHE_ENABLED": "false",
        })
        return values

    def start(self, label, *, backend="temporal", role=None):
        role = role or label
        args = [sys.executable, "-m", "services.integration_tests.durable_process_fixture",
                "_owned_child", role, self.path.name, self.provider_script]
        extras = ()
        if role == "api":
            if self.reservation is None:
                raise PreflightError("No private API listener reserved.")
            extras = (self.reservation.fileno(),)
        return self.owned.start(
            label, [*args, *(str(x) for x in extras)], cwd=self.source,
            env=self.env(backend), pass_fds=extras,
        )

    def close(self):
        self.barriers.release_all()
        if self.reservation is not None:
            self.reservation.close()
        self.owned.close()
        new_private_file(self.path / "shutdown.confirmed", "")


PROVIDER_SCRIPTS = {"complete", "tool", "command", "two_tools", "invalid_after_command"}
TERMINAL_SENTINEL = "synthetic-private-dur10-result-5486"
OBJECTIVE_SENTINEL = "synthetic-private-dur10-objective-7628"
EFFECT_CONTENT = "synthetic-private-dur10-file-3319"
ARG_SENTINEL = "synthetic-private-dur10-key-2561"


def _runtime_factory(barriers: Barriers, script: str, workspace: Path, *, role: str):
    from contextvars import ContextVar

    from services.api.app.durable_state import DurableState
    from services.api.app.providers import MockProvider, ProviderResult
    from services.api.app.runtime import RunService
    from services.api.app.tools import ToolGateway
    from services.api.app.version_control import VersionSnapshot

    receipt_context = ContextVar("fixture_receipt", default=None)

    def tool(name, arguments, key=None):
        return "TOOL_CALL: " + json.dumps({
            "name": name, "arguments": arguments, "idempotency_key": key,
        })

    def write(index):
        content = EFFECT_CONTENT if index == 1 else f"{EFFECT_CONTENT}-second"
        return tool("workspace.write_file", {"path": "effect.txt", "content": content},
                    f"{ARG_SENTINEL}-{index}")

    def command():
        return tool("workspace.run_command", {"command": ["npm", "test"]})

    class CountingProvider(MockProvider):
        def __init__(self):
            self.index = 0

        async def generate(self, prompt, model):
            if role == "api":
                await barriers.apause("api_provider_effect")
                return await super().generate(prompt, model)
            self.index += 1
            await barriers.apause("provider_entered")
            scripted = {
                "tool": (write(1),),
                "command": (command(),),
                "two_tools": (write(1), write(2)),
                "invalid_after_command": (command(), " "),
            }
            choices = scripted.get(script, ())
            response = choices[self.index - 1] if self.index <= len(choices) else TERMINAL_SENTINEL
            result = ProviderResult(response, 2, 3, "internally_metered")
            await barriers.apause("provider_after_effect")
            return result

    class FakeGit:
        def snapshot(self, **kwargs):
            assert Path(kwargs["workspace_root"]) == workspace
            barriers.pause("snapshot_entered")
            with (workspace / "snapshot-cycles").open("a", encoding="utf-8") as output:
                output.write(f"{kwargs['cycle']}\n")
            barriers.pause("snapshot_after_effect")
            return VersionSnapshot("created", "synthetic-revision", "Synthetic snapshot")

        snapshot_durable = snapshot

    class ObservedRuntime(RunService):
        async def _claim_durable_target(self, *args, **kwargs):
            from services.api.app.durable_state import TaskClaim

            claim = await super()._claim_durable_target(*args, **kwargs)
            if isinstance(claim, TaskClaim):
                await barriers.apause("task_claim_committed")
            return claim

        async def inspect_run(self, request, **kwargs):
            if barriers.held("continued_inspect_entered"):
                from temporalio import activity

                if activity.info().workflow_run_id != request.first_chain_uuid:
                    await barriers.apause("continued_inspect_entered")
            if barriers.held("inspect_private_failure"):
                from temporalio.exceptions import ApplicationError

                barriers.release("inspect_private_failure")
                barriers.record("inspect_failure_injected")
                raise ApplicationError(OBJECTIVE_SENTINEL, non_retryable=True)
            result = await super().inspect_run(request, **kwargs)
            await barriers.apause("inspect_committed")
            return result

        async def _accept_provider_receipt(self, *args, output, **kwargs):
            point = "publication" if output is not None else "provider"
            token = receipt_context.set(point)
            try:
                return await super()._accept_provider_receipt(*args, output=output, **kwargs)
            finally:
                receipt_context.reset(token)

        async def _record_durable_tool(self, execution, request, result, *, effect=None):
            point = "command" if request.name in ToolGateway.command_tools else "tool"
            token = receipt_context.set(point)
            try:
                return await super()._record_durable_tool(
                    execution, request, result, effect=effect,
                )
            finally:
                receipt_context.reset(token)

        async def _store_finalizer_receipt(self, execution, result):
            point = execution.claim.target.kind.value
            token = receipt_context.set(point)
            try:
                return await super()._store_finalizer_receipt(execution, result)
            finally:
                receipt_context.reset(token)

        async def _commit_durable_write(self, session):
            point = receipt_context.get()
            committed = await super()._commit_durable_write(session)
            if point is None or not committed:
                return committed
            ordinal = barriers.count(f"{point}_receipt_committed") + 1
            generic_fault = f"{point}_lose_receipt_ack"
            exact_fault = f"{generic_fault}_{ordinal}"
            drop = next((name for name in (generic_fault, exact_fault)
                         if barriers.held(name)), None)
            await barriers.apause(f"{point}_receipt_committed")
            if drop:
                barriers.release(drop)
                barriers.record(f"{point}_receipt_ack_lost")
                return False
            return True

    if role == "worker":
        original_task = DurableState.admit_task_effect
        original_finalizer = DurableState.admit_finalizer
        original_tool = ToolGateway.execute
        original_rollback = ToolGateway.rollback

        async def admit_task(state, claim, outer, inner, kind, **kwargs):
            name = kind.value
            await barriers.apause(f"{name}_before_marker")
            effect = await original_task(state, claim, outer, inner, kind, **kwargs)
            if effect is not None:
                await barriers.apause(f"{name}_marker_committed")
            return effect

        async def admit_finalizer(state, claim, **kwargs):
            name = claim.target.kind.value
            await barriers.apause(f"{name}_before_marker")
            committed = await original_finalizer(state, claim, **kwargs)
            if committed:
                await barriers.apause(f"{name}_marker_committed")
            return committed

        def run_tool(gateway, request, *policy):
            name = "command" if request.name in gateway.command_tools else "tool"
            barriers.pause(f"{name}_entered")
            result = original_tool(gateway, request, *policy)
            if result.status == "succeeded":
                barriers.pause(f"{name}_after_effect")
            return result

        def synthetic_command(gateway, argv, cwd):
            assert argv == ["npm", "test"] and cwd == workspace
            (workspace / "command.txt").write_text(EFFECT_CONTENT)
            return "exit_code=0"

        def rollback(gateway, *args, **kwargs):
            barriers.pause("rollback_entered")
            result = original_rollback(gateway, *args, **kwargs)
            barriers.pause("rollback_after_effect")
            return result

        DurableState.admit_task_effect = admit_task
        DurableState.admit_finalizer = admit_finalizer
        ToolGateway.execute = run_tool
        ToolGateway._run = synthetic_command
        ToolGateway.rollback = rollback

    return lambda: ObservedRuntime(CountingProvider(), role == "api", FakeGit())


async def _worker(barriers: Barriers, script: str, workspace: Path):
    from services.worker.temporal_transport import TemporalTransport
    from services.worker.worker import TemporalWorkerProcess

    class ObservedTransport(TemporalTransport):
        async def describe_workflow(self, run_uuid, *, execution_run_uuid=None):
            if barriers.held("describe_drop") or (
                execution_run_uuid is not None and barriers.held("pinned_describe_drop")
            ):
                barriers.record("describe_unavailable")
                raise TimeoutError
            result = await super().describe_workflow(
                run_uuid, execution_run_uuid=execution_run_uuid,
            )
            barriers.record("describe_positive" if result else "describe_missing")
            return result

        async def start(self, run_uuid):
            barriers.record("start_transport_entered")
            if barriers.held("start_do_not_send"):
                barriers.record("start_pre_send_fault")
                raise TimeoutError
            barriers.record("start_rpc_entered")
            await super().start(run_uuid)
            barriers.record("start_rpc_accepted")
            if barriers.held("start_lose_ack"):
                barriers.release("start_lose_ack")
                if barriers.held("start_hide_describe"):
                    barriers.arm("describe_drop")
                barriers.record("start_ack_lost")
                raise TimeoutError

        async def signal(self, run_uuid, generation):
            await barriers.apause("signal_before_send")
            barriers.record("signal_rpc_entered")
            await super().signal(run_uuid, generation)
            await barriers.apause("signal_sent")
            if barriers.held("signal_lose_ack"):
                barriers.release("signal_lose_ack")
                await barriers.apause("signal_ack_lost")
                raise TimeoutError

    async def connect(route, *, rpc_timeout_seconds):
        transport = await ObservedTransport.connect(
            route, rpc_timeout_seconds=rpc_timeout_seconds,
        )
        barriers.record("worker_connected")
        return transport

    process = TemporalWorkerProcess(
        service_factory=_runtime_factory(barriers, script, workspace, role="worker"),
        connect=connect,
    )
    loop = asyncio.get_running_loop()
    loop.add_signal_handler(signal.SIGTERM, process.stop)
    try:
        await process.run()
    finally:
        await process.aclose()


def _api(barriers: Barriers, script: str, workspace: Path, fd: int):
    import uvicorn

    from services.api.app import main as production

    production.service = _runtime_factory(barriers, script, workspace, role="api")()
    listener = socket.socket(fileno=fd)
    assert listener.getsockname()[0] == LOOPBACK
    server = uvicorn.Server(uvicorn.Config(
        production.app, host=LOOPBACK, port=listener.getsockname()[1],
        access_log=False, log_level="critical", timeout_graceful_shutdown=32,
    ))
    # Uvicorn re-raises its caught signal after the lifespan has completed.
    previous = signal.signal(signal.SIGTERM, lambda *_: None)
    try:
        server.run(sockets=[listener])
        barriers.record("api_shutdown_complete")
    finally:
        signal.signal(signal.SIGTERM, previous)


def _watch_parent(expected: int, barriers: Barriers):
    while os.getppid() == expected:
        time.sleep(0.25)
    barriers.release_all()
    os.kill(os.getpid(), signal.SIGTERM)
    time.sleep(ESCALATE_AFTER)
    os._exit(4)


def _owned_child(arguments: list[str]):
    role, case, script, *fd = arguments
    parent = int(os.environ.get("TEAMSWARM_DURABLE_IT_PARENT", 0))
    supervisor = int(os.environ.get("TEAMSWARM_DURABLE_IT_SUPERVISOR", 0))
    if os.getppid() != parent or parent <= 1 or supervisor <= 1:
        raise PreflightError("Owned application process has no valid fixture parent.")
    if (role not in {"api", "worker", "db-init", "db-interrupt"} or
            script not in PROVIDER_SCRIPTS or len(fd) != int(role == "api")):
        raise PreflightError("Invalid owned child role or adapter script.")
    tier = "temporal" if role in {"api", "worker"} else "postgres"
    marker = read_marker(os.environ, tier, parent_pid=supervisor)
    path = _case_directory(marker["root"], case)
    if Path.cwd() != marker["root"] / "source":
        raise PreflightError("Owned application process needs an isolated source copy.")
    url = os.environ.get("TEAMSWARM_DATABASE_URL", "")
    private_sqlite = f"sqlite+aiosqlite:///{path / 'case.sqlite'}"
    if role in {"api", "worker"}:
        if url != private_sqlite:
            raise PreflightError("Owned application database is outside the case.")
        expected = {
            "TEAMSWARM_TEMPORAL_ADDRESS": marker["address"],
            "TEAMSWARM_TEMPORAL_NAMESPACE": marker["namespace"],
            "TEAMSWARM_TEMPORAL_TASK_QUEUE": f"{marker['queue']}-{case}",
            "TEAMSWARM_PROJECT_CONTEXT_ROOTS": str(path / "workspace"),
        }
        if any(os.environ.get(key) != value for key, value in expected.items()):
            raise PreflightError("Owned application route or workspace differs from fixture.")
    barriers = Barriers(path / "barriers")
    threading.Thread(target=_watch_parent, args=(parent, barriers), daemon=True).start()
    if role == "api":
        _api(barriers, script, path / "workspace", int(fd[0]))
    elif role == "worker":
        asyncio.run(_worker(barriers, script, path / "workspace"))
    else:
        allowed = {postgres_url(marker["root"], db) for db in marker["databases"].values()}
        if url not in allowed | {private_sqlite}:
            raise PreflightError("Owned migration database is outside the fixture.")
        asyncio.run(_migration_process(barriers, interrupted=role == "db-interrupt"))
    return 0


async def _migration_process(barriers: Barriers, *, interrupted: bool):
    from sqlalchemy import event

    from services.api.app import db

    def schema_gate(statement):
        normalized = " ".join(statement.lower().split())
        return normalized == "begin immediate" or "pg_advisory_xact_lock(817294602" in normalized

    @event.listens_for(db.engine.sync_engine, "before_cursor_execute")
    def before_ddl(connection, cursor, statement, parameters, context, many):
        if not interrupted and schema_gate(statement):
            barriers.record("migration_gate_attempt")

    @event.listens_for(db.engine.sync_engine, "after_cursor_execute")
    def after_ddl(connection, cursor, statement, parameters, context, many):
        if interrupted and "create table temporal_runs" in " ".join(statement.lower().split()):
            barriers.pause("migration_partial")
        if not interrupted and schema_gate(statement):
            barriers.pause("migration_gate_held")

    if not interrupted:
        await barriers.apause("migration_ready")
    try:
        await db.init_db()
        barriers.record("migration_completed")
    finally:
        await db.engine.dispose()


if __name__ == "__main__":
    if sys.argv[1:2] == ["_owned_child"]:
        raise SystemExit(_owned_child(sys.argv[2:]))
    raise SystemExit(main())
