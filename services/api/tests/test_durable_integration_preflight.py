"""Offline checks for the opt-in native fixture and its process boundaries."""

import asyncio
import errno
import importlib
import json
import os
import signal
import socket
import subprocess
import sys
import tomllib
from pathlib import Path
from threading import Thread
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import pytest
from temporalio.service import RPCError, RPCStatusCode

from services.integration_tests import durable_process_fixture as fixture


@pytest.fixture
def private_root(tmp_path, monkeypatch):
    monkeypatch.setattr(fixture, "SCRATCH", tmp_path)
    root = tmp_path / "tsdur-12345678"
    root.mkdir(mode=0o700)
    return root


@pytest.mark.parametrize("name", [
    "PGHOST", "PGSERVICE", "DATABASE_URL", "TEAMSWARM_DATABASE_URL", "TEMPORAL_ADDRESS",
    "TEAMSWARM_TEST_POSTGRES_SCHEMA_URL", "TEAMSWARM_DURABLE_IT_ROOT",
    "TEAMSWARM_TEMPORAL_NAMESPACE",
])
def test_inherited_external_resources_are_refused_without_echo(name):
    with pytest.raises(fixture.PreflightError, match="Clear inherited"):
        fixture.reject_inherited_services({name: "private-synthetic-value"})
    fixture.reject_inherited_services({"OPENAI_API_KEY": "ignored-and-never-passed"})


def test_root_and_marker_must_be_private_owned_and_parent_bound(private_root, monkeypatch):
    token = "a" * 32
    env = {"TEAMSWARM_DURABLE_IT_ROOT": str(private_root), "TEAMSWARM_DURABLE_IT_TOKEN": token}
    supervisor = 123456
    monkeypatch.setattr(os, "getppid", lambda: supervisor)
    marker = private_root / "owned.json"
    with pytest.raises(fixture.PreflightError):
        fixture.read_marker(env, "temporal")
    data = {
        "supervisor": supervisor, "token": token, "tier": "temporal", "temporal_pid": 123457,
        "namespace": "tsdur-" + "b" * 32, "queue": "tsdur-" + "c" * 32,
        "address": "127.0.0.1:51234",
    }
    fixture.new_private_file(marker, json.dumps(data))
    assert fixture.read_marker(env, "temporal")["root"] == private_root
    with pytest.raises(fixture.PreflightError, match="does not authorize"):
        fixture.read_marker(env, "postgres")
    with pytest.raises(fixture.PreflightError):
        fixture.read_marker(env | {"TEAMSWARM_DURABLE_IT_TOKEN": "d" * 32}, "temporal")
    with pytest.raises(fixture.PreflightError):
        fixture.read_marker(env, "temporal", parent_pid=1)
    marker.chmod(0o644)
    with pytest.raises(fixture.PreflightError, match="private and owned"):
        fixture.read_marker(env, "temporal")
    marker.chmod(0o600)
    marker.write_text(json.dumps(data | {"address": "192.0.2.10:51234"}))
    with pytest.raises(fixture.PreflightError, match="not owned loopback"):
        fixture.read_marker(env, "temporal")
    marker.write_text(json.dumps(data | {"temporal_pid": 1}))
    with pytest.raises(fixture.PreflightError, match="PID is invalid"):
        fixture.read_marker(env, "temporal")
    marker.unlink()
    destination = private_root / "unrelated"
    destination.touch()
    marker.symlink_to(destination)
    with pytest.raises(fixture.PreflightError, match="unsafe"):
        fixture.read_marker(env, "temporal")


def test_private_root_and_generated_socket_shape(private_root):
    url = fixture.postgres_url(private_root, "teamswarm_" + "1" * 16)
    assert url.startswith("postgresql+asyncpg://teamswarm@/")
    assert "host=%2F" in url and "port=55432" in url
    with pytest.raises(fixture.PreflightError):
        fixture.postgres_url(private_root, "public")
    with pytest.raises(fixture.PreflightError):
        fixture.private_root(private_root.parent)
    private_root.chmod(0o755)
    with pytest.raises(fixture.PreflightError, match="private owned directory"):
        fixture.private_root(private_root)


def test_missing_symlink_wrong_mode_and_digest_binary_preflight(tmp_path):
    path = tmp_path / "temporal"
    with pytest.raises(fixture.PreflightError, match="absent"):
        fixture._plain_file(path, executable=True)
    fixture.new_private_file(path, "abc")
    with pytest.raises(fixture.PreflightError, match="unsafe"):
        fixture._plain_file(path, executable=True)
    path.chmod(0o700)
    with pytest.raises(fixture.PreflightError, match="digest mismatch"):
        fixture._check_digest(path, "0" * 64)
    fixture._check_digest(path, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
    alias = tmp_path / "alias"
    alias.symlink_to(path)
    with pytest.raises(fixture.PreflightError, match="unsafe"):
        fixture._plain_file(alias, executable=True)


@pytest.mark.parametrize("port", [True, -1, 7233, 5432, 65536, "51234"])
def test_reject_invalid_or_default_port(port):
    with pytest.raises(fixture.PreflightError, match="ephemeral"):
        fixture.check_port(port)


def test_refuse_occupied_loopback_port_without_fallback_or_retry(monkeypatch):
    calls = []

    class Occupied:
        def bind(self, address):
            calls.append(address)
            raise OSError(errno.EADDRINUSE, "fixture occupied")

        def close(self):
            calls.append("closed")

    monkeypatch.setattr(socket, "socket", lambda *_: Occupied())
    with pytest.raises(OSError) as error:
        fixture.reserve_loopback(51234)
    assert error.value.errno == errno.EADDRINUSE
    assert calls == [("127.0.0.1", 51234), "closed"]


def test_cli_gate_collection_and_opt_in_plan_do_not_touch_services(monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail("Offline fixture unexpectedly attempted a process or socket")

    monkeypatch.setattr(fixture, "reserve_loopback", forbidden)
    monkeypatch.setattr(fixture, "_checked_command", forbidden)
    monkeypatch.setattr(fixture, "run_authorized", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    for key in tuple(os.environ):
        try:
            fixture.reject_inherited_services({key: ""})
        except fixture.PreflightError:
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(sys, "argv", ["fixture", "run", "--tier", "all"])
    assert fixture.main() == 2
    assert "explicit operator authorization" in capsys.readouterr().err
    monkeypatch.setattr(sys, "argv", ["fixture", "plan", "--tier", "all", fixture.AUTH_FLAG])
    assert fixture.main() == 2
    monkeypatch.setattr(fixture, "preflight", lambda _: None)
    monkeypatch.setattr(sys, "argv", ["fixture", "plan", "--tier", "all"])
    assert fixture.main() == 0
    output = capsys.readouterr().out
    for token in ("start-dev", "listen_addresses=", "server start-dev --help", "createdb"):
        assert token in output
    assert "test_durable_postgres.py" in output and "test_durable_temporal_server.py" in output
    fixture.pytest_configure(SimpleNamespace(option=SimpleNamespace(collectonly=True)))
    for name in ("test_durable_postgres", "test_durable_temporal_server"):
        importlib.import_module(f"services.integration_tests.{name}")
    project = Path(__file__).resolve().parents[3] / "pyproject.toml"
    testpaths = tomllib.loads(project.read_text())["tool"]["pytest"]["ini_options"]["testpaths"]
    assert all("integration_tests" not in value for value in testpaths)


async def test_stale_signal_flood_paces_and_reuses_request_id_within_budget(monkeypatch):
    from services.integration_tests import test_durable_temporal_server as live

    initial = SimpleNamespace(execution_run_uuid=uuid4())
    successor = SimpleNamespace(execution_run_uuid=uuid4())
    describe = AsyncMock(side_effect=[initial, initial, initial, successor])
    case = SimpleNamespace(id=uuid4(), transport=SimpleNamespace(describe_workflow=describe))
    signal = AsyncMock(side_effect=[RPCError("Synthetic pressure", RPCStatusCode.RESOURCE_EXHAUSTED,
                                            b""), None, None, None, None, None])
    sleep = AsyncMock()
    monkeypatch.setattr(live, "HISTORY_EVENT_LIMIT", 5)
    monkeypatch.setattr(live, "raw_signal", signal)
    monkeypatch.setattr(live, "asyncio", SimpleNamespace(sleep=sleep, timeout=asyncio.timeout))

    assert await live.roll_history_with_stale_signals(case, initial, 9) is successor
    assert describe.await_count == 4
    assert [call.args for call in sleep.await_args_list] == [(0.25,)] + [(0.05,)] * 5
    assert all(call.args == (case, 9) for call in signal.await_args_list)
    first, retry, *rest = [call.kwargs["request_id"] for call in signal.await_args_list]
    assert first == retry
    assert len({first, *rest}) == 5
    assert all(isinstance(request_id, UUID) and request_id.version == 4
               for request_id in [first, *rest])


@pytest.mark.parametrize("result", ["continued", "persistent pressure", "unrelated failure"])
async def test_stale_signal_flood_stops_on_cutover_or_propagates_failure(monkeypatch, result):
    from services.integration_tests import test_durable_temporal_server as live

    initial = SimpleNamespace(execution_run_uuid=uuid4())
    successor = SimpleNamespace(execution_run_uuid=uuid4())
    describe = AsyncMock(return_value=initial)
    if result == "continued":
        describe.side_effect = [initial, successor]
    case = SimpleNamespace(id=uuid4(), transport=SimpleNamespace(describe_workflow=describe))
    status = (RPCStatusCode.UNAVAILABLE if result == "unrelated failure"
              else RPCStatusCode.RESOURCE_EXHAUSTED)
    error = RPCError("Synthetic signal failure", status, b"")
    signal = AsyncMock(side_effect=error)
    sleep = AsyncMock()
    monkeypatch.setattr(live, "raw_signal", signal)
    monkeypatch.setattr(live, "asyncio", SimpleNamespace(sleep=sleep, timeout=asyncio.timeout))

    if result == "continued":
        assert await live.roll_history_with_stale_signals(case, initial, 9) is successor
        delays = [(0.25,)]
    else:
        with pytest.raises(RPCError) as exc:
            await live.roll_history_with_stale_signals(case, initial, 9)
        assert exc.value is error
        delays = [(0.25,), (0.5,), (1.0,)] if result == "persistent pressure" else []
    assert [call.args for call in sleep.await_args_list] == delays
    assert signal.await_count == (1 if result == "continued" else len(delays) + 1)
    assert len({call.kwargs["request_id"] for call in signal.await_args_list}) == 1


class FakeProcess:
    def __init__(self, pid=40312, *, stubborn=False):
        self.pid = pid
        self.actions = []
        self.returncode = None
        self.stubborn = stubborn

    def poll(self):
        return self.returncode

    def terminate(self):
        self.actions.append("terminate")
        if not self.stubborn:
            self.returncode = -signal.SIGTERM

    def send_signal(self, signum):
        self.actions.append(signum)

    def kill(self):
        self.actions.append("kill")
        self.returncode = -signal.SIGKILL

    def wait(self, *, timeout):
        self.actions.append("wait")
        if self.returncode is None:
            raise subprocess.TimeoutExpired("synthetic-process", timeout)
        return self.returncode


def test_owned_shutdown_never_accepts_foreign_numeric_pid_and_can_escalate(private_root):
    child = FakeProcess(stubborn=True)
    foreign = FakeProcess(pid=40313)
    supervisor = fixture.OwnedProcesses(popen=lambda *a, **k: child)
    assert supervisor.start("only", ["fake"], cwd=private_root, env={}) is child
    with pytest.raises(KeyError):
        supervisor.stop(str(foreign.pid))
    supervisor.close()
    assert child.actions == ["terminate", "wait", "kill", "wait"]
    assert child.poll() == -signal.SIGKILL and not supervisor.children
    assert not foreign.actions


def test_controller_interruption_releases_holds_and_checks_child_group(private_root, monkeypatch):
    directory = private_root / "case-abcd" / "barriers"
    directory.mkdir(parents=True)
    barriers = fixture.Barriers(directory)
    barriers.arm("effect")
    child = FakeProcess(stubborn=True)
    observed = []

    def confirm(process):
        assert not barriers.held("effect")
        assert process.poll() == -signal.SIGKILL
        observed.append(process.pid)

    monkeypatch.setattr(fixture, "wait_test_group_shutdown", confirm)
    fixture.finish_test_group(child, private_root)
    assert child.actions == [signal.SIGINT, "wait", "kill", "wait"]
    assert observed == [child.pid]


def test_controller_exit_alone_cannot_authorize_root_removal():
    child = FakeProcess()
    child.returncode = 0
    checks = []

    def orphan_alive(pid, signum):
        checks.append((pid, signum))

    with pytest.raises(fixture.PreflightError, match="unconfirmed"):
        fixture.wait_test_group_shutdown(child, probe=orphan_alive, timeout=0.03)
    assert checks and set(checks) == {(child.pid, 0)}
    assert child.actions == []

    def absent(pid, signum):
        assert (pid, signum) == (child.pid, 0)
        raise ProcessLookupError

    fixture.wait_test_group_shutdown(child, probe=absent, timeout=0.03)


def test_independent_file_barrier_durably_observes_effects_and_releases(tmp_path):
    barriers = fixture.Barriers(tmp_path)
    barriers.arm("committed")
    result = []
    executor = Thread(target=lambda: (barriers.pause("committed"), result.append(1)))
    executor.start()
    try:
        fixture.wait_until(lambda: barriers.count("committed") == 1, timeout=1,
                           description="offline barrier record missing")
        assert not result and executor.is_alive()
        evidence, = tuple(tmp_path.glob("committed.event.*"))
        assert int(evidence.read_text()) == os.getpid()
    finally:
        barriers.release_all()
        executor.join(timeout=1)
    assert result == [1] and not executor.is_alive()


def test_required_group_treats_zero_or_skipped_nodes_as_a_failure(tmp_path):
    for index, report in enumerate((None, SimpleNamespace(
        skipped=True, failed=False, when="setup", passed=False,
    ))):
        path = tmp_path / str(index)
        reporter = fixture.RequiredVerdicts(path)
        session = SimpleNamespace(exitstatus=0, testscollected=index)
        if report is not None:
            reporter.pytest_runtest_logreport(report)
        reporter.pytest_sessionfinish(session, 0)
        verdict = json.loads(path.read_text())
        assert verdict["exit"] == 1
        assert verdict["collected"] == index
        assert verdict["skipped"] == index


async def test_replay_definitions_prepare_and_privacy_walks_protobuf():
    from temporalio import workflow
    from temporalio.api.common.v1 import Payloads
    from temporalio.api.failure.v1 import Failure
    from temporalio.api.history.v1 import (
        ActivityTaskFailedEventAttributes,
        HistoryEvent,
        WorkflowExecutionStartedEventAttributes,
    )
    from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner, SandboxRestrictions

    from services.integration_tests import test_durable_temporal_server as live
    from services.worker.durable_contracts import WorkflowInput
    from services.worker.temporal_transport import TEMPORAL_DATA_CONVERTER

    runner = SandboxedWorkflowRunner(
        restrictions=SandboxRestrictions.default.with_passthrough_modules(live.__name__),
    )
    for definition in (live.RunWorkflow, live.WrongFirstCommand):
        runner.prepare_workflow(workflow._Definition.must_from_class(definition))
    assert len(live.replayers()) == 2
    payload = TEMPORAL_DATA_CONVERTER.payload_converter.to_payloads([WorkflowInput(str(uuid4()))])
    history = HistoryEvent(
        event_type=live.STARTED,
        workflow_execution_started_event_attributes=WorkflowExecutionStartedEventAttributes(
            input=Payloads(payloads=payload),
        ),
    )
    assert live.inspect_protobuf(history) == 1
    failure = HistoryEvent(
        activity_task_failed_event_attributes=ActivityTaskFailedEventAttributes(
            failure=Failure(message="outer safe failure", cause=Failure(
                message=fixture.OBJECTIVE_SENTINEL,
            )),
        ),
    )
    with pytest.raises(AssertionError, match="private sentinel"):
        live.inspect_protobuf(failure)


@pytest.fixture
def sdk_build_ids():
    from temporalio.common import SearchAttributeKey
    from temporalio.converter import encode_typed_search_attribute_value

    return encode_typed_search_attribute_value(
        SearchAttributeKey.for_keyword_list("BuildIds"), ["unversioned"],
    )


@pytest.mark.parametrize("carrier", ["header", "memo", "search_attributes"])
@pytest.mark.parametrize("wire_type", ["durable_dto", "keyword_list"])
def test_history_rejects_forbidden_app_carriers(carrier, wire_type, sdk_build_ids):
    from temporalio.api.history.v1 import HistoryEvent

    from services.integration_tests import test_durable_temporal_server as live
    from services.worker.durable_contracts import WorkflowInput
    from services.worker.temporal_transport import TEMPORAL_DATA_CONVERTER

    event = HistoryEvent(event_type=live.STARTED)
    envelope = getattr(event.workflow_execution_started_event_attributes, carrier)
    if carrier == "search_attributes":
        destination = envelope.indexed_fields
        error = "Unexpected search attributes"
    else:
        destination = envelope.fields
        error = "Unexpected application header or memo"
    if wire_type == "durable_dto":
        payload, = TEMPORAL_DATA_CONVERTER.payload_converter.to_payloads(
            [WorkflowInput(str(uuid4()))],
        )
        destination["custom-routing"].CopyFrom(payload)
    else:
        destination["BuildIds"].CopyFrom(sdk_build_ids)

    with pytest.raises(AssertionError, match=error):
        live.inspect_protobuf(event)


def test_describe_checks_build_ids_and_rejects_custom_search_attributes(sdk_build_ids):
    from temporalio.api.workflowservice.v1 import DescribeWorkflowExecutionResponse

    from services.integration_tests import test_durable_temporal_server as live

    response = DescribeWorkflowExecutionResponse()
    attributes = response.workflow_execution_info.search_attributes.indexed_fields
    attributes["BuildIds"].CopyFrom(sdk_build_ids)
    assert live.inspect_protobuf(response) == 1
    attributes["custom-routing"].CopyFrom(sdk_build_ids)
    with pytest.raises(AssertionError, match="Unexpected search attributes"):
        live.inspect_protobuf(response)


@pytest.mark.parametrize("field", ["raw", "metadata", "escaped"])
def test_describe_scans_private_sentinels_inside_build_ids(field, sdk_build_ids):
    from temporalio.api.workflowservice.v1 import DescribeWorkflowExecutionResponse

    from services.integration_tests import test_durable_temporal_server as live

    response = DescribeWorkflowExecutionResponse()
    payload = response.workflow_execution_info.search_attributes.indexed_fields["BuildIds"]
    payload.CopyFrom(sdk_build_ids)
    sentinel = fixture.OBJECTIVE_SENTINEL
    if field == "raw":
        payload.data = json.dumps([sentinel]).encode()
    elif field == "metadata":
        payload.metadata["private"] = sentinel.encode()
    else:
        payload.data = ('["' + "".join(f"\\u{ord(char):04x}" for char in sentinel) + '"]').encode()
        assert sentinel.encode() not in payload.data
    with pytest.raises(AssertionError, match="private sentinel"):
        live.inspect_protobuf(response)


@pytest.mark.parametrize("data", ['"unversioned"', "[1]", json.dumps(["x" * 256])])
def test_describe_rejects_malformed_or_unbounded_build_ids(data, sdk_build_ids):
    from temporalio.api.workflowservice.v1 import DescribeWorkflowExecutionResponse

    from services.integration_tests import test_durable_temporal_server as live

    response = DescribeWorkflowExecutionResponse()
    payload = response.workflow_execution_info.search_attributes.indexed_fields["BuildIds"]
    payload.CopyFrom(sdk_build_ids)
    payload.data = data.encode()
    with pytest.raises(AssertionError, match="BuildIds"):
        live.inspect_protobuf(response)


def test_privacy_walk_checks_activity_failure_cancellation_and_heartbeat(sdk_build_ids):
    from temporalio.api.enums.v1 import EventType
    from temporalio.api.failure.v1 import Failure
    from temporalio.api.history.v1 import History, HistoryEvent
    from temporalio.api.workflowservice.v1 import DescribeWorkflowExecutionResponse
    from temporalio.exceptions import ApplicationError

    from services.integration_tests import test_durable_temporal_server as live
    from services.worker.durable_contracts import InspectRequest, InspectResult, InspectStatus
    from services.worker.temporal_transport import TEMPORAL_DATA_CONVERTER

    converter = TEMPORAL_DATA_CONVERTER.payload_converter
    history = History(events=[
        HistoryEvent(event_type=live.ACTIVITY),
        HistoryEvent(event_type=EventType.EVENT_TYPE_ACTIVITY_TASK_COMPLETED),
        HistoryEvent(event_type=EventType.EVENT_TYPE_ACTIVITY_TASK_FAILED),
        HistoryEvent(event_type=EventType.EVENT_TYPE_WORKFLOW_EXECUTION_CANCELED),
    ])
    scheduled, completed, failed, canceled = history.events
    scheduled.activity_task_scheduled_event_attributes.input.payloads.extend(
        converter.to_payloads([InspectRequest(str(uuid4()), str(uuid4()))]),
    )
    completed.activity_task_completed_event_attributes.result.payloads.extend(
        converter.to_payloads([InspectResult(InspectStatus.WAITING, 1)]),
    )
    failure = Failure()
    TEMPORAL_DATA_CONVERTER.failure_converter.to_failure(
        ApplicationError(fixture.OBJECTIVE_SENTINEL, non_retryable=True), converter, failure,
    )
    live.assert_sanitized_application_failure(failure)
    failed.activity_task_failed_event_attributes.failure.CopyFrom(failure)
    canceled.workflow_execution_canceled_event_attributes.SetInParent()
    assert live.inspect_protobuf(history) == 2

    response = DescribeWorkflowExecutionResponse()
    pending = response.pending_activities.add()
    pending.last_heartbeat_time.seconds = 1
    pending.heartbeat_details.SetInParent()
    assert live.inspect_protobuf(response) == 0
    leaked = pending.heartbeat_details.payloads.add()
    leaked.CopyFrom(sdk_build_ids)
    with pytest.raises(ValueError, match="Invalid durable payload"):
        live.inspect_protobuf(response)
    leaked.data = fixture.OBJECTIVE_SENTINEL.encode()
    with pytest.raises(AssertionError, match="private sentinel"):
        live.inspect_protobuf(response)


def test_supervisor_retains_private_root_if_controller_group_cannot_be_attested(
    private_root, monkeypatch,
):
    actions = []

    def prepare(repo, root):
        assert root == private_root
        return root, {}

    def failed_group(group, root, source, env):
        assert root == source == private_root
        fixture.new_private_file(root / f"{group}.shutdown.pending", "")
        actions.append("group unconfirmed")
        raise fixture.PreflightError("Synthetic controller group lost")

    monkeypatch.setattr(fixture.tempfile, "mkdtemp", lambda **_: str(private_root))
    monkeypatch.setattr(fixture, "_private_source", prepare)
    monkeypatch.setattr(fixture, "_run_postgres", lambda *args: {})
    monkeypatch.setattr(fixture, "_run_test_group", failed_group)
    monkeypatch.setattr(fixture.OwnedProcesses, "close", lambda _: actions.append("servers closed"))
    with pytest.raises(fixture.PreflightError, match="termination remains unconfirmed"):
        fixture.run_authorized("postgres")
    assert actions == ["group unconfirmed", "servers closed"]
    assert private_root.is_dir()
    assert (private_root / "postgres-schema.shutdown.pending").is_file()


def test_postgres_bundle_refuses_utility_symlink(tmp_path, monkeypatch):
    pg_bin = tmp_path / "bin"
    pg_bin.mkdir()
    unrelated = tmp_path / "unrelated"
    fixture.new_private_file(unrelated, "")
    unrelated.chmod(0o700)
    (pg_bin / "initdb").symlink_to(unrelated)
    monkeypatch.setattr(fixture, "PG_BIN", pg_bin)
    with pytest.raises(fixture.PreflightError, match="unsafe"):
        fixture.preflight("postgres")


@pytest.mark.parametrize("name,wrong", [
    ("--temporal-binary", "/tmp/foreign-temporal"),
    ("--temporal-sha256", "0" * 64),
    ("--postgres-bin", "/tmp/foreign-bin"),
])
def test_cli_rejects_arbitrary_pins_before_preflight(name, wrong, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail("Unapproved executable passed into preflight")

    monkeypatch.setattr(fixture, "preflight", forbidden)
    monkeypatch.setattr(sys, "argv", ["fixture", "plan", "--tier", "all", name, wrong])
    assert fixture.main() == 2
    assert "reviewed bundle" in capsys.readouterr().err
