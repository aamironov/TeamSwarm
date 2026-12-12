import json
import subprocess
import sys
from dataclasses import asdict, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import pytest
from pydantic import ValidationError

from scripts.verify_local import copy_private_source, isolated_test_environment
from services.api.app.config import Settings, get_settings
from services.worker.durable_contracts import (
    MAX_GENERATION,
    ActivityAuthority,
    AdvanceRequest,
    AdvanceResult,
    AdvanceStatus,
    AdvanceTarget,
    InspectRequest,
    InspectResult,
    InspectStatus,
    StartProof,
    TargetKind,
    TemporalRoute,
    TimeoutClass,
    WorkflowInput,
    bounded_int,
    canonical_uuid,
    signal_request_id,
    task_timeout_class,
    workflow_id_for,
)


def test_defaults_and_current_directory_dotenv(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TEAMSWARM_WORKFLOW_BACKEND", raising=False)
    monkeypatch.delenv("TEAMSWARM_TEMPORAL_ADDRESS", raising=False)
    monkeypatch.delenv("TEMPORAL_ADDRESS", raising=False)
    get_settings.cache_clear()
    try:
        settings = Settings()
        assert settings.workflow_backend == "local"
        assert settings.temporal_route == TemporalRoute("localhost:7233", "default", "teamswarm")
        assert settings.temporal_dispatch_poll_seconds == settings.temporal_rpc_timeout_seconds == 1
        assert settings.temporal_relay_lease_seconds == 3
        assert settings.temporal_relay_concurrency == 4
        assert settings.temporal_reconcile_seconds == 30
        assert get_settings() == settings

        (tmp_path / ".env").write_text("TEAMSWARM_WORKFLOW_BACKEND=temporal\n")
        assert Settings().workflow_backend == "temporal"
        assert Settings(_env_file=None).workflow_backend == "local"
        get_settings.cache_clear()
        assert get_settings().workflow_backend == "temporal"
    finally:
        get_settings.cache_clear()


def test_canonical_address_environment_alias_and_route_fingerprint(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TEAMSWARM_TEMPORAL_ADDRESS", raising=False)
    monkeypatch.setenv("TEMPORAL_ADDRESS", "legacy.test:7233")
    assert Settings().temporal_address == "legacy.test:7233"
    monkeypatch.setenv("TEAMSWARM_TEMPORAL_ADDRESS", "Temporal.TEST.:07234")
    settings = Settings()
    assert settings.temporal_address == "temporal.test:7234"
    assert Settings(temporal_address="[2001:DB8::1]:7233").temporal_address == "[2001:db8::1]:7233"
    assert settings.temporal_route.fingerprint == TemporalRoute(
        "temporal.test:7234", "default", "teamswarm"
    ).fingerprint
    assert settings.temporal_route.fingerprint != replace(
        settings.temporal_route, task_queue="other"
    ).fingerprint

    env_file = tmp_path / "synthetic.env"
    env_file.write_text("TEAMSWARM_TEMPORAL_ADDRESS=dotenv.test:7233\n")
    monkeypatch.delenv("TEAMSWARM_TEMPORAL_ADDRESS")
    assert Settings(_env_file=env_file).temporal_address == "dotenv.test:7233"


@pytest.mark.parametrize(
    "values",
    [
        {"workflow_backend": "unknown"},
        {"temporal_address": "https://host.test:7233"},
        {"temporal_address": "name:token@host.test:7233"},
        {"temporal_address": "host.test:65536"},
        {"temporal_address": "host.test:0"},
        {"temporal_address": "host..test:7233"},
        {"temporal_address": "[1234::1%en0]:7233"},
        {"temporal_namespace": ""},
        {"temporal_namespace": "bad name"},
        {"temporal_task_queue": "x" * 129},
        {"temporal_dispatch_poll_seconds": 2.01},
        {"temporal_rpc_timeout_seconds": float("nan")},
        {"temporal_relay_lease_seconds": 1},
        {"temporal_relay_concurrency": 0},
        {"temporal_reconcile_seconds": 31},
        {"workflow_backend": "temporal", "max_task_attempts": 0},
        {"workflow_backend": "temporal", "task_lease_seconds": 0},
        {"workflow_backend": "temporal", "max_tool_calls_per_task": 1000},
    ],
)
def test_invalid_temporal_settings(values):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **values)


def test_timeout_envelope_keeps_outer_attempts_separate_from_inner_steps():
    assert task_timeout_class(2, 8, 45, 120) is TimeoutClass.TASK_1H
    assert task_timeout_class(1, 2, 1_000, 150) is TimeoutClass.TASK_1H
    assert task_timeout_class(1, 2, 1_000, 151) is TimeoutClass.TASK_2H
    assert task_timeout_class(1, 0, 86_100, 1) is TimeoutClass.TASK_24H
    with pytest.raises(ValueError, match="exceeds 24 hours"):
        task_timeout_class(1, 0, 86_101, 1)
    with pytest.raises(ValueError):
        task_timeout_class(3, 8, 45, 120)
    settings = Settings(_env_file=None, workflow_backend="local", max_tool_calls_per_task=1000)
    assert settings.workflow_backend == "local"


def test_start_proof_clock_and_fixed_horizon():
    first = datetime(2026, 1, 1, tzinfo=UTC)
    namespace = str(uuid4())
    proof = StartProof(namespace, 90_000, first)
    assert proof.deadline == first + timedelta(minutes=5)
    assert proof.permits_absence_retry(
        now=proof.deadline - timedelta(microseconds=1),
        namespace_uuid=namespace,
        retention_seconds=90_000,
    )
    for now, candidate, retention in (
        (proof.deadline, namespace, 172_800),
        (first - timedelta(seconds=31), namespace, 90_000),
        (first, str(uuid4()), 90_000),
        (first, namespace, 89_999),
    ):
        assert not proof.permits_absence_retry(
            now=now, namespace_uuid=candidate, retention_seconds=retention
        )
    with pytest.raises(ValueError):
        StartProof(namespace, 86_399, first)
    with pytest.raises(ValueError):
        StartProof(namespace, 90_000, first.replace(tzinfo=None))


@pytest.mark.asyncio
async def test_wire_shapes_round_trip_through_installed_sdk():
    from temporalio.converter import DataConverter

    run_uuid, chain_uuid, queue_uuid, future_uuid = (str(uuid4()) for _ in range(4))
    task = AdvanceTarget(TargetKind.TASK, queue_uuid, 2, TimeoutClass.TASK_1H)
    finalizer = AdvanceTarget(TargetKind.ROLLBACK, future_uuid, 2, TimeoutClass.FINALIZER_5M)
    values = [
        WorkflowInput(run_uuid),
        InspectRequest(run_uuid, chain_uuid),
        InspectResult(InspectStatus.READY, 12, (task,)),
        InspectResult(InspectStatus.READY, MAX_GENERATION, (finalizer,)),
        InspectResult(InspectStatus.APPROVAL, 12),
        AdvanceRequest(run_uuid, chain_uuid, task.kind, task.target_uuid, task.revision),
        AdvanceResult(AdvanceStatus.REUSED),
    ]
    types = [type(value) for value in values]
    payloads = await DataConverter.default.encode(values)
    assert await DataConverter.default.decode(payloads, types) == values
    for payload, value in zip(payloads, values, strict=True):
        assert payload.metadata["encoding"] == b"json/plain"
        assert len(payload.data) < 350
        assert set(json.loads(payload.data)) == set(asdict(value))
    assert workflow_id_for(run_uuid) == f"teamswarm-run-{run_uuid}"
    assert signal_request_id(run_uuid, 1) == signal_request_id(run_uuid, 1)
    assert signal_request_id(run_uuid, 1) != signal_request_id(run_uuid, 2)
    canonical_uuid(signal_request_id(run_uuid, 1))


def test_invalid_wire_values_are_rejected():
    run_uuid, target_uuid = (str(uuid4()) for _ in range(2))
    task = AdvanceTarget(TargetKind.TASK, target_uuid, 1, TimeoutClass.TASK_1H)
    finalizer = AdvanceTarget(TargetKind.SNAPSHOT, run_uuid, 1, TimeoutClass.FINALIZER_5M)
    for constructor in (
        lambda: WorkflowInput("0" * 36),
        lambda: WorkflowInput(run_uuid, version=True),
        lambda: WorkflowInput(run_uuid, version=2),
        lambda: InspectRequest(run_uuid, "private source text"),
        lambda: InspectResult(InspectStatus.WAITING, 0, (task,)),
        lambda: InspectResult(InspectStatus.WAITING, MAX_GENERATION + 1),
        lambda: InspectResult(InspectStatus.READY, 0, (task, task)),
        lambda: InspectResult(InspectStatus.READY, 0, (task, finalizer)),
        lambda: InspectResult(InspectStatus.READY, 0, (task, task, task, task)),
        lambda: AdvanceTarget(TargetKind.TASK, target_uuid, 1, TimeoutClass.FINALIZER_5M),
        lambda: AdvanceTarget(TargetKind.SNAPSHOT, target_uuid, 1, TimeoutClass.TASK_1H),
        lambda: AdvanceRequest(run_uuid, target_uuid, TargetKind.ROLLBACK, run_uuid, 0),
        lambda: AdvanceResult("raw failure detail"),
        lambda: bounded_int(True, 0, MAX_GENERATION),
        lambda: signal_request_id(run_uuid, 0),
    ):
        with pytest.raises(ValueError):
            constructor()


def test_contract_import_stays_pure():
    snippet = """
import sys
sys.path.insert(0, sys.argv[1])
from services.worker import durable_contracts
assert 'temporalio' not in sys.modules
assert 'pydantic' not in sys.modules
assert 'sqlalchemy' not in sys.modules
assert 'services.api.app.config' not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-I", "-c", snippet, str(Path.cwd())], check=True, timeout=10
    )


def test_activity_authority_requires_verified_first_chain():
    route = TemporalRoute("localhost:7233", "default", "teamswarm")
    run_uuid, first_uuid, continued_uuid, delivery_uuid = (str(uuid4()) for _ in range(4))
    authority = ActivityAuthority(
        route, route.namespace, route.task_queue, workflow_id_for(run_uuid),
        continued_uuid, delivery_uuid,
    )
    assert authority.matches_run(run_uuid)
    assert not authority.proves_first_chain(continued_uuid)
    assert not authority.proves_first_chain(first_uuid)
    proven = replace(authority, verified_first_execution_uuid=first_uuid)
    assert proven.proves_first_chain(first_uuid)
    assert not proven.proves_first_chain(continued_uuid)
    initial = replace(proven, execution_run_uuid=first_uuid)
    assert initial.proves_first_chain(first_uuid)
    with pytest.raises(ValueError, match="activity route"):
        replace(authority, workflow_namespace="other")


def test_private_verification_copy_and_environment(tmp_path, monkeypatch):
    synthetic = tmp_path / "synthetic"
    (synthetic / "services").mkdir(parents=True)
    (synthetic / "services" / "kept.py").write_text("# included\n")
    (synthetic / "services" / ".env").write_text("PRIVATE=fixture\n")
    (synthetic / ".env").write_text("PRIVATE=fixture\n")
    (synthetic / "teamswarm.db-journal").touch()
    (synthetic / "services" / "__pycache__").mkdir()
    (synthetic / "services" / "__pycache__" / "no.py").touch()
    (synthetic / "services" / "linked.py").symlink_to(synthetic / ".env")

    copy = tmp_path / "copy"
    copy_private_source(synthetic, copy)
    assert sorted(path.relative_to(copy).as_posix() for path in copy.rglob("*")) == [
        "services",
        "services/kept.py",
    ]

    excluded = {"TEAMSWARM_TEST_POSTGRES_URL", "OPENAI_API_KEY", "TEMPORAL_ADDRESS"}
    for setting in excluded:
        monkeypatch.setenv(setting, "synthetic-inherited-setting")
    state = tmp_path / "state"
    environment = isolated_test_environment(copy, state)
    assert excluded.isdisjoint(environment)
    assert environment["TEAMSWARM_PROVIDER_MODE"] == "mock"
    assert environment["TEAMSWARM_WORKFLOW_BACKEND"] == "local"
    assert Path(environment["TEAMSWARM_PROJECT_CONTEXT_ROOTS"]).is_relative_to(state)
    assert environment["TEAMSWARM_DATABASE_URL"] == (
        f"sqlite+aiosqlite:///{state / 'application.sqlite'}"
    )


def test_offline_temporal_connect_and_download_tripwires():
    snippet = """
import asyncio
import socket
from scripts.verify_local import install_offline_tripwires
from temporalio.client import Client
from temporalio.testing import WorkflowEnvironment
install_offline_tripwires()

async def check():
    for call in (lambda: Client.connect('invalid.test:7233'),
                 WorkflowEnvironment.start_local, WorkflowEnvironment.start_time_skipping):
        try:
            await call()
        except RuntimeError as exc:
            assert 'Offline verification' in str(exc)
        else:
            raise AssertionError('Temporal service guard did not fire')

asyncio.run(check())
with socket.socket() as connection:
    try:
        connection.connect(('127.0.0.1', 9))
    except RuntimeError as exc:
        assert 'Offline verification' in str(exc)
    else:
        raise AssertionError('Socket tripwire did not fire')
"""
    subprocess.run([sys.executable, "-c", snippet], check=True, timeout=10)
