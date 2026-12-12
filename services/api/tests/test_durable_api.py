from dataclasses import replace
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from sqlalchemy import event
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from temporalio.client import Client

from services.api.app import db, main, runtime
from services.api.app.chat import ChatService
from services.api.app.config import Settings
from services.api.app.durable_state import DurableState, RelayQueue
from services.api.app.models import RunRecord, TemporalRunRecord, TraceEventRecord, UsageRecord
from services.api.app.providers import MockProvider
from services.api.app.runtime import RunService
from services.api.tests.test_durable_admission import admission_db as admission_db
from services.api.tests.test_durable_finalization import finalization as finalization
from services.api.tests.test_durable_ownership import bind_run, uid
from services.worker.durable_contracts import (
    AdvanceStatus,
    CoordinatorState,
    DiagnosticCode,
    InspectRequest,
    InspectStatus,
    StartPhase,
)
from services.worker.temporal_transport import TemporalTransport


@pytest.fixture
async def diagnostic_app(admission_db, monkeypatch):
    factory, settings = admission_db
    settings.workflow_backend = Settings(_env_file=None).workflow_backend
    settings.temporal_address = "private-route.test:7233"
    settings.temporal_namespace = "private-namespace"
    settings.temporal_task_queue = "private-queue"
    engine = factory.kw["bind"]

    async def init_test_db():
        await db.init_db(database_engine=engine)

    def unexpected_sdk(*args, **kwargs):
        pytest.fail("API startup, reads, and controls must not construct a Temporal SDK client")

    monkeypatch.setattr(Client, "__init__", unexpected_sdk)
    monkeypatch.setattr(Client, "connect", unexpected_sdk)
    monkeypatch.setattr(TemporalTransport, "connect", unexpected_sdk)
    monkeypatch.setattr(main, "init_db", init_test_db)
    monkeypatch.setattr(main, "get_settings", lambda: settings)
    monkeypatch.setattr(main.db, "engine", engine)
    monkeypatch.setattr(main, "service", RunService(MockProvider(), False))
    monkeypatch.setattr(main, "chat_service", ChatService(MockProvider()))
    transport = httpx.ASGITransport(app=main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://diagnostics.test") as client:
        yield client, factory, settings


async def test_sql_only_diagnostics_for_empty_legacy_and_registered_rows(diagnostic_app):
    client, factory, settings = diagnostic_app
    assert settings.workflow_backend == "local"
    async with main.lifespan(main.app):
        assert (await client.get("/health")).json() == {"status": "ok", "provider_mode": "mock"}
        empty = await client.get("/health/ready")
        assert empty.status_code == 200
        assert empty.json() == {
            "status": "ready", "database": "available", "admission_backend": "local",
            "route_fingerprint": None,
            "temporal": {
                "registered_runs": 0, "awaiting_start": 0, "open_coordinators": 0,
                "approval_paused": 0, "wake_pending": 0, "blocked": 0, "uncertain": 0,
                "cleanup_pending": 0, "cleanup_blocked": 0,
                "oldest_awaiting_start_age_seconds": None,
            },
        }
        legacy_id = uid()
        async with factory.begin() as session:
            session.add(RunRecord(
                id=legacy_id, objective="Private legacy objective", status="succeeded",
                token_limit=100, cost_limit_usd=10,
                created_at=datetime(1920, 1, 1, tzinfo=UTC),
            ))
        assert (await client.get(f"/runs/{uid()}/execution")).status_code == 404

    settings.workflow_backend = "temporal"
    async with main.lifespan(main.app):
        prior = (await client.get(f"/runs/{legacy_id}/execution")).json()
        assert prior == {
            "run_id": legacy_id, "backend": "local", "application_status": "succeeded",
            "execution_state": "terminal", "age_seconds": 2_147_483_647,
            "queued_tasks": 0, "claimed_tasks": 0, "temporal": None,
        }
        created = await client.post("/runs", json={"objective": "Private durable objective"})
        assert created.status_code == 202
        run_id = created.json()["id"]
        assert "temporal" not in created.json()
        path = f"/runs/{run_id}/execution"
        execution = await client.get(path)
        assert execution.status_code == 200
        content = execution.json()
        assert content["backend"] == "temporal" and content["application_status"] == "pending"
        assert content["execution_state"] == "awaiting_dispatch" and content["queued_tasks"] == 1
        info = content["temporal"]
        assert info == {
            "route_fingerprint": settings.temporal_route.fingerprint,
            "start_phase": "pending", "coordinator_state": "unknown", "cleanup_phase": "none",
            "diagnostic_code": None, "uncertainty_code": None, "diagnostic_age_seconds": None,
            "cleanup_diagnostic_code": None, "cleanup_diagnostic_age_seconds": None,
            "uncertainty_age_seconds": None, "start_age_seconds": None, "desired_generation": 0,
            "delivered_generation": 0, "observed_generation": 0, "relay_retries": 0,
            "live_owners": 0, "pending_rollbacks": 0,
        }
        ready = (await client.get("/health/ready")).json()
        assert ready["admission_backend"] == "temporal"
        assert ready["route_fingerprint"] == settings.temporal_route.fingerprint
        assert ready["temporal"]["awaiting_start"] == ready["temporal"]["registered_runs"] == 1
        assert ready["temporal"]["oldest_awaiting_start_age_seconds"] >= 0
        private_values = (
            "private-route", "private-namespace", "private-queue", "Private durable objective",
        )
        for secret in private_values:
            assert secret not in execution.text and secret not in str(ready)
        for suffix in ("trace", "trace/summary"):
            timeline = (await client.get(f"/runs/{run_id}/{suffix}")).json()
            assert sum(e["kind"] == "durable_dispatch_pending" for e in timeline["events"]) == 1

        await bind_run(factory, settings, run_id)
        assert (await client.get(path)).json()["execution_state"] == "active"
        async with factory.begin() as session:
            run = await session.get(RunRecord, run_id)
            run.status = "waiting_approval"
        assert (await client.get(path)).json()["execution_state"] == "approval_paused"
        response = await client.post(f"/runs/{run_id}/cancel")
        assert response.json()["status"] == "cancelled"
        ready = (await client.get("/health/ready")).json()
        assert ready["temporal"]["wake_pending"] == ready["temporal"]["open_coordinators"] == 1
        settings.workflow_backend = "local"
        assert (await client.get(path)).json()["backend"] == "temporal"
    assert main.service._closed and main.chat_service._closed


async def test_blocked_and_uncertain_diagnostics_keep_application_outcome(diagnostic_app):
    client, factory, settings = diagnostic_app
    settings.workflow_backend = "temporal"
    async with main.lifespan(main.app):
        created = await client.post("/runs", json={"objective": "Synthetic blocked run"})
        run_id = created.json()["id"]
        async with factory.begin() as session:
            row = await session.get(TemporalRunRecord, run_id)
            row.start_phase = StartPhase.BLOCKED
            row.diagnostic_code = DiagnosticCode.START_OUTCOME_UNPROVEN
            row.diagnostic_at = datetime.now(UTC) - timedelta(seconds=45)
        path = f"/runs/{run_id}/execution"
        contents = (await client.get(path)).json()
        assert contents["application_status"] == "pending"
        assert contents["execution_state"] == "blocked"
        assert contents["temporal"]["diagnostic_code"] == "start_outcome_unproven"
        assert contents["temporal"]["diagnostic_age_seconds"] >= 45
        assert (await client.get("/health/ready")).json()["temporal"]["blocked"] == 1
        assert (await client.post(f"/runs/{run_id}/cancel")).json()["status"] == "cancelled"
        async with factory.begin() as session:
            row = await session.get(TemporalRunRecord, run_id)
            row.uncertainty_code = DiagnosticCode.TOOL_OUTCOME_UNKNOWN
            row.uncertainty_at = datetime.now(UTC)
        contents = (await client.get(path)).json()
        assert contents["application_status"] == "cancelled"
        assert contents["execution_state"] == "uncertain"
        assert contents["temporal"]["uncertainty_code"] == "tool_outcome_unknown"
        ready = (await client.get("/health/ready")).json()
        assert ready["temporal"]["blocked"] == 0 and ready["temporal"]["uncertain"] == 1


async def test_known_initial_absence_within_start_proof_is_awaiting_dispatch(diagnostic_app):
    client, factory, settings = diagnostic_app
    settings.workflow_backend = "temporal"
    async with main.lifespan(main.app):
        created = await client.post("/runs", json={"objective": "Synthetic initial absence"})
        run_id = created.json()["id"]
        state = DurableState(factory)
        reservation, = await state.reserve_relay(
            settings.temporal_route, RelayQueue.DISPATCH, limit=1, lease_seconds=30,
        )
        assert await state.begin_start(reservation, namespace_uuid=uid(), retention_seconds=86_400)
        contents = (await client.get(f"/runs/{run_id}/execution")).json()
        assert contents["temporal"]["coordinator_state"] == CoordinatorState.MISSING
        assert contents["temporal"]["start_phase"] == StartPhase.POSSIBLY_SENT
        assert contents["execution_state"] == "awaiting_dispatch"
        ready = (await client.get("/health/ready")).json()
        assert ready["temporal"]["blocked"] == 0 and ready["temporal"]["awaiting_start"] == 1


async def test_workspaces_stay_blocked_across_positive_coordinator_sweep(
    diagnostic_app, finalization, monkeypatch,
):
    client, factory, settings = diagnostic_app
    settings.workflow_backend = "temporal"
    async with main.lifespan(main.app):
        case = await finalization("standard")
        case.workspace.rmdir()
        assert (await case.inspect()).status is InspectStatus.BLOCKED
        async with factory.begin() as session:
            row = await session.get(TemporalRunRecord, case.run_id)
            row.reconcile_due_at = row.relay_expires_at = datetime.now(UTC) - timedelta(seconds=5)
        state = DurableState(factory)
        reservation, = await state.reserve_relay(
            settings.temporal_route, RelayQueue.RECONCILE, limit=1, lease_seconds=30,
        )
        assert await state.observe_coordinator(
            reservation, namespace_uuid=reservation.namespace_uuid, state=CoordinatorState.OPEN,
            first_chain_uuid=case.chain,
        )
        assert (await case.get(TemporalRunRecord)).diagnostic_code is None

        path = f"/runs/{case.run_id}"
        engine = factory.kw["bind"].sync_engine

        def reject_sql_writes(_conn, _cursor, statement, *_):
            assert not statement.lstrip().upper().startswith(("INSERT", "UPDATE", "DELETE"))

        def reject_workspace_probe(*args, **kwargs):
            pytest.fail("The SQL diagnostics attempted workspace resolution")

        async def assert_sql_block():
            with monkeypatch.context() as reads:
                reads.setattr(type(settings), "resolve_workspace", reject_workspace_probe)
                execution = await client.get(f"{path}/execution")
                ready = await client.get("/health/ready")
            assert execution.status_code == ready.status_code == 200
            info = execution.json()
            assert info["execution_state"] == "blocked" and info["application_status"] == "pending"
            assert info["temporal"]["diagnostic_code"] == "workspace_unavailable"
            assert info["temporal"]["diagnostic_age_seconds"] >= 0
            counts = ready.json()["temporal"]
            assert counts["blocked"] == 1 and counts["uncertain"] == 0
            assert str(case.workspace) not in execution.text

        event.listen(engine, "before_cursor_execute", reject_sql_writes)
        try:
            await assert_sql_block()
            for _ in range(2):
                assert (await case.inspect()).status is InspectStatus.BLOCKED
                await assert_sql_block()
            case.workspace.mkdir()
            unauthorized = replace(case.authority, verified_first_execution_uuid=uid())
            assert (await case.service.inspect_run(
                InspectRequest(case.run_id, case.chain), authority=unauthorized,
            )).status is InspectStatus.BLOCKED
            await assert_sql_block()
        finally:
            event.remove(engine, "before_cursor_execute", reject_sql_writes)

        assert (await case.inspect()).status is InspectStatus.READY
        recovered = (await client.get(f"{path}/execution")).json()
        assert recovered["execution_state"] == "active"
        assert recovered["temporal"]["diagnostic_code"] is None
        assert (await client.get("/health/ready")).json()["temporal"]["blocked"] == 0
        case.workspace.rmdir()
        assert (await case.inspect()).status is InspectStatus.BLOCKED
        await assert_sql_block()
        for suffix in ("trace", "trace/summary"):
            trace = (await client.get(f"{path}/{suffix}")).json()
            assert sum(row["kind"] == "durable_execution_blocked" for row in trace["events"]) == 1


async def test_reused_named_delivery_commits_workspace_recovery(
    diagnostic_app, finalization, monkeypatch,
):
    client, _, settings = diagnostic_app
    settings.workflow_backend = "temporal"
    async with main.lifespan(main.app):
        case = await finalization("standard")
        target, = (await case.inspect()).targets
        assert await case.advance(target) is AdvanceStatus.PROGRESSED
        usage = {row.id for row in await case.records(UsageRecord)}
        assert usage

        async def unexpected_provider(*args, **kwargs):
            pytest.fail("A published delivery must reuse its result")

        monkeypatch.setattr(MockProvider, "generate", unexpected_provider)
        case.workspace.rmdir()
        assert (await case.inspect()).status is InspectStatus.BLOCKED
        path = f"/runs/{case.run_id}/execution"
        blocked = (await client.get(path)).json()
        assert blocked["execution_state"] == "blocked"
        assert blocked["temporal"]["diagnostic_code"] == "workspace_unavailable"
        assert blocked["temporal"]["diagnostic_age_seconds"] >= 0
        assert (await client.get("/health/ready")).json()["temporal"]["blocked"] == 1
        case.workspace.mkdir()

        wrong_chain = replace(case.authority, verified_first_execution_uuid=uid())
        assert await case.advance(target, authority=wrong_chain) is AdvanceStatus.BLOCKED
        assert (await client.get(path)).json()["execution_state"] == "blocked"

        for _ in range(2):
            assert await case.advance(target) is AdvanceStatus.REUSED
            recovered = (await client.get(path)).json()
            assert recovered["execution_state"] == "active"
            assert recovered["temporal"]["diagnostic_code"] is None
            assert recovered["temporal"]["diagnostic_age_seconds"] is None
        assert (await client.get("/health/ready")).json()["temporal"]["blocked"] == 0
        assert {row.id for row in await case.records(UsageRecord)} == usage
        registration = await case.get(TemporalRunRecord)
        assert registration.diagnostic_code is registration.diagnostic_at is None
        blocks = [row.metadata_json for row in await case.records(TraceEventRecord)
                  if row.kind == "durable_execution_blocked"]
        assert blocks == [{"code": "workspace_unavailable", "unavailable_since": 0}]


async def test_approval_http_keeps_conflict_and_persists_sql_wake(diagnostic_app, finalization):
    client, _, settings = diagnostic_app
    settings.workflow_backend = "temporal"
    async with main.lifespan(main.app):
        case = await finalization("human_approval")
        await case.complete()
        await case.inspect()
        path = f"/runs/{case.run_id}"
        approval = await client.post(f"{path}/approval", json={"decision": "approve"})
        assert approval.status_code == 200 and approval.json()["status"] == "running"
        duplicate = await client.post(f"{path}/approval", json={"decision": "approve"})
        assert duplicate.status_code == 409
        after = (await client.get(f"{path}/execution")).json()
        assert after["temporal"]["desired_generation"] == 1
        assert after["temporal"]["delivered_generation"] == 0
        assert not main.service._jobs


async def test_database_unavailable_returns_fixed_503_without_altering_liveness(
    diagnostic_app, monkeypatch, tmp_path,
):
    client, _, settings = diagnostic_app
    settings.workflow_backend = "temporal"
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'schema-not-installed.db'}")
    try:
        async with main.lifespan(main.app):
            monkeypatch.setattr(runtime, "SessionLocal", async_sessionmaker(engine))
            response = await client.get("/health/ready")
            assert response.status_code == 503
            assert response.json() == {
                "status": "unavailable", "database": "unavailable", "admission_backend": "temporal",
                "route_fingerprint": settings.temporal_route.fingerprint, "temporal": None,
            }
            response = await client.get(f"/runs/{uid()}/execution")
            assert response.status_code == 503
            assert response.json() == {"detail": "Database unavailable"}
            assert (await client.get("/health")).status_code == 200
    finally:
        await engine.dispose()
