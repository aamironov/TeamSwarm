import asyncio
from uuid import uuid4

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from services.api.app import runtime
from services.api.app.config import Settings
from services.api.app.db import init_db
from services.api.app.models import (
    QueueItemRecord,
    RunIdempotencyRecord,
    RunRecord,
    TaskRecord,
    TemporalRunRecord,
    UsageRecord,
    WorkflowRevisionRecord,
)
from services.api.app.providers import ModelProvider, ProviderResult
from services.api.app.runtime import RunService
from services.api.app.schemas import RunCreate
from services.api.tests.test_durable_schema import _disposable_postgres_url, _engine
from services.api.tests.test_runtime import UnchangedVersionControl
from services.worker.durable_contracts import StartPhase, workflow_id_for


@pytest.fixture(params=["sqlite", "postgresql"])
async def admission_db(request, monkeypatch, tmp_path):
    admin = schema = None
    if request.param == "sqlite":
        url = f"sqlite+aiosqlite:///{tmp_path / 'admission.sqlite'}"
    else:
        url = _disposable_postgres_url()
        admin = create_async_engine(url)
        schema = f"dur04_{uuid4().hex}"
        async with admin.begin() as connection:
            await connection.execute(text(f"CREATE SCHEMA {schema}"))
    engine = _engine(url, schema)
    try:
        await init_db(database_engine=engine)
        settings = Settings(
            _env_file=None, provider_mode="mock", workflow_backend="temporal",
            project_context_roots=str(tmp_path),
        )
        factory = async_sessionmaker(engine, expire_on_commit=False)
        monkeypatch.setattr(runtime, "get_settings", lambda: settings)
        monkeypatch.setattr(runtime, "SessionLocal", factory)
        yield factory, settings
    finally:
        await engine.dispose()
        if admin is not None:
            try:
                async with admin.begin() as connection:
                    await connection.execute(text(f"DROP SCHEMA {schema} CASCADE"))
            finally:
                await admin.dispose()


class CountingPlanner(ModelProvider):
    def __init__(self, expected_simultaneous=1):
        self.calls = 0
        self.expected = expected_simultaneous
        self.ready = asyncio.Event()
        self.release = asyncio.Event()
        if expected_simultaneous == 1:
            self.release.set()

    async def generate(self, prompt, model):
        self.calls += 1
        if self.calls == self.expected:
            self.ready.set()
        await asyncio.wait_for(self.release.wait(), 5)
        return ProviderResult(
            '{"tasks":[{"id":"task-1","objective":"Synthetic task",'
            '"expected_output":"Synthetic result"}]}',
            1, 1, "internally_metered",
        )


@pytest.mark.asyncio
async def test_accepted_key_skips_skills_and_model_and_retains_route(admission_db, monkeypatch):
    factory, settings = admission_db
    planner = CountingPlanner()
    service = RunService(planner, True, UnchangedVersionControl())
    objective = RunCreate(
        objective="Synthetic admission", planner_backend="provider-agent", idempotency_key="key",
    )
    try:
        original_route = settings.temporal_route
        first = await service.create(objective)
        assert not service._jobs

        def unexpected_skills(*args, **kwargs):
            pytest.fail("Accepted replay accessed the skill catalog")

        monkeypatch.setattr(runtime, "SkillCatalog", unexpected_skills)
        settings.workflow_backend = "local"
        settings.temporal_task_queue = "another-queue"
        second = await service.create(objective.model_copy(update={"objective": "Other objective"}))
        assert second.id == first.id
        assert second.objective == first.objective
        assert planner.calls == 1

        async with factory() as session:
            row = await session.get(TemporalRunRecord, first.id)
            assert row.route_fingerprint == original_route.fingerprint
            assert row.workflow_id == workflow_id_for(first.id)
            assert row.start_phase == StartPhase.PENDING
            assert row.dispatch_due_at is not None
            assert row.desired_generation == row.observed_generation == 0
    finally:
        await service.aclose()


@pytest.mark.asyncio
async def test_concurrent_first_planners_commit_only_the_winner(admission_db):
    factory, _ = admission_db
    planner = CountingPlanner(expected_simultaneous=2)
    first = RunService(planner, False, UnchangedVersionControl())
    second = RunService(planner, False, UnchangedVersionControl())
    requests = [
        RunCreate(
            objective=f"Synthetic contender {index}", planner_backend="provider-agent",
            idempotency_key="shared-key",
        )
        for index in range(2)
    ]
    jobs = [asyncio.create_task(service.create(request)) for service, request in zip(
        (first, second), requests, strict=True,
    )]
    try:
        await asyncio.wait_for(planner.ready.wait(), 5)
        # A separate scheduler transaction can complete while both model calls wait.
        async def read_under_gate():
            async with factory() as session:
                await runtime.transaction_gate(session)
                assert await session.scalar(select(func.count()).select_from(RunRecord)) == 0

        await asyncio.wait_for(read_under_gate(), 3)
        planner.release.set()
        accepted = await asyncio.gather(*jobs)
        assert planner.calls == 2
        assert accepted[0].id == accepted[1].id
        assert accepted[0].objective == accepted[1].objective
        async with factory() as session:
            for table in (
                RunRecord, RunIdempotencyRecord, TemporalRunRecord, TaskRecord,
                QueueItemRecord, WorkflowRevisionRecord, UsageRecord,
            ):
                assert await session.scalar(select(func.count()).select_from(table)) == 1
            key = await session.get(RunIdempotencyRecord, "shared-key")
            assert key.run_id == accepted[0].id
    finally:
        for job in jobs:
            job.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)
        await first.aclose()
        await second.aclose()


@pytest.mark.asyncio
async def test_non_key_integrity_error_rolls_back_entire_admission(admission_db, monkeypatch):
    factory, _ = admission_db
    service = RunService(CountingPlanner(), False, UnchangedVersionControl())
    original_register = runtime.register_run

    def invalid_registration(session, run_id, route):
        row = original_register(session, run_id, route)
        row.workflow_id = None
        return row

    monkeypatch.setattr(runtime, "register_run", invalid_registration)
    try:
        with pytest.raises(IntegrityError):
            await service.create(RunCreate(objective="Synthetic", idempotency_key="not-accepted"))
        async with factory() as session:
            for table in RunRecord, RunIdempotencyRecord, TemporalRunRecord, TaskRecord:
                assert await session.scalar(select(func.count()).select_from(table)) == 0
    finally:
        await service.aclose()
