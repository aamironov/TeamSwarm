import asyncio
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta

import pytest
import pytest_asyncio
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from services.api.app import runtime
from services.api.app.config import Settings
from services.api.app.db import Base
from services.api.app.models import (
    ArtifactRecord,
    QueueItemRecord,
    RunRecord,
    TaskRecord,
    UsageRecord,
)
from services.api.app.providers import MockProvider, ModelProvider, ProviderResult
from services.api.app.queue_scheduler import CompletionNotifier
from services.api.app.runtime import RunService
from services.api.app.schemas import RunCreate, SubtaskInput
from services.api.tests.test_runtime import UnchangedVersionControl


@pytest_asyncio.fixture
async def scheduler(monkeypatch, tmp_path):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/queue.db")
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(runtime, "SessionLocal", factory)
    settings = Settings(
        _env_file=None,
        provider_mode="mock",
        project_context_roots=str(tmp_path),
        response_cache_enabled=False,
    )
    monkeypatch.setattr(runtime, "get_settings", lambda: settings)
    service = RunService(MockProvider(), False, UnchangedVersionControl())
    yield service, factory, settings
    await engine.dispose()


@pytest.mark.asyncio
async def test_generation_notifications_before_wait_are_not_lost():
    notifier = CompletionNotifier()
    generation = notifier.generation
    await notifier.notify()
    await asyncio.wait_for(notifier.wait(generation, 10), 0.1)
    await notifier.wait(notifier.generation, 0.001)


@pytest.mark.asyncio
async def test_sql_ready_beyond_deep_blocked_prefix(scheduler):
    service, factory, settings = scheduler
    async with factory() as session:
        session.add(RunRecord(id="r", objective="x", token_limit=10000, cost_limit_usd=10))
        for i in range(300):
            session.add(
                TaskRecord(
                    id=f"t{i}",
                    run_id="r",
                    objective="x",
                    model_profile="cheap",
                    dependencies=["missing"] if i < 299 else [],
                )
            )
            session.add(
                QueueItemRecord(id=f"q{i:04}", run_id="r", task_id=f"t{i}", priority=300 - i)
            )
        await session.commit()
    claim = await service._claim_next("worker", "r")
    assert claim.task_id == "t299"
    assert claim.attempt == 1


@pytest.mark.asyncio
async def test_expired_attempt_cannot_heartbeat_settle_or_publish(scheduler):
    service, factory, _ = scheduler
    created = await service.create(RunCreate(objective="synthetic"))
    claim = await service._claim_next("same-worker", created.id)
    async with factory() as session:
        item = await session.get(QueueItemRecord, claim.queue_item_id)
        item.lease_expires_at = datetime.now(UTC) - timedelta(seconds=1)
        await session.commit()
    replacement = await service._claim_next("same-worker", created.id)
    assert replacement.attempt == claim.attempt + 1
    assert not await service._heartbeat_claim(claim, "same-worker")
    await service._settle_claim(claim, "same-worker")
    token = runtime._claim_context.set((claim, "same-worker"))
    try:
        with pytest.raises(runtime.LostLease):
            await service._execute_task(claim.run_id, claim.task_id)
    finally:
        runtime._claim_context.reset(token)
    async with factory() as session:
        item = await session.get(QueueItemRecord, claim.queue_item_id)
        assert item.status == "claimed" and item.attempts == 2
        assert await session.scalar(select(func.count()).select_from(UsageRecord)) == 0
        assert await session.scalar(select(func.count()).select_from(ArtifactRecord)) == 0


class PausedProvider(ModelProvider):
    def __init__(self):
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.cancelled = False

    async def generate(self, prompt, model):
        self.started.set()
        try:
            await self.release.wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        return ProviderResult("synthetic", 1, 1, "internally_metered")


@pytest.mark.asyncio
async def test_single_delayed_task_does_not_poll_claims_while_provider_runs(scheduler, monkeypatch):
    service, _, settings = scheduler
    settings.max_concurrent_tasks = 4
    provider = service.provider = PausedProvider()
    created = await service.create(RunCreate(objective="synthetic"))
    original_claim = service._claim_next
    claims = []

    async def record_claim(worker_id, run_id):
        claims.append(worker_id)
        return await original_claim(worker_id, run_id)

    monkeypatch.setattr(service, "_claim_next", record_claim)
    job = asyncio.create_task(service.execute(created.id))
    try:
        await asyncio.wait_for(provider.started.wait(), 2)
        # Span several initial idle fallback intervals while the only task is held.
        await asyncio.sleep(.2)
        assert len(claims) == 1
    finally:
        provider.release.set()
        await asyncio.wait_for(job, 3)
    assert len(set(claims)) == 1
    assert (await service.get(created.id)).status == "succeeded"


@pytest.mark.asyncio
async def test_cancellation_during_pool_preparation_clears_job(scheduler, monkeypatch):
    service, _, _ = scheduler
    entered = asyncio.Event()

    class PausedSession:
        async def scalar(self, statement):
            entered.set()
            await asyncio.Future()

    @asynccontextmanager
    async def paused_session():
        yield PausedSession()

    monkeypatch.setattr(runtime, "SessionLocal", paused_session)
    job = service._jobs["preparing"] = asyncio.create_task(service.execute("preparing"))
    await asyncio.wait_for(entered.wait(), 1)
    job.cancel()
    with pytest.raises(asyncio.CancelledError):
        await job
    assert "preparing" not in service._jobs


@pytest.mark.asyncio
async def test_initially_serial_graph_still_fans_out_to_parallel_workers(scheduler):
    service, _, settings = scheduler
    settings.max_concurrent_tasks = 4
    settings.max_concurrent_tasks_per_profile = 2
    both_children_started = asyncio.Event()

    class FanoutProvider(ModelProvider):
        calls = 0
        active_children = 0

        async def generate(self, prompt, model):
            self.calls += 1
            if self.calls in (2, 3):
                self.active_children += 1
                if self.active_children == 2:
                    both_children_started.set()
                await asyncio.wait_for(both_children_started.wait(), 2)
            return ProviderResult("synthetic", 1, 1, "internally_metered")

    provider = service.provider = FanoutProvider()
    created = await service.create(RunCreate(objective="synthetic fanout", subtasks=[
        SubtaskInput(objective="root"),
        SubtaskInput(objective="left", depends_on=["task-1"]),
        SubtaskInput(objective="right", depends_on=["task-1"]),
    ]))
    await asyncio.wait_for(service.execute(created.id), 5)
    assert both_children_started.is_set()
    assert provider.calls == 3
    assert (await service.get(created.id)).status == "succeeded"


@pytest.mark.asyncio
async def test_cancelled_work_once_drains_child(scheduler):
    service, factory, _ = scheduler
    provider = service.provider = PausedProvider()
    created = await service.create(RunCreate(objective="synthetic"))
    worker = asyncio.create_task(service.work_once("worker", created.id))
    await asyncio.wait_for(provider.started.wait(), 2)
    worker.cancel()
    with pytest.raises(asyncio.CancelledError):
        await worker
    assert provider.cancelled
    async with factory() as session:
        assert await session.scalar(select(func.count()).select_from(UsageRecord)) == 0


@pytest.mark.asyncio
async def test_result_after_lease_loss_is_not_published(scheduler):
    service, factory, _ = scheduler
    provider = service.provider = PausedProvider()
    created = await service.create(RunCreate(objective="synthetic"))
    worker = asyncio.create_task(service.work_once("worker", created.id))
    await asyncio.wait_for(provider.started.wait(), 2)
    async with factory() as session:
        item = await session.scalar(
            select(QueueItemRecord).where(QueueItemRecord.run_id == created.id)
        )
        item.lease_expires_at = datetime.now(UTC) - timedelta(seconds=1)
        await session.commit()
    provider.release.set()
    await worker
    async with factory() as session:
        assert await session.scalar(select(func.count()).select_from(UsageRecord)) == 0
        assert await session.scalar(select(func.count()).select_from(ArtifactRecord)) == 0


@pytest.mark.asyncio
async def test_recovery_after_durable_publication_finalizes_without_reexecution(scheduler):
    service, factory, _ = scheduler
    created = await service.create(RunCreate(objective="synthetic"))
    claim = await service._claim_next("crashed", created.id)
    token = runtime._claim_context.set((claim, "crashed"))
    try:
        await service._execute_task(claim.run_id, claim.task_id)
    finally:
        runtime._claim_context.reset(token)
    async with factory() as session:
        item = await session.get(QueueItemRecord, claim.queue_item_id)
        item.lease_expires_at = datetime.now(UTC) - timedelta(seconds=1)
        await session.commit()
    # A fresh service is the normal restarted-worker path. Process claim tests
    # independently exercise the database gates with two simultaneous processes.
    restarted = RunService(MockProvider(), False, UnchangedVersionControl())
    assert await restarted._claim_next("replacement", None) is None
    assert (await restarted.get(created.id)).status == "succeeded"
    async with factory() as session:
        item = await session.get(QueueItemRecord, claim.queue_item_id)
        assert item.status == "completed" and item.attempts == 1
        assert await session.scalar(select(func.count()).select_from(UsageRecord)) == 1


@pytest.mark.asyncio
async def test_concurrent_finalizers_publish_single_revision(scheduler):
    service, factory, _ = scheduler
    created = await service.create(RunCreate(objective="synthetic"))
    claim = await service._claim_next("worker", created.id)
    token = runtime._claim_context.set((claim, "worker"))
    try:
        await service._execute_task(claim.run_id, claim.task_id)
    finally:
        runtime._claim_context.reset(token)
    other = RunService(MockProvider(), False, UnchangedVersionControl())
    await asyncio.gather(service._finalize_run(created.id), other._finalize_run(created.id))
    trace = await service.trace(created.id)
    assert (await service.get(created.id)).status == "succeeded"
    assert sum(event.kind == "run_succeeded" for event in trace.events) == 1


@pytest.mark.asyncio
async def test_recovery_batch_is_bounded_at_64(scheduler):
    service, factory, settings = scheduler
    settings.max_concurrent_tasks = 1
    async with factory() as session:
        session.add(RunRecord(id="r", objective="x", token_limit=10000, cost_limit_usd=10))
        for i in range(65):
            session.add(
                TaskRecord(
                    id=f"t{i}",
                    run_id="r",
                    objective="x",
                    model_profile="fast",
                    status="running",
                    dependencies=[],
                )
            )
            session.add(
                QueueItemRecord(
                    id=f"q{i:04}",
                    run_id="r",
                    task_id=f"t{i}",
                    status="claimed",
                    worker_id="dead",
                    attempts=1,
                    lease_expires_at=datetime.now(UTC) - timedelta(seconds=1),
                )
            )
        await session.commit()
    assert await service._claim_next("replacement", None) is None
    async with factory() as session:
        assert (
            await session.scalar(
                select(func.count())
                .select_from(QueueItemRecord)
                .where(QueueItemRecord.status == "queued")
            )
            == 64
        )


@pytest.mark.asyncio
async def test_saturated_profile_does_not_hide_other_ready_profile(scheduler):
    service, factory, settings = scheduler
    settings.max_concurrent_tasks = 4
    settings.max_concurrent_tasks_per_profile = 1
    async with factory() as session:
        session.add(RunRecord(id="r", objective="x", token_limit=10000, cost_limit_usd=10))
        session.add(
            TaskRecord(
                id="active",
                run_id="r",
                objective="x",
                model_profile="fast",
                status="running",
                dependencies=[],
            )
        )
        for i, profile in enumerate(["fast", "strong"]):
            session.add(
                TaskRecord(
                    id=f"t{i}", run_id="r", objective="x", model_profile=profile, dependencies=[]
                )
            )
            session.add(QueueItemRecord(id=f"q{i}", run_id="r", task_id=f"t{i}", priority=100 - i))
        await session.commit()
    assert (await service._claim_next("worker", "r")).task_id == "t1"


@pytest.mark.asyncio
async def test_remote_dependency_completion_observed_by_timeout_fallback(scheduler):
    service, factory, settings = scheduler
    settings.max_concurrent_tasks = 1
    provider = service.provider = PausedProvider()
    async with factory() as session:
        session.add(
            RunRecord(id="r", objective="x", status="running", token_limit=10000, cost_limit_usd=10)
        )
        session.add(
            TaskRecord(
                id="upstream",
                run_id="r",
                objective="x",
                model_profile="fast",
                status="running",
                dependencies=[],
            )
        )
        await session.commit()
    # Creating the real downstream task supplies the capability/contract records.
    created = await service.create(RunCreate(objective="synthetic dependent"))
    async with factory() as session:
        upstream = await session.get(TaskRecord, "upstream")
        # Keep capacity occupied by a different process until the simulated commit.
        upstream.run_id = created.id
        task = await session.scalar(
            select(TaskRecord).where(TaskRecord.run_id == created.id, TaskRecord.id != "upstream")
        )
        task.dependencies = ["upstream"]
        await session.commit()
    job = asyncio.create_task(service.execute(created.id))
    try:
        await asyncio.sleep(1.0)
        async with factory() as session:
            upstream = await session.get(TaskRecord, "upstream")
            upstream.status = "succeeded"
            await session.commit()
        # No local notification: use only the bounded cross-process timeout.
        await asyncio.wait_for(provider.started.wait(), 0.6)
    finally:
        job.cancel()
        await asyncio.gather(job, return_exceptions=True)


@pytest.mark.asyncio
async def test_lost_heartbeat_drains_child_without_cancelling_worker(scheduler, monkeypatch):
    service, factory, settings = scheduler
    settings.task_lease_seconds = 1
    provider = service.provider = PausedProvider()
    created = await service.create(RunCreate(objective="synthetic"))

    async def lease_lost(claim, worker_id):
        return False

    monkeypatch.setattr(service, "_heartbeat_claim", lease_lost)
    assert await service.work_once("worker", created.id)
    assert provider.cancelled
    service.provider = MockProvider()
    assert await service.work_once("worker", created.id)
    assert (await service.get(created.id)).status == "succeeded"


@pytest.mark.asyncio
async def test_cancellation_releases_global_capacity(scheduler):
    service, factory, settings = scheduler
    settings.max_concurrent_tasks = 1
    first = await service.create(RunCreate(objective="first synthetic run"))
    claim = await service._claim_next("worker", first.id)
    await service.cancel(first.id)
    assert not await service._heartbeat_claim(claim, "worker")
    second = await service.create(RunCreate(objective="second synthetic run"))
    assert await service._claim_next("replacement", second.id) is not None


@pytest.mark.asyncio
async def test_readiness_plan_groups_active_capacity_once(scheduler):
    from sqlalchemy import text

    from services.api.app.queue_scheduler import ready_sql

    _, factory, _ = scheduler
    async with factory() as session:
        rows = (
            await session.execute(
                text("EXPLAIN QUERY PLAN " + ready_sql("sqlite").text),
                {"run_id": None, "profile_limit": 2},
            )
        ).all()
    details = [row[3] for row in rows]
    assert any("MATERIALIZE capacity" in detail for detail in details)
    # Dependency probes use primary-key lookups, including for missing IDs.
    assert any("SEARCH d USING INDEX" in detail for detail in details)


@pytest.mark.asyncio
async def test_external_idle_recovers_settlement_to_finalization_crash_gap(scheduler):
    service, factory, _ = scheduler
    created = await service.create(RunCreate(objective="synthetic"))
    claim = await service._claim_next("worker", created.id)
    token = runtime._claim_context.set((claim, "worker"))
    try:
        await service._execute_task(claim.run_id, claim.task_id)
    finally:
        runtime._claim_context.reset(token)
    await service._settle_claim(claim, "worker")
    assert (await service.get(created.id)).status == "running"
    restarted = RunService(MockProvider(), False, UnchangedVersionControl())
    assert not await restarted.work_once("replacement")
    assert (await service.get(created.id)).status == "succeeded"
