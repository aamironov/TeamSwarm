"""Real OS-process claims against a disposable SQLite DB or explicitly supplied PG DB.

The optional PostgreSQL URL must name a disposable local database: this suite
creates/drops the application tables. No PostgreSQL service is provisioned here.
"""

import asyncio
import multiprocessing
import os

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from services.api.app import runtime
from services.api.app.config import Settings
from services.api.app.db import Base
from services.api.app.models import QueueItemRecord, RunRecord, TaskRecord
from services.api.app.providers import MockProvider
from services.api.app.runtime import RunService
from services.api.app.schemas import RunCreate
from services.api.tests.test_runtime import UnchangedVersionControl


def claim_process(url, ready, start, results, limit, per_profile):
    async def run():
        engine = create_async_engine(url)
        runtime.SessionLocal = async_sessionmaker(engine, expire_on_commit=False)
        settings = Settings(
            _env_file=None,
            provider_mode="mock",
            max_concurrent_tasks=limit,
            max_concurrent_tasks_per_profile=per_profile,
        )
        runtime.get_settings = lambda: settings
        service = RunService(MockProvider(), False, UnchangedVersionControl())
        ready.put(os.getpid())
        await asyncio.to_thread(start.wait, 10)
        claim = await service._claim_next(f"process-{os.getpid()}", None)
        results.put((os.getpid(), claim.task_id if claim else None))
        await engine.dispose()

    try:
        asyncio.run(run())
    except BaseException as error:
        results.put((os.getpid(), f"ERROR:{type(error).__name__}:{error}"))
        raise


@pytest.mark.parametrize("backend", ["sqlite", "postgresql"])
@pytest.mark.parametrize("limit,per_profile,expected", [(1, 4, 1), (4, 1, 1), (4, 4, 2)])
def test_two_process_capacity_and_unique_claim(tmp_path, backend, limit, per_profile, expected):
    if backend == "postgresql":
        url = os.environ.get("TEAMSWARM_TEST_POSTGRES_URL")
        if not url:
            pytest.skip("PostgreSQL not verified: TEAMSWARM_TEST_POSTGRES_URL not supplied")
    else:
        url = f"sqlite+aiosqlite:///{tmp_path}/process.db"

    async def prepare():
        engine = create_async_engine(url)
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
        factory = async_sessionmaker(engine, expire_on_commit=False)
        async with factory() as session:
            session.add(
                RunRecord(id="r", objective="synthetic", token_limit=10000, cost_limit_usd=10)
            )
            await session.flush()
            for i in range(2):
                session.add(
                    TaskRecord(
                        id=f"t{i}",
                        run_id="r",
                        objective="synthetic",
                        model_profile="cheap",
                        dependencies=[],
                    )
                )
            await session.flush()
            for i in range(2):
                session.add(QueueItemRecord(id=f"q{i}", run_id="r", task_id=f"t{i}"))
            await session.commit()
        await engine.dispose()

    asyncio.run(prepare())
    context = multiprocessing.get_context("spawn")
    ready, results = context.Queue(), context.Queue()
    start = context.Event()
    processes = [
        context.Process(target=claim_process, args=(url, ready, start, results, limit, per_profile))
        for _ in range(2)
    ]
    try:
        for process in processes:
            process.start()
        pids = {ready.get(timeout=15) for _ in processes}
        assert len(pids) == 2
        start.set()
        outcomes = [results.get(timeout=15) for _ in processes]
        for process in processes:
            process.join(timeout=15)
            assert process.exitcode == 0
        claims = [task for _, task in outcomes if task is not None]
        assert all(not task.startswith("ERROR:") for task in claims)
        assert len(claims) == len(set(claims)) == expected

        async def verify():
            engine = create_async_engine(url)
            factory = async_sessionmaker(engine)
            async with factory() as session:
                items = list(
                    (
                        await session.scalars(
                            select(QueueItemRecord).where(QueueItemRecord.status == "claimed")
                        )
                    ).all()
                )
                assert len(items) == expected
                assert {item.worker_id for item in items} <= {f"process-{pid}" for pid in pids}
            await engine.dispose()

        asyncio.run(verify())
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)
        if backend == "postgresql":

            async def cleanup():
                engine = create_async_engine(url)
                async with engine.begin() as connection:
                    await connection.run_sync(Base.metadata.drop_all)
                await engine.dispose()

            asyncio.run(cleanup())


@pytest.mark.parametrize("backend", ["sqlite", "postgresql"])
def test_two_process_recovery_after_durable_result(tmp_path, backend):
    from datetime import UTC, datetime, timedelta

    if backend == "postgresql":
        url = os.environ.get("TEAMSWARM_TEST_POSTGRES_URL")
        if not url:
            pytest.skip("PostgreSQL not verified: TEAMSWARM_TEST_POSTGRES_URL not supplied")
    else:
        url = f"sqlite+aiosqlite:///{tmp_path}/recovery.db"

    async def prepare():
        engine = create_async_engine(url)
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
        factory = async_sessionmaker(engine, expire_on_commit=False)
        original_factory, original_settings = runtime.SessionLocal, runtime.get_settings
        runtime.SessionLocal = factory
        runtime.get_settings = lambda: Settings(_env_file=None, provider_mode="mock")
        try:
            service = RunService(MockProvider(), False, UnchangedVersionControl())
            created = await service.create(RunCreate(objective="synthetic crash recovery"))
            claim = await service._claim_next("crashed-process", created.id)
            token = runtime._claim_context.set((claim, "crashed-process"))
            try:
                await service._execute_task(claim.run_id, claim.task_id)
            finally:
                runtime._claim_context.reset(token)
            async with factory() as session:
                item = await session.get(QueueItemRecord, claim.queue_item_id)
                item.lease_expires_at = datetime.now(UTC) - timedelta(seconds=1)
                await session.commit()
            return created.id
        finally:
            runtime.SessionLocal, runtime.get_settings = original_factory, original_settings
            await engine.dispose()

    run_id = asyncio.run(prepare())
    context = multiprocessing.get_context("spawn")
    ready, results = context.Queue(), context.Queue()
    start = context.Event()
    processes = [
        context.Process(target=claim_process, args=(url, ready, start, results, 4, 4))
        for _ in range(2)
    ]
    try:
        for process in processes:
            process.start()
        assert len({ready.get(timeout=15) for _ in processes}) == 2
        start.set()
        assert all(task is None for _, task in [results.get(timeout=15) for _ in processes])
        for process in processes:
            process.join(timeout=15)
            assert process.exitcode == 0

        async def verify():
            from sqlalchemy import func

            from services.api.app.models import TraceEventRecord, UsageRecord

            engine = create_async_engine(url)
            factory = async_sessionmaker(engine)
            async with factory() as session:
                run = await session.get(RunRecord, run_id)
                assert run.status == "succeeded"
                item = await session.scalar(select(QueueItemRecord))
                assert item.status == "completed" and item.attempts == 1
                assert await session.scalar(select(func.count()).select_from(UsageRecord)) == 1
                assert (
                    await session.scalar(
                        select(func.count())
                        .select_from(TraceEventRecord)
                        .where(TraceEventRecord.kind == "run_succeeded")
                    )
                    == 1
                )
            if backend == "postgresql":
                async with engine.begin() as connection:
                    await connection.run_sync(Base.metadata.drop_all)
            await engine.dispose()

        asyncio.run(verify())
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            if process.pid:
                process.join(timeout=5)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "workflow", ["delivery_cycle", "review_repair", "refinement", "human_approval"]
)
@pytest.mark.parametrize("commit_revision", [False, True])
async def test_enqueue_parent_order_with_foreign_keys(
    tmp_path, monkeypatch, workflow, commit_revision
):
    """All enqueue paths persist valid children and leave revision commit to the caller."""
    from sqlalchemy import event, text

    from services.api.app.models import (
        TaskCapabilityRecord,
        TaskContractRecord,
        WorkflowRevisionRecord,
    )

    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/foreign-keys.db")

    @event.listens_for(engine.sync_engine, "connect")
    def enable_foreign_keys(connection, _):
        connection.execute("PRAGMA foreign_keys=ON")

    factory = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(runtime, "SessionLocal", factory)
    monkeypatch.setattr(
        runtime, "get_settings", lambda: Settings(
            _env_file=None, provider_mode="mock", project_context_roots=str(tmp_path)
        )
    )
    service = RunService(MockProvider(), False, UnchangedVersionControl())
    try:
        async with engine.begin() as connection:
            assert await connection.scalar(text("PRAGMA foreign_keys")) == 1
            await connection.run_sync(Base.metadata.create_all)
        created = await service.create(
            RunCreate(
                objective="synthetic revision", workflow=workflow, workspace_root=str(tmp_path)
            )
        )
        initial_ids = {task.id for task in created.tasks}
        assert initial_ids
        async with factory() as session:
            run = await session.get(RunRecord, created.id)
            tasks = list((await session.scalars(select(TaskRecord))).all())
            for task in tasks:
                task.status = "succeeded"
                task.output = "Synthetic handoff evidence."
            if workflow == "delivery_cycle":
                await service._append_delivery_cycle(session, run, 2)
            elif workflow == "review_repair":
                await service._append_review_repair_revision(session, run, tasks, 2)
            elif workflow == "refinement":
                await service._append_refinement_revision(session, run, tasks, 2)
            else:
                await service._append_human_execution_revision(session, run, tasks)
            # Force child insertion even for the rollback branch.
            await session.flush()
            if commit_revision:
                await session.commit()
            else:
                await session.rollback()
        async with factory() as session:
            tasks = list((await session.scalars(select(TaskRecord))).all())
            task_ids = {task.id for task in tasks}
            revision_ids = {task.id for task in tasks if task.workflow_revision == 2}
            assert bool(revision_ids) == commit_revision
            assert task_ids == initial_ids | revision_ids
            for model in (QueueItemRecord, TaskContractRecord, TaskCapabilityRecord):
                children = list((await session.scalars(select(model))).all())
                assert len(children) == len(task_ids)
                assert {child.task_id for child in children} == task_ids
            revisions = list((await session.scalars(select(WorkflowRevisionRecord))).all())
            assert {revision.revision for revision in revisions} == (
                {1, 2} if commit_revision else {1}
            )
            for revision in revisions:
                assert set(revision.task_ids) == {
                    task.id for task in tasks if task.workflow_revision == revision.revision
                }
    finally:
        await service.aclose()
        await engine.dispose()
