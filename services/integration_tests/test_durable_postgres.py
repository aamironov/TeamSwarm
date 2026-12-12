"""Owned native PostgreSQL and private SQLite startup and indexed-query proof."""

import asyncio
import hashlib
import json
import os
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from sqlalchemy import UniqueConstraint, inspect, select, text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from services.integration_tests import durable_process_fixture as fixture

OLD_RUN = "1e153845-068d-4d2a-a3c2-30162067bf01"
OLD_WAITING = "1e153845-068d-4d2a-a3c2-30162067bf02"
OLD_DONE = "1e153845-068d-4d2a-a3c2-30162067bf03"
OLD_TASK = "12f276be-b49b-4a77-8f29-952326483dfe"
OLD_ITEM = "7ae787e7-9683-4d59-ade8-423241f99af1"
ROUTE = "d" * 64
LEGACY_SIGNATURE = "df92e44a60bcd8e3fb7b2121bf1524f37da7e72fafe8f73d64cca298401db8fc"
LEGACY_TABLES = frozenset("""
    approvals artifacts cache_entries cache_grants chat_messages chats context_manifests
    evaluations projects response_cache run_idempotency runs task_capabilities task_contracts
    task_queue tasks tool_calls trace_events usage_events versions workflow_revisions
""".split())


def legacy_schema_signature(tables):
    shape = {}
    for table in tables:
        shape[table.name] = {
            "columns": [
                (column.name, str(column.type), column.nullable, column.primary_key,
                 sorted((fk.target_fullname, fk.ondelete) for fk in column.foreign_keys))
                for column in table.columns
            ],
            "unique": sorted(tuple(constraint.columns.keys()) for constraint in table.constraints
                             if isinstance(constraint, UniqueConstraint)),
        }
    return hashlib.sha256(json.dumps(shape, sort_keys=True).encode()).hexdigest()


async def populate_old_schema(engine):
    """Use the frozen pre-durable table and column signature before data insertion."""
    from services.api.app import models

    tables = [table for table in models.Base.metadata.sorted_tables if table.name in LEGACY_TABLES]
    assert legacy_schema_signature(tables) == LEGACY_SIGNATURE
    async with engine.begin() as connection:
        await connection.run_sync(lambda sync: models.Base.metadata.create_all(sync, tables=tables))

    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with factory.begin() as session:
        for run_id, status, workflow_type in (
            (OLD_RUN, "running", "standard"),
            (OLD_WAITING, "waiting_approval", "human_approval"),
            (OLD_DONE, "succeeded", "standard"),
        ):
            session.add(models.RunRecord(
                id=run_id, status=status, workflow=workflow_type,
                objective="Synthetic legacy objective", token_limit=100, cost_limit_usd=1,
                final_output="Archived result" if run_id == OLD_DONE else None,
            ))
        await session.flush()
        session.add(models.TaskRecord(
            id=OLD_TASK, run_id=OLD_RUN, status="running", model_profile="fast",
            objective="Synthetic historically claimed task",
        ))
        task = models.TaskRecord(
            run_id=OLD_DONE, status="succeeded", model_profile="fast",
            objective="Synthetic historical result", output="Archived result",
        )
        session.add(task)
        await session.flush()
        session.add_all([
            models.QueueItemRecord(
                id=OLD_ITEM, run_id=OLD_RUN, task_id=OLD_TASK, status="claimed", attempts=2,
                worker_id="historical-owner", lease_expires_at=datetime.now(UTC)
                + timedelta(minutes=10),
            ),
            models.WorkflowRevisionRecord(
                run_id=OLD_WAITING, workflow_type="human_approval", revision=1,
                iteration=1, status="waiting_approval", reason="Synthetic historical approval",
            ),
            models.ArtifactRecord(
                run_id=OLD_DONE, source_task_id=task.id, content="Archived result",
                content_hash=hashlib.sha256(b"Archived result").hexdigest(),
            ),
            models.UsageRecord(
                run_id=OLD_DONE, task_id=task.id, model="mock", profile="fast",
                input_tokens=2, output_tokens=3, total_tokens=5, source="internally_metered",
            ),
        ])
    return models


async def sql_shape(engine):
    async with engine.connect() as connection:
        def metadata(sync):
            inspector = inspect(sync)
            tables = set(inspector.get_table_names())
            indexes = {entry["name"] for table in tables for entry in inspector.get_indexes(table)}
            columns = {entry["name"] for entry in inspector.get_columns("task_queue")}
            return tables, indexes, columns

        return await connection.run_sync(metadata)


@pytest.fixture(params=["private-postgres", "private-sqlite"])
async def migration_db(request):
    gate = fixture.read_marker(os.environ, "postgres")
    is_sqlite = request.param == "private-sqlite"
    url = None if is_sqlite else fixture.postgres_url(
        gate["root"], gate["databases"]["postgres-migration"],
    )
    case = fixture.ApplicationCase(gate, database_url=url, api_listener=False)
    engine = create_async_engine(case.database_url)
    try:
        yield case, engine, is_sqlite
    finally:
        try:
            await asyncio.to_thread(case.close)
        finally:
            await engine.dispose()


async def index_plans(engine, models, *, sqlite):
    now = datetime.now(UTC).replace(tzinfo=None) if sqlite else datetime.now(UTC)
    base = """
        SELECT run_id FROM temporal_runs
        WHERE route_fingerprint = :route AND {column} IS NOT NULL AND {column} <= :now
        ORDER BY {column}, run_id LIMIT 8
    """
    data = [{"id": str(uuid4()), "route": ROUTE if i % 100 == 0 else "a" * 64,
             "due": now if i % 7 == 0 else None, "workflow": f"teamswarm-run-{uuid4()}"}
            for i in range(2400)]
    async with engine.begin() as connection:
        await connection.execute(models.RunRecord.__table__.insert(), [{
            "id": item["id"], "status": "running", "objective": "Synthetic plan row",
            "token_limit": 100, "cost_limit_usd": 1.0,
        } for item in data])
        await connection.execute(text(
            "INSERT INTO temporal_runs "
            "(run_id, route_fingerprint, workflow_id, dispatch_due_at, reconcile_due_at) "
            "VALUES (:id,:route,:workflow,:due,:due)"
        ), data)
        await connection.execute(text("ANALYZE temporal_runs"))
        for column in ("dispatch_due_at", "reconcile_due_at"):
            prefix = "EXPLAIN QUERY PLAN " if sqlite else "EXPLAIN (COSTS OFF) "
            plan = (await connection.execute(
                text(prefix + base.format(column=column)),
                {"route": ROUTE, "now": now + timedelta(seconds=1)},
            )).all()
            assert any(f"ix_temporal_runs_{column.removesuffix('_at')}" in str(step)
                       for step in plan)
            selected = (await connection.execute(
                text(base.format(column=column)), {"route": ROUTE, "now": now + timedelta(1)},
            )).all()
            assert len(selected) == 4


async def test_populated_old_schema_survives_interrupted_concurrent_repeated_init(
    migration_db, monkeypatch,
):
    case, engine, sqlite = migration_db
    models = await populate_old_schema(engine)
    tables, indexes, columns = await sql_shape(engine)
    assert tables == LEGACY_TABLES and "priority" in columns
    assert not any("temporal" in name for name in indexes)

    # Kill pytest-owned child after its native DDL succeeded but while startup's
    # transaction still holds the durable gate. Data are observed on a new session.
    case.barriers.arm("migration_partial")
    interrupted = case.start("interrupted", role="db-interrupt")
    await asyncio.to_thread(
        fixture.wait_until, lambda: case.barriers.count("migration_partial") == 1,
        timeout=20, description="Migration did not reach its native partial-DDL window",
    )
    assert await asyncio.to_thread(case.owned.stop, "interrupted", crash=True) < 0
    case.barriers.release("migration_partial")
    rolled_back, _, _ = await sql_shape(engine)
    assert rolled_back == tables
    assert interrupted.poll() is not None

    case.barriers.arm("migration_ready")
    case.barriers.arm("migration_gate_held_1")
    running = [case.start(f"concurrent{i}", role="db-init") for i in range(2)]
    assert len({interrupted.pid, *(p.pid for p in running), os.getpid()}) == 4
    await asyncio.to_thread(
        fixture.wait_until, lambda: case.barriers.count("migration_ready") == 2,
        timeout=15, description="Distinct migration children did not report ready",
    )
    case.barriers.release("migration_ready")
    await asyncio.to_thread(
        fixture.wait_until,
        lambda: case.barriers.count("migration_gate_attempt") == 2
        and case.barriers.count("migration_gate_held") == 1,
        timeout=15, description="Second migration did not reach the held native startup gate",
    )
    case.barriers.release("migration_gate_held_1")
    for i, child in enumerate(running):
        assert await asyncio.to_thread(child.wait, 25) == 0
        assert case.owned.stop(f"concurrent{i}") == 0
    repeat = case.start("repeat", role="db-init")
    assert await asyncio.to_thread(repeat.wait, 25) == 0
    assert case.owned.stop("repeat") == 0
    assert case.barriers.count("migration_completed") == 3

    final_tables, final_indexes, final_columns = await sql_shape(engine)
    assert {"temporal_runs", "temporal_task_attempts"} <= final_tables
    assert {"ix_temporal_runs_dispatch_due", "ix_temporal_runs_reconcile_due"} <= final_indexes
    assert "priority" in final_columns
    async with engine.connect() as connection:
        if not sqlite:
            native = (await connection.execute(text(
                "SELECT current_setting('server_version_num')::int,"
                " inet_server_addr() IS NULL, pg_backend_pid()"
            ))).one()
            assert native[0] == 170012 and native[1] and native[2] != os.getpid()
        original = (await connection.execute(text(
            "SELECT id,status,attempts,worker_id,priority FROM task_queue WHERE id = :id"
        ), {"id": OLD_ITEM})).one()
        assert tuple(original) == (OLD_ITEM, "claimed", 2, "historical-owner", 0)
        for private_table in ("temporal_runs", "temporal_task_attempts"):
            assert await connection.scalar(text(f"SELECT count(*) FROM {private_table}")) == 0

    await verify_compatible_reader_and_config_flip(case, engine, models, monkeypatch)
    await index_plans(engine, models, sqlite=sqlite)


async def verify_compatible_reader_and_config_flip(case, engine, models, monkeypatch):
    from services.api.app import runtime
    from services.api.app.config import Settings
    from services.api.app.providers import MockProvider
    from services.api.app.schemas import RunCreate

    sessions = async_sessionmaker(engine, expire_on_commit=False)
    settings = Settings(
        _env_file=None, provider_mode="mock", workflow_backend="local",
        project_context_roots=str(case.workspace), inline_worker_enabled=False,
    )
    monkeypatch.setattr(runtime, "SessionLocal", sessions)
    monkeypatch.setattr(runtime, "get_settings", lambda: settings)
    service = runtime.RunService(MockProvider(), False)
    try:
        for run, status, expected in (
            (OLD_RUN, "running", "active"),
            (OLD_WAITING, "waiting_approval", "approval_paused"),
            (OLD_DONE, "succeeded", "terminal"),
        ):
            public = await service.get(run)
            view = await service.execution(run)
            assert public.status == view.application_status == status
            assert (view.backend, view.execution_state) == ("local", expected)
        async with sessions() as session:
            artifact = await session.scalar(select(models.ArtifactRecord))
            usage = await session.scalar(select(models.UsageRecord))
            assert artifact.content_hash == hashlib.sha256(b"Archived result").hexdigest()
            assert (usage.total_tokens, usage.source) == (5, "internally_metered")
        request = RunCreate(objective="Synthetic admission after legacy database startup")
        local = await service.create(request)
        settings.workflow_backend = "temporal"
        temporal = await service.create(request)
        settings.workflow_backend = "local"
        assert (await service.execution(temporal.id)).backend == "temporal"
        assert (await service.execution(local.id)).backend == "local"
        assert (await service.execution(OLD_WAITING)).backend == "local"
    finally:
        await service.aclose()
