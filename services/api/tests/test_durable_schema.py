import asyncio
import multiprocessing
import os
import re
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import pytest
from sqlalchemy import delete, event, inspect, select, text, update
from sqlalchemy.engine import make_url
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from services.api.app.db import Base, init_db
from services.api.app.models import (
    DURABLE_QUERY_INDEXES,
    QueueItemRecord,
    RunRecord,
    TaskRecord,
    TemporalRunRecord,
    TemporalTaskAttemptRecord,
)
from services.worker.durable_contracts import (
    EffectKind,
    EffectPhase,
    FinalizerPhase,
    StartPhase,
    StartProof,
    TargetKind,
    TemporalRoute,
    workflow_id_for,
)

DURABLE_TABLES = {TemporalRunRecord.__tablename__, TemporalTaskAttemptRecord.__tablename__}


def _engine(url, schema=None):
    if schema:
        return create_async_engine(url, connect_args={"server_settings": {"search_path": schema}})
    engine = create_async_engine(url)

    @event.listens_for(engine.sync_engine, "connect")
    def enable_foreign_keys(connection, _):
        connection.execute("PRAGMA foreign_keys=ON")

    return engine


def _disposable_postgres_url():
    value = os.getenv("TEAMSWARM_TEST_POSTGRES_SCHEMA_URL")
    if value is None:
        pytest.skip("requires fixture-generated TEAMSWARM_TEST_POSTGRES_SCHEMA_URL")
    fixture_root = os.getenv("TEAMSWARM_TEST_FIXTURE_ROOT")
    assert fixture_root, "PostgreSQL schema test needs its private fixture root"
    root = Path(fixture_root).resolve()
    assert root.is_relative_to(Path("/tmp").resolve()) or root.is_relative_to(
        Path("/var/folders").resolve()
    )
    marker = root / "postgres-schema.url"
    assert marker.is_file() and not marker.is_symlink() and marker.read_text().strip() == value
    url = make_url(value)
    assert url.drivername == "postgresql+asyncpg"
    assert url.host is None and url.password is None and url.username and url.database
    assert re.fullmatch(r"teamswarm_[a-z0-9_]+", url.database)
    assert set(url.query) <= {"host", "port"}
    socket_path = Path(url.query["host"])
    assert socket_path.is_absolute() and socket_path.resolve().is_relative_to(root)
    return value


@pytest.fixture(params=["sqlite", "postgresql"])
async def database(request, tmp_path):
    backend = request.param
    if backend == "sqlite":
        yield f"sqlite+aiosqlite:///{tmp_path / 'schema.sqlite'}", None
        return

    url = _disposable_postgres_url()
    schema = f"dur01_{uuid4().hex}"
    admin = create_async_engine(url)
    try:
        async with admin.begin() as connection:
            await connection.execute(text(f"CREATE SCHEMA {schema}"))
        try:
            yield url, schema
        finally:
            async with admin.begin() as connection:
                await connection.execute(text(f"DROP SCHEMA {schema} CASCADE"))
    finally:
        await admin.dispose()


async def _populate_legacy(engine):
    legacy_tables = [
        table for table in Base.metadata.sorted_tables if table.name not in DURABLE_TABLES
    ]
    async with engine.begin() as connection:
        await connection.run_sync(lambda sync: Base.metadata.create_all(sync, tables=legacy_tables))
    return await _populate_queue(engine)


async def _populate_queue(engine):
    run_id, task_id, queue_id = (str(uuid4()) for _ in range(3))
    async with async_sessionmaker(engine).begin() as session:
        session.add(RunRecord(
            id=run_id, status="running", objective="existing synthetic run",
            token_limit=100, cost_limit_usd=1,
        ))
        await session.flush()
        session.add(TaskRecord(id=task_id, run_id=run_id, objective="task", model_profile="fast"))
        await session.flush()
        session.add(QueueItemRecord(id=queue_id, run_id=run_id, task_id=task_id, status="claimed"))
    return run_id, queue_id


async def _complete_queue_item(sessions, queue_id):
    claimed_at = datetime(2026, 1, 1, tzinfo=UTC)
    completed_at = claimed_at + timedelta(seconds=10)
    async with sessions.begin() as session:
        item = await session.get(QueueItemRecord, queue_id)
        item.claimed_at = claimed_at
        item.completed_at = completed_at
        item.status = "completed"
    return claimed_at, completed_at


def _assert_completed_queue_item(item, claimed_at, completed_at):
    assert item.status == "completed"
    assert item.claimed_at.replace(tzinfo=UTC) == claimed_at
    assert item.completed_at.replace(tzinfo=UTC) == completed_at


def _schema_metadata(sync):
    inspector = inspect(sync)
    indexes = {index["name"] for index in inspector.get_indexes("temporal_runs")}
    foreign_keys = {
        table: [
            (fk["constrained_columns"], fk["referred_table"], fk["options"].get("ondelete"))
            for fk in inspector.get_foreign_keys(table)
        ]
        for table in DURABLE_TABLES
    }
    return indexes, foreign_keys


def _registration(run_id):
    route = TemporalRoute("localhost:7233", "default", "teamswarm")
    return TemporalRunRecord(
        run_id=run_id, route_fingerprint=route.fingerprint, workflow_id=workflow_id_for(run_id),
    )


async def test_fresh_schema_constraints_and_foreign_keys(database):
    engine = _engine(*database)
    try:
        await init_db(database_engine=engine)
        async with engine.connect() as connection:
            indexes, foreign_keys = await connection.run_sync(_schema_metadata)
        assert {index.name for index in DURABLE_QUERY_INDEXES} <= indexes
        assert foreign_keys == {
            "temporal_runs": [(["run_id"], "runs", "CASCADE")],
            "temporal_task_attempts": [(["queue_item_id"], "task_queue", "CASCADE")],
        }
        sessions = async_sessionmaker(engine)
        _, queue_id = await _populate_queue(engine)
        timestamps = await _complete_queue_item(sessions, queue_id)
        async with sessions() as session:
            _assert_completed_queue_item(await session.get(QueueItemRecord, queue_id), *timestamps)
        with pytest.raises(IntegrityError):
            async with sessions.begin() as session:
                session.add(_registration(str(uuid4())))
        with pytest.raises(IntegrityError):
            async with sessions.begin() as session:
                session.add(TemporalTaskAttemptRecord(queue_item_id=str(uuid4()), attempt_cap=1))
    finally:
        await engine.dispose()


def _spawn_schema_startup(url, schema, root, slot):
    (root / f"ready-{slot}").write_text(str(os.getpid()))
    deadline = time.monotonic() + 20
    while not (root / "start").exists():
        if time.monotonic() >= deadline:
            raise RuntimeError("Startup test rendezvous expired.")
        time.sleep(0.01)

    async def startup():
        engine = _engine(url, schema)
        try:
            await init_db(database_engine=engine)
        finally:
            await engine.dispose()

    asyncio.run(startup())


async def test_existing_schema_concurrent_process_startup(database, tmp_path):
    engine = _engine(*database)
    children = []
    try:
        run_id, queue_id = await _populate_legacy(engine)
        sessions = async_sessionmaker(engine)
        timestamps = await _complete_queue_item(sessions, queue_id)
        ctx = multiprocessing.get_context("spawn")
        for slot in range(3):
            child = ctx.Process(target=_spawn_schema_startup, args=(*database, tmp_path, slot))
            child.start()
            children.append(child)
        deadline = time.monotonic() + 20
        files = [tmp_path / f"ready-{slot}" for slot in range(len(children))]
        while not all(path.is_file() and path.stat().st_size for path in files):
            assert time.monotonic() < deadline, "Startup processes did not reach rendezvous"
            await asyncio.sleep(0.01)
        pids = [int(path.read_text()) for path in files]
        assert set(pids) == {child.pid for child in children}
        assert len(set(pids)) == len(children) and os.getpid() not in pids
        (tmp_path / "start").touch()
        for child in children:
            await asyncio.to_thread(child.join, 20)
            assert child.exitcode == 0

        for _ in range(2):
            await init_db(database_engine=engine)
        async with sessions() as session:
            assert (await session.get(RunRecord, run_id)).status == "running"
            _assert_completed_queue_item(await session.get(QueueItemRecord, queue_id), *timestamps)
            assert (await session.scalars(select(TemporalRunRecord))).all() == []
            assert (await session.scalars(select(TemporalTaskAttemptRecord))).all() == []
    finally:
        for child in children:
            if child.is_alive():
                child.terminate()
                await asyncio.to_thread(child.join, 5)
        await engine.dispose()


async def test_proof_bounds_and_reinstalled_due_indexes(database):
    engine = _engine(*database)
    try:
        run_id, queue_id = await _populate_legacy(engine)
        await init_db(database_engine=engine)
        sessions = async_sessionmaker(engine)
        async with sessions.begin() as session:
            row = _registration(run_id)
            session.add(row)
            session.add(TemporalTaskAttemptRecord(queue_item_id=queue_id, attempt_cap=1))
            await session.flush()
            assert row.start_phase == StartPhase.PENDING
            assert row.reconcile_due_at is None
        async with sessions() as session:
            attempt = await session.get(TemporalTaskAttemptRecord, queue_id)
            assert (attempt.outer_attempt, attempt.inner_step, attempt.uncheckpointed_work) == (
                0, 0, False,
            )

        with pytest.raises(IntegrityError):
            async with sessions.begin() as session:
                await session.execute(
                    update(TemporalRunRecord).values(start_phase=StartPhase.POSSIBLY_SENT)
                )
        proof = StartProof(str(uuid4()), 86_400, datetime(2026, 1, 1, tzinfo=UTC))
        with pytest.raises(IntegrityError):
            async with sessions.begin() as session:
                await session.execute(update(TemporalRunRecord).values(
                    start_phase=StartPhase.POSSIBLY_SENT,
                    namespace_uuid=proof.namespace_uuid,
                    namespace_retention_seconds=proof.retention_seconds,
                    first_start_at=proof.first_start_at,
                    start_proof_deadline=proof.deadline + timedelta(seconds=1),
                ))
        async with sessions.begin() as session:
            await session.execute(update(TemporalRunRecord).values(
                start_phase=StartPhase.POSSIBLY_SENT,
                namespace_uuid=proof.namespace_uuid,
                namespace_retention_seconds=proof.retention_seconds,
                first_start_at=proof.first_start_at,
                start_proof_deadline=proof.deadline,
                reconcile_due_at=proof.deadline,
            ))
        async with sessions() as session:
            row = await session.get(TemporalRunRecord, run_id)
            assert row.start_phase == StartPhase.POSSIBLY_SENT
            assert row.start_proof_deadline - row.first_start_at == (
                proof.deadline - proof.first_start_at
            )
            assert row.namespace_uuid == proof.namespace_uuid
            route = row.route_fingerprint

        async with engine.begin() as connection:
            for index in DURABLE_QUERY_INDEXES:
                await connection.run_sync(index.drop)
        for _ in range(2):
            await init_db(database_engine=engine)
        async with engine.connect() as connection:
            if connection.dialect.name == "postgresql":
                await connection.execute(text("SET LOCAL enable_seqscan = off"))
                explain = "EXPLAIN "
            else:
                explain = "EXPLAIN QUERY PLAN "
            for queue in ("dispatch", "reconcile"):
                due = f"{queue}_due_at"
                result = await connection.execute(text(
                    f"{explain}SELECT run_id FROM temporal_runs "
                    f"WHERE route_fingerprint = :route AND {due} <= CURRENT_TIMESTAMP "
                    f"ORDER BY {due}, run_id LIMIT 4"
                ), {"route": route})
                assert f"ix_temporal_runs_{queue}_due" in " ".join(row[-1] for row in result)

        async with sessions.begin() as session:
            await session.execute(delete(RunRecord).where(RunRecord.id == run_id))
        async with sessions() as session:
            assert await session.get(TemporalRunRecord, run_id) is None
            assert await session.get(TemporalTaskAttemptRecord, queue_id) is None
    finally:
        await engine.dispose()


async def test_attempt_and_finalizer_leases_survive_public_terminal_state(database):
    engine = _engine(*database)
    try:
        run_id, queue_id = await _populate_legacy(engine)
        await init_db(database_engine=engine)
        owner, target = str(uuid4()), str(uuid4())
        expiry = datetime(2026, 1, 1, tzinfo=UTC)
        sessions = async_sessionmaker(engine)
        async with sessions.begin() as session:
            registration = _registration(run_id)
            registration.finalizer_kind = TargetKind.SNAPSHOT
            registration.finalizer_phase = FinalizerPhase.ADMITTED
            registration.finalizer_target_uuid = target
            registration.finalizer_revision = 2
            registration.finalizer_owner = owner
            registration.finalizer_epoch = 7
            registration.finalizer_expires_at = expiry
            session.add(registration)
            session.add(TemporalTaskAttemptRecord(
                queue_item_id=queue_id, claim_epoch=3, owner=owner, owner_expires_at=expiry,
                attempt_cap=1, outer_attempt=1, inner_step=5,
                effect_kind=EffectKind.PROVIDER, effect_phase=EffectPhase.ADMITTED,
                uncheckpointed_work=True,
            ))
        async with sessions.begin() as session:
            await session.execute(update(RunRecord).values(status="cancelled"))
            await session.execute(update(QueueItemRecord).values(
                status="cancelled", worker_id=None, lease_expires_at=None
            ))
        async with sessions() as session:
            registration = await session.get(TemporalRunRecord, run_id)
            assert (
                registration.finalizer_target_uuid, registration.finalizer_revision,
                registration.finalizer_owner, registration.finalizer_epoch,
            ) == (target, 2, owner, 7)
            assert registration.finalizer_expires_at.replace(tzinfo=UTC) == expiry
            marker = await session.get(TemporalTaskAttemptRecord, queue_id)
            assert (marker.attempt_cap, marker.outer_attempt, marker.inner_step) == (1, 1, 5)
            assert (marker.owner, marker.claim_epoch) == (owner, 3)
            assert marker.uncheckpointed_work
            assert marker.owner_expires_at.replace(tzinfo=UTC) == expiry
        with pytest.raises(IntegrityError):
            async with sessions.begin() as session:
                await session.execute(update(TemporalTaskAttemptRecord).values(outer_attempt=2))
    finally:
        await engine.dispose()
