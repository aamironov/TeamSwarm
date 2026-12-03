import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from services.api.app.db import _upgrade_sqlite_schema


@pytest.mark.asyncio
async def test_sqlite_upgrade_adds_queue_priority_to_existing_database(tmp_path) -> None:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'legacy.db'}")
    async with engine.begin() as connection:
        await connection.execute(text("CREATE TABLE task_queue (id TEXT PRIMARY KEY)"))
        await _upgrade_sqlite_schema(connection)
        columns = (await connection.execute(text("PRAGMA table_info(task_queue)"))).all()

    await engine.dispose()

    assert "priority" in {column[1] for column in columns}


@pytest.mark.asyncio
async def test_sqlite_upgrade_adds_phase_four_run_and_task_columns(tmp_path) -> None:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'legacy-phase-four.db'}")
    async with engine.begin() as connection:
        await connection.execute(text("CREATE TABLE task_queue (id TEXT PRIMARY KEY)"))
        await connection.execute(text("CREATE TABLE runs (id TEXT PRIMARY KEY)"))
        await connection.execute(text("CREATE TABLE tasks (id TEXT PRIMARY KEY)"))
        await _upgrade_sqlite_schema(connection)
        run_columns = (await connection.execute(text("PRAGMA table_info(runs)"))).all()
        task_columns = (await connection.execute(text("PRAGMA table_info(tasks)"))).all()

    await engine.dispose()

    run_names = {column[1] for column in run_columns}
    task_names = {column[1] for column in task_columns}
    assert {"workspace_root", "write_tools_approved"} <= run_names
    assert "workflow_revision" in task_names


@pytest.mark.asyncio
async def test_query_indexes_upgrade_existing_tables_and_preserve_rows(tmp_path):
    from sqlalchemy import inspect

    from services.api.app.db import Base, _upgrade_query_indexes
    from services.api.app.models import QUERY_INDEXES

    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'old-indexes.db'}")
    async with engine.begin() as connection:
        # Model an existing schema from before the named performance indexes and
        # the legacy priority column. Rows must survive both upgrade passes.
        await connection.run_sync(Base.metadata.create_all)
        for index in QUERY_INDEXES:
            await connection.run_sync(lambda sync, index=index: index.drop(sync))
        await connection.execute(text("DROP INDEX ix_task_queue_priority"))
        await connection.execute(text("ALTER TABLE task_queue DROP COLUMN priority"))
        await connection.execute(text(
            "INSERT INTO task_queue (id,run_id,task_id,status,attempts) "
            "VALUES ('old','run','task','queued',0)"))
        for _ in range(2):
            await _upgrade_sqlite_schema(connection)
            await _upgrade_query_indexes(connection)
        assert (await connection.execute(text(
            "SELECT id,priority FROM task_queue"))).all() == [("old", 0)]
        def names(sync):
            inspector = inspect(sync)
            return {index["name"] for table in inspector.get_table_names()
                    for index in inspector.get_indexes(table)}
        assert {index.name for index in QUERY_INDEXES} <= await connection.run_sync(names)
    await engine.dispose()


@pytest.mark.asyncio
async def test_fresh_schema_query_indexes_upgrade_is_idempotent(tmp_path):
    from services.api.app.db import Base, _upgrade_query_indexes

    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'fresh.db'}")
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
        await _upgrade_query_indexes(connection)
        await _upgrade_query_indexes(connection)
    await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["sqlite", "postgresql"])
async def test_synthetic_query_plans(tmp_path, backend):
    """Use -s with explicit disposable TEAMSWARM_TEST_POSTGRES_PLAN_URL at P11.

    PostgreSQL creates only temporary fixture tables, then rolls back. No app
    configuration, existing application tables, or default DSN is consulted.
    """
    import os

    if backend == "postgresql":
        dsn = os.environ.get("TEAMSWARM_TEST_POSTGRES_PLAN_URL")
        if not dsn:
            pytest.skip("requires explicit disposable TEAMSWARM_TEST_POSTGRES_PLAN_URL")
        if not dsn.startswith("postgresql+asyncpg://"):
            pytest.fail("plan DSN must explicitly use postgresql+asyncpg")
    else:
        dsn = f"sqlite+aiosqlite:///{tmp_path / 'plans.db'}"
    engine = create_async_engine(dsn)
    fixtures = {
        "queue": ("id TEXT PRIMARY KEY,status TEXT,priority INTEGER,lease TEXT",
                  "id,status,priority,lease",
                  [dict(id=str(i), status="queued" if i%2 else "claimed", priority=i%9,
                        lease=f"2026-11-{1+i%28:02}") for i in range(10000)]),
        "tasks": ("id TEXT PRIMARY KEY,run_id TEXT,status TEXT,model_profile TEXT",
                  "id,run_id,status,model_profile",
                  [dict(id=str(i), run_id=str(i%100),
                        status="running" if i%10 == 0 else "succeeded", model_profile="fast")
                   for i in range(10000)]),
        "usage": ("id TEXT PRIMARY KEY,created_at TEXT,total_tokens INTEGER",
                  "id,created_at,total_tokens",
                  [dict(id=str(i), created_at=f"2026-11-{1+i%28:02}", total_tokens=i)
                   for i in range(10000)]),
        "chat": ("id TEXT PRIMARY KEY,chat_id TEXT,created_at TEXT",
                 "id,chat_id,created_at",
                 [dict(id=str(i), chat_id=str(i%2), created_at=f"2026-11-{1+i%28:02}")
                  for i in range(10000)]),
    }
    cases = [
        ("queue_priority", "queue(status,priority DESC,id)",
         "SELECT id FROM p06_queue WHERE status='queued' ORDER BY priority DESC,id LIMIT 32"),
        ("queue_recovery", "queue(status,lease,id)",
         "SELECT * FROM p06_queue WHERE status='claimed' AND lease<'2026-11-02' "
         "ORDER BY lease,id LIMIT 64"),
        ("tasks_capacity", "tasks(status,model_profile)",
         "SELECT model_profile,COUNT(*) FROM p06_tasks WHERE status='running' "
         "GROUP BY model_profile"),
        ("tasks_run", "tasks(run_id,status)",
         "SELECT COUNT(*) FROM p06_tasks WHERE run_id='0' AND status='running'"),
        ("usage_time", "usage(created_at)",
         "SELECT SUM(total_tokens) FROM p06_usage WHERE created_at>='2026-11-28'"),
        ("chat_latest", "chat(chat_id,created_at,id)",
         "SELECT * FROM p06_chat WHERE chat_id='0' "
         "ORDER BY created_at DESC,id DESC LIMIT 16"),
        ("chat_keyset", None,
         "SELECT * FROM p06_chat WHERE chat_id='0' AND (created_at<'2026-11-20' OR "
         "(created_at='2026-11-20' AND id<'4000')) "
         "ORDER BY created_at DESC,id DESC LIMIT 51"),
    ]
    try:
        async with engine.connect() as connection:
            transaction = await connection.begin()
            try:
                for name, (columns, keys, rows) in fixtures.items():
                    await connection.execute(text(f"CREATE TEMP TABLE p06_{name} ({columns})"))
                    params = ",".join(f":{key}" for key in keys.split(","))
                    await connection.execute(text(
                        f"INSERT INTO p06_{name} ({keys}) VALUES ({params})"), rows)
                for name, columns in [("queue", "status"), ("tasks", "run_id"),
                                      ("chat", "chat_id")]:
                    await connection.execute(text(
                        f"CREATE INDEX p06_old_{name} ON p06_{name}({columns})"))
                if backend == "postgresql":
                    for name in fixtures:
                        await connection.execute(text(f"ANALYZE p06_{name}"))
                explain = ("EXPLAIN QUERY PLAN " if backend == "sqlite" else
                           "EXPLAIN (ANALYZE, BUFFERS) ")
                before = {}
                for name, _, query in cases:
                    before[name] = (await connection.execute(text(explain+query))).all()
                for name, ddl, query in cases:
                    if ddl:
                        await connection.execute(text(f"CREATE INDEX p06_{name} ON p06_{ddl}"))
                    after = (await connection.execute(text(explain+query))).all()
                    print(backend, name, "before", before[name], "after", after)
                    if backend == "sqlite":
                        details = " ".join(row[-1] for row in after)
                        assert "USE TEMP B-TREE" not in details
                        expected = "chat_latest" if name == "chat_keyset" else name
                        assert f"p06_{expected}" in details
            finally:
                await transaction.rollback()
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_concurrent_startup_upgrades_existing_sqlite_database(tmp_path, monkeypatch):
    import asyncio

    from services.api.app import db
    from services.api.app.models import QUERY_INDEXES

    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'concurrent.db'}")
    try:
        async with engine.begin() as connection:
            await connection.run_sync(db.Base.metadata.create_all)
            for index in QUERY_INDEXES:
                await connection.run_sync(lambda sync, index=index: index.drop(sync))
            await connection.execute(text("DROP INDEX ix_task_queue_priority"))
            await connection.execute(text("ALTER TABLE task_queue DROP COLUMN priority"))
            await connection.execute(text(
                "INSERT INTO task_queue (id,run_id,task_id,status,attempts) "
                "VALUES ('old','run','task','queued',0)"))
        monkeypatch.setattr(db, "engine", engine)
        await asyncio.gather(*(db.init_db() for _ in range(4)))
        async with engine.connect() as connection:
            assert (await connection.execute(text(
                "SELECT id,priority FROM task_queue"))).all() == [("old", 0)]
            names = set()
            for table in ("task_queue", "tasks", "usage_events", "chat_messages"):
                rows = (await connection.execute(text(f"PRAGMA index_list({table})"))).all()
                names.update(row[1] for row in rows)
            assert {index.name for index in QUERY_INDEXES} <= names
    finally:
        await engine.dispose()
