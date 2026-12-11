from collections.abc import AsyncIterator

from sqlalchemy import inspect, text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from .config import get_settings


class Base(DeclarativeBase):
    pass


engine = create_async_engine(get_settings().database_url, future=True)
SessionLocal = async_sessionmaker(engine, expire_on_commit=False)


async def init_db(*, database_engine: AsyncEngine | None = None) -> None:
    from . import models  # noqa: F401

    database_engine = engine if database_engine is None else database_engine
    async with database_engine.begin() as connection:
        # Serialize first-start upgrades across API/worker processes. checkfirst
        # alone has a read/create race. Take this gate before metadata reads.
        if connection.dialect.name == "sqlite":
            await connection.execute(text("BEGIN IMMEDIATE"))
        elif connection.dialect.name == "postgresql":
            await connection.execute(text(
                "SELECT pg_advisory_xact_lock(817294602, hashtext(current_schema()))"
            ))
        await connection.run_sync(Base.metadata.create_all)
        if connection.dialect.name == "sqlite":
            await _upgrade_sqlite_schema(connection)
        await _upgrade_query_indexes(connection)


async def _upgrade_sqlite_schema(connection) -> None:
    queue_columns = {
        row[1] for row in (await connection.execute(text("PRAGMA table_info(task_queue)"))).all()
    }
    if "priority" not in queue_columns:
        await connection.execute(
            text("ALTER TABLE task_queue ADD COLUMN priority INTEGER NOT NULL DEFAULT 0")
        )
    table_names = {
        row[0]
        for row in (
            await connection.execute(text("SELECT name FROM sqlite_master WHERE type = 'table'"))
        ).all()
    }
    for table in ("runs", "chat_messages"):
        if table not in table_names:
            continue
        result = await connection.execute(text(f"PRAGMA table_info({table})"))
        columns = {row[1] for row in result.all()}
        if "attachments" not in columns:
            await connection.execute(
                text(f"ALTER TABLE {table} ADD COLUMN attachments JSON NOT NULL DEFAULT '[]'")
            )
    run_result = await connection.execute(text("PRAGMA table_info(runs)"))
    run_columns = {row[1] for row in run_result.all()}
    for column, definition in (
        ("workflow", "TEXT NOT NULL DEFAULT 'standard'"),
        ("current_cycle", "INTEGER NOT NULL DEFAULT 1"),
        ("max_cycles", "INTEGER NOT NULL DEFAULT 1"),
        ("skills", "JSON NOT NULL DEFAULT '[]'"),
        ("planner_backend", "TEXT NOT NULL DEFAULT 'deterministic'"),
        ("workspace_root", "TEXT"),
        ("write_tools_approved", "BOOLEAN NOT NULL DEFAULT 0"),
    ):
        if "runs" in table_names and column not in run_columns:
            await connection.execute(text(f"ALTER TABLE runs ADD COLUMN {column} {definition}"))
    task_result = await connection.execute(text("PRAGMA table_info(tasks)"))
    task_columns = {row[1] for row in task_result.all()}
    for column, definition in (
        ("agent_role", "TEXT NOT NULL DEFAULT 'general'"),
        ("model_override", "TEXT"),
        ("cycle", "INTEGER NOT NULL DEFAULT 1"),
        ("workflow_revision", "INTEGER NOT NULL DEFAULT 1"),
    ):
        if "tasks" in table_names and column not in task_columns:
            await connection.execute(text(f"ALTER TABLE tasks ADD COLUMN {column} {definition}"))


async def _upgrade_query_indexes(connection) -> None:
    """Install additive indexes on existing SQLite and PostgreSQL tables.

    Run after legacy SQLite column upgrades. Inspect columns so partial legacy
    schemas can still be repaired without attempting indexes on absent columns.
    No rows, constraints or existing indexes are removed.
    """
    from .models import DURABLE_QUERY_INDEXES, QUERY_INDEXES

    def install(sync_connection):
        inspector = inspect(sync_connection)
        tables = set(inspector.get_table_names())
        for index in (*QUERY_INDEXES, *DURABLE_QUERY_INDEXES):
            if index.table.name not in tables:
                continue
            columns = {column["name"] for column in inspector.get_columns(index.table.name)}
            if set(index.columns.keys()) <= columns:
                index.create(sync_connection, checkfirst=True)

    await connection.run_sync(install)


async def get_session() -> AsyncIterator[AsyncSession]:
    async with SessionLocal() as session:
        yield session
