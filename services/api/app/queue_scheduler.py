"""Small database scheduling gates and a generation-counted local wakeup signal."""

import asyncio
from contextlib import asynccontextmanager

from sqlalchemy import exists, select, text

from .models import TemporalRunRecord


def local_run(run_id):
    """Persisted absence is the local backend, irrespective of process settings."""
    return ~exists(select(TemporalRunRecord.run_id).where(TemporalRunRecord.run_id == run_id))


class CompletionNotifier:
    def __init__(self):
        self.generation = 0
        self._condition = asyncio.Condition()

    async def notify(self):
        async with self._condition:
            self.generation += 1
            self._condition.notify_all()

    async def wait(self, generation, timeout):
        async with self._condition:
            try:
                await asyncio.wait_for(
                    self._condition.wait_for(lambda: self.generation != generation), timeout
                )
            except TimeoutError:
                pass


async def transaction_gate(session, run_id=None):
    """Call before any reads. Claims never hold this gate during execution.

    SQLite has a database-wide writer lock; PostgreSQL run transitions use row
    locks independent of the scheduler advisory lock. No path takes run then scheduler.
    """
    dialect = session.bind.dialect.name
    if dialect == "sqlite":
        await session.execute(text("BEGIN IMMEDIATE"))
    elif dialect == "postgresql":
        if run_id is None:
            await session.execute(text("SELECT pg_advisory_xact_lock(817294601)"))
        else:
            await session.execute(
                text("SELECT id FROM runs WHERE id = :id FOR UPDATE"), {"id": run_id}
            )
    else:
        raise RuntimeError(f"Unsupported scheduler dialect: {dialect}")


@asynccontextmanager
async def run_session(factory, run_id):
    async with factory() as session:
        await transaction_gate(session, run_id)
        yield session


def ready_sql(dialect, *, temporal=False):
    if dialect == "sqlite":
        dependencies = "json_each(t.dependencies) AS dep"
        dependency_id = "dep.value"
    elif dialect == "postgresql":
        # The existing SQLAlchemy JSON column is PostgreSQL JSON, not JSONB.
        dependencies = "json_array_elements_text(t.dependencies) AS dep(value)"
        dependency_id = "dep.value"
    else:
        raise RuntimeError(f"Unsupported scheduler dialect: {dialect}")
    ownership = "EXISTS" if temporal else "NOT EXISTS"
    return text(f"""
        SELECT q.id, t.model_profile, :profile_limit - COALESCE(capacity.active_count, 0)
        FROM task_queue q
        JOIN tasks t ON t.id = q.task_id AND t.run_id = q.run_id
        JOIN runs r ON r.id = q.run_id
        LEFT JOIN (SELECT model_profile, COUNT(*) AS active_count FROM tasks
                   WHERE status = 'running' GROUP BY model_profile) capacity
               ON capacity.model_profile = t.model_profile
        WHERE q.status = 'queued' AND t.status = 'pending'
          AND r.status IN ('pending', 'running')
          AND (CAST(:run_id AS VARCHAR) IS NULL OR q.run_id = :run_id)
          AND {ownership} (SELECT 1 FROM temporal_runs backend WHERE backend.run_id = r.id)
          AND NOT EXISTS (
            SELECT 1 FROM {dependencies}
            WHERE NOT EXISTS (SELECT 1 FROM tasks d WHERE d.id = {dependency_id}
                              AND d.run_id = t.run_id AND d.status = 'succeeded'))
          AND COALESCE(capacity.active_count, 0) < :profile_limit
        ORDER BY q.priority DESC, q.id LIMIT 32
    """)
