"""Synthetic usage checks. PostgreSQL plan check is opt-in on a disposable DSN."""

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import event, insert
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from services.api.app.db import Base
from services.api.app.models import UsageRecord
from services.api.app.usage_queries import UsageTotals, model_usage_since, run_usage_totals


@pytest.mark.asyncio
async def test_totals_windows_and_no_event_materialization(tmp_path):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'usage.db'}")
    start = datetime(2026, 11, 30, tzinfo=UTC)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
        await connection.execute(insert(UsageRecord), [
            dict(id=str(i), run_id=run, model=model, profile="fast", input_tokens=a,
                 output_tokens=b, total_tokens=a+b, estimated_cost_usd=cost,
                 source="synthetic", created_at=when)
            for i, (run, model, a, b, cost, when) in enumerate([
                ("run", "a", 2, 3, .125, start),
                ("run", "a", 7, 11, .25, start+timedelta(days=2)),
                ("other", "b", 1, 2, .5, start+timedelta(hours=1)),
                ("run", "old", 13, 17, 1., start-timedelta(microseconds=1)),
            ])
        ])
    loads = []
    def loaded(instance, context):
        loads.append(instance)
    event.listen(UsageRecord, "load", loaded)
    try:
        async with async_sessionmaker(engine)() as session:
            assert await run_usage_totals(session, "missing") == UsageTotals()
            assert await run_usage_totals(session, "run") == UsageTotals(22, 31, 53, 1.375)
            assert await model_usage_since(session, start) == [
                ("a", UsageTotals(9, 14, 23, .375)),
                ("b", UsageTotals(1, 2, 3, .5)),
            ]
            assert await model_usage_since(session, start+timedelta(days=3)) == []
            assert not session.identity_map
        assert loads == []
    finally:
        event.remove(UsageRecord, "load", loaded)
        await engine.dispose()


@pytest.mark.asyncio
async def test_large_history_aggregates_one_scalar_row_per_model(tmp_path):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'large.db'}")
    start = datetime(2026, 11, 30, tzinfo=UTC)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
        await connection.execute(insert(UsageRecord), [
            dict(id=str(i), run_id="r", model=f"model-{i%2}", profile="fast",
                 input_tokens=1, output_tokens=2, total_tokens=3, estimated_cost_usd=.125,
                 source="synthetic", created_at=start) for i in range(10000)
        ])
    async with async_sessionmaker(engine)() as session:
        assert await run_usage_totals(session, "r") == UsageTotals(10000, 20000, 30000, 1250.)
        rows = await model_usage_since(session, start)
        assert len(rows) == 2
        assert all(totals.total_tokens == 15000 for _, totals in rows)
        assert not session.identity_map
    await engine.dispose()
