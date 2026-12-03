"""Database-side run usage totals; chat usage intentionally has a separate scope."""

from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from .models import UsageRecord


@dataclass(frozen=True)
class UsageTotals:
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0


def _sums():
    return (
        func.coalesce(func.sum(UsageRecord.input_tokens), 0),
        func.coalesce(func.sum(UsageRecord.output_tokens), 0),
        func.coalesce(func.sum(UsageRecord.total_tokens), 0),
        func.coalesce(func.sum(UsageRecord.estimated_cost_usd), 0.0),
    )


async def run_usage_totals(session: AsyncSession, run_id: str) -> UsageTotals:
    """One scalar row, including both budget dimensions, with no event instances."""
    row = (await session.execute(select(*_sums()).where(UsageRecord.run_id == run_id))).one()
    return UsageTotals(*row)


async def model_usage_since(
    session: AsyncSession, window_start: datetime
) -> list[tuple[str, UsageTotals]]:
    """One row per model, descending token totals, with the legacy lower bound only.

    There is deliberately no upper bound: even future-dated events were included
    by the original window query. Equal-total model ordering was unspecified by
    its unordered event read and remains unspecified.
    """
    rows = (await session.execute(
        select(UsageRecord.model, *_sums())
        .where(UsageRecord.created_at >= window_start)
        .group_by(UsageRecord.model)
        .order_by(func.sum(UsageRecord.total_tokens).desc())
    )).all()
    return [(row[0], UsageTotals(*row[1:])) for row in rows]
