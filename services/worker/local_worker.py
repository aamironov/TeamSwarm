"""Database-backed TeamSwarm worker for locally owned runs.

Run this process with TEAMSWARM_INLINE_WORKER_ENABLED=false in the API process
to let one or more external workers pull leased, dependency-ready tasks.
It can drain local runs after new admissions switch to Temporal.
"""

import asyncio
import os
from uuid import uuid4

from services.api.app.db import init_db
from services.api.app.runtime import RunService


async def main() -> None:
    await init_db()
    worker_id = os.getenv("TEAMSWARM_WORKER_ID", f"worker-{uuid4()}")
    service = RunService(inline_worker_enabled=False)
    try:
        while True:
            worked = await service.work_once(worker_id)
            if not worked:
                await asyncio.sleep(0.5)
    finally:
        # work_once drains its child before propagating cancellation.
        await service.aclose()


if __name__ == "__main__":
    asyncio.run(main())
