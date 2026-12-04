"""Reproducible synthetic baseline. Run as python -m benchmarks.profile_performance."""
import argparse
import asyncio
import json
import math
import os
import platform
import statistics
import tempfile
import time
import tracemalloc
from pathlib import Path
from unittest.mock import patch

from services.api.app.performance import PerformanceRecorder


def distribution(values):
    values = sorted(values)
    return {"count": len(values), "p50": statistics.median(values),
            "p95": values[math.ceil(.95 * len(values)) - 1], "max": values[-1]}


async def benchmark(output: Path, quick: bool = False, idle_only: bool = False, only: str = ""):
    # No application import may resolve .env or create an engine for the real database.
    with tempfile.TemporaryDirectory(prefix="teamswarm-profile-") as temporary:
        root = Path(temporary).resolve()
        from services.api.app import config
        config.Settings.model_config["env_file"] = None
        settings = config.Settings(
            _env_file=None, provider_mode="mock", database_url=f"sqlite+aiosqlite:///{root}/db",
            project_context_roots=str(root), skill_roots=str(root / "skills"),
            response_cache_enabled=False, semantic_response_cache_enabled=False,
            inline_worker_enabled=False, code_context_enabled=False,
            default_token_budget=1_000_000, default_cost_budget_usd=100,
            max_concurrent_tasks=4, max_concurrent_tasks_per_profile=2,
            max_task_attempts=2, task_lease_seconds=120, task_timeout_seconds=45,
            context_token_budget=6000, code_context_max_items=6,
        )
        with patch.object(config, "get_settings", return_value=settings):
            try:
                return await _run(output, root, settings, quick, idle_only, only)
            except BaseException:
                # Drain synthetic child work before the disposable directory is removed.
                children = asyncio.all_tasks() - {asyncio.current_task()}
                for child in children:
                    child.cancel()
                await asyncio.gather(*children, return_exceptions=True)
                raise


async def _run(output, root, settings, quick, idle_only, only):
    from sqlalchemy import insert, update
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from services.api.app import chat, db, runtime
    from services.api.app.code_context import RepositoryCodeIndex
    from services.api.app.models import (
        ChatMessageRecord,
        ChatRecord,
        ProjectRecord,
        QueueItemRecord,
        RunRecord,
        TaskRecord,
        UsageRecord,
    )
    from services.api.app.providers import ModelProvider, ProviderResult
    from services.api.app.schemas import ChatMessageInput, RunCreate, SubtaskInput
    from services.api.app.version_control import VersionSnapshot

    output.mkdir(parents=True, exist_ok=True)
    observations, warmups = (3, 1) if quick else (30, 5)
    report = {
        "schema_version": 1, "python": platform.python_version(),
        "platform": platform.system(), "machine": platform.machine(),
        "observations": observations, "warmups": warmups, "quick": quick,
        "limitations": [
            "SQLite only; no PostgreSQL locking or browser evidence.",
            "SQL counts/time: successful DBAPI calls only; failed calls/rows examined unavailable.",
            "Endpoint timings are service calls plus JSON serialization, not HTTP transport.",
            "Queue blocked prefix is min(32, depth-1); not an all-blocked 10000 prefix.",
            "queue_wait is batch-create-start to provider-start, including creation/scheduling.",
            "Fake provider has no limiter, SDK retries or Ollama timing; these are unavailable.",
            "Memory is tracemalloc peak Python allocation, excluding native/OS/thread memory.",
            "Synchronous context measurements expose loop stalls; no real model or Git calls.",
        ], "scenarios": [],
    }

    class Snapshot:
        def snapshot(self, **kwargs):
            return VersionSnapshot("unchanged", "synthetic", "synthetic")

    class Provider(ModelProvider):
        def __init__(self, recorder, delay=0, fail=False):
            self.recorder, self.delay, self.fail = recorder, delay, fail
            self.calls = 0
            self.enqueued = 0

        async def generate(self, prompt, model):
            self.calls += 1
            if self.enqueued:
                self.recorder.record("queue_wait", time.perf_counter() - self.enqueued)
            with self.recorder.measure("provider"):
                await asyncio.sleep(self.delay)
                if self.fail and self.calls % 2:
                    self.recorder.record("retry", 1)
                    raise RuntimeError("synthetic provider failure")
                return ProviderResult("Synthetic accepted result.", 10, 5, "internally_metered")

    async def measure(name, size, enabled, engine, operation, recorder):
        if only and f"{name}:{size}" not in only.split(","):
            return
        for _ in range(warmups):
            await operation()
        # Fresh recorder avoids including warmup counters in retained samples.
        recorder._values.clear()
        durations, responses = [], []
        stop = asyncio.Event()
        probe = asyncio.create_task(recorder.monitor_loop(stop))
        await asyncio.sleep(0)
        tracemalloc.start()
        with recorder.sql_hooks(engine):
            for _ in range(observations):
                start = time.perf_counter()
                response = await operation()
                durations.append(time.perf_counter() - start)
                if response is not None:
                    responses.append(response)
                await asyncio.sleep(0)
            await asyncio.sleep(.006)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        stop.set()
        await probe
        entry = {"name": name, "size": size, "instrumented": enabled,
                 "seconds": distribution(durations), "python_peak_bytes": peak,
                 "phases": recorder.snapshot()}
        if responses:
            entry["output_numeric"] = distribution(responses)
        report["scenarios"] = [previous for previous in report["scenarios"]
                               if (previous["name"], previous["size"], previous["instrumented"])
                               != (name, size, enabled)]
        report["scenarios"].append(entry)
        (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"name": name, "size": size, "instrumented": enabled,
                          "p50_seconds": entry["seconds"]["p50"]}), flush=True)

    async def fresh(label):
        engine = create_async_engine(f"sqlite+aiosqlite:///{root}/{label}.db")
        async with engine.begin() as connection:
            await connection.run_sync(db.Base.metadata.create_all)
        factory = async_sessionmaker(engine, expire_on_commit=False)
        runtime.SessionLocal = chat.SessionLocal = factory
        return engine, factory

    def instrument(service, recorder):
        for method, phase in (("_claim_next", "claim"), ("_finalize_run", "finalization"),
                              ("_context_items", "context")):
            original = getattr(service, method)

            async def wrapped(*args, _original=original, _phase=phase, **kwargs):
                with recorder.measure(_phase):
                    return await _original(*args, **kwargs)
            setattr(service, method, wrapped)

    if idle_only or only:
        report = json.loads((output / "results.json").read_text())
        if report["quick"] != quick:
            raise ValueError("Replacement must use the original quick/full fixture mode")
        if only:
            report["repeated_in_isolation"] = only.split(",")
    report["limitations"] = list(dict.fromkeys(report["limitations"] + [
        "SQL hooks omit failed and partially observed in-flight executions.",
        "Retry samples count induced retryable failures; no SDK retry duration is inferred.",
        "Chat send adds two messages per observation; identical deterministic growth per mode.",
        "Memory peaks cover traced scenario allocations; prebuilt retained caches are excluded.",
        "queue_wait is a batch-create-start proxy, not exact per-task queue residence.",
    ]))

    for enabled in (() if idle_only else (False, True)):
        for concurrency in ((1,) if quick else (1, 10)):
            for kind, delay, failing in (("mock", 0, False), ("delayed", .03, False),
                                         ("retry", .005, True)):
                engine, factory = await fresh(f"run-{enabled}-{concurrency}-{kind}")
                rec = PerformanceRecorder(enabled, 4096)
                provider = Provider(rec, delay, failing)
                service = runtime.RunService(provider, False, Snapshot())
                instrument(service, rec)

                async def run_batch():
                    provider.enqueued = time.perf_counter()
                    runs = [await service.create(RunCreate(objective="Synthetic benchmark task"))
                            for _ in range(concurrency)]
                    await asyncio.gather(*(service.execute(run.id) for run in runs))
                    views = [await service.get(run.id) for run in runs]
                    assert all(view.status in {"succeeded", "failed"} for view in views)
                    return sum(view.status == "succeeded" for view in views)
                await measure(f"run_{kind}", concurrency, enabled, engine, run_batch, rec)
                await engine.dispose()

        engine, factory = await fresh(f"idle-{enabled}")
        rec = PerformanceRecorder(enabled, 4096)
        service = runtime.RunService(Provider(rec), False, Snapshot())
        instrument(service, rec)
        async with factory() as session:
            session.add(RunRecord(id="idle", objective="synthetic", status="running",
                                  token_limit=1000000, cost_limit_usd=100))
            await session.flush()
            session.add(TaskRecord(id="idle-task", run_id="idle", objective="synthetic",
                                   model_profile="fast", status="running"))
            await session.flush()
            session.add(QueueItemRecord(id="idle-queue", run_id="idle", task_id="idle-task",
                                        status="claimed"))
            await session.commit()

        async def idle():
            async with factory() as session:
                await session.execute(update(RunRecord).where(RunRecord.id == "idle")
                                      .values(status="running"))
                await session.execute(update(TaskRecord).where(TaskRecord.id == "idle-task")
                                      .values(status="running"))
                await session.commit()
            # Run inline waiters while a simulated remote owner holds the only task.
            job = asyncio.create_task(service.execute("idle"))
            await asyncio.sleep(.1)
            await service.cancel("idle")
            await job
            assert (await service.get("idle")).status == "cancelled"
        await measure("idle_waiters_until_cancel", 1, enabled, engine, idle, rec)
        await engine.dispose()

        for depth in ((10,) if quick else (10, 100, 1000, 10000)):
            engine, factory = await fresh(f"queue-{enabled}-{depth}")
            rec = PerformanceRecorder(enabled, 4096)
            service = runtime.RunService(Provider(rec), False, Snapshot())
            prefix = min(32, depth - 1)
            async with factory() as session:
                session.add(RunRecord(id="run", objective="synthetic", token_limit=1000000,
                                      cost_limit_usd=100))
                await session.flush()
                session.add(TaskRecord(id="blocker", run_id="run", objective="synthetic",
                                       dependencies=[], model_profile="fast"))
                await session.execute(insert(TaskRecord), [
                    {"id": f"task-{i:06}", "run_id": "run", "objective": "synthetic",
                     "model_profile": "fast", "dependencies": ["blocker"] if i < prefix else []}
                    for i in range(depth)])
                await session.execute(insert(QueueItemRecord), [
                    {"id": f"queue-{i:06}", "run_id": "run", "task_id": f"task-{i:06}",
                     "priority": 100 if i < prefix else 0} for i in range(depth)])
                await session.commit()

            async def claim():
                with rec.measure("claim"):
                    result = await service._claim_next("synthetic-worker", "run")
                assert result and result.task_id == f"task-{prefix:06}"
                async with factory() as session:
                    await session.execute(update(TaskRecord).where(TaskRecord.id == result.task_id)
                                          .values(status="pending"))
                    await session.execute(update(QueueItemRecord)
                                          .where(QueueItemRecord.id == result.queue_item_id)
                                          .values(status="queued", worker_id=None,
                                                  lease_expires_at=None))
                    await session.commit()
                return depth  # Fixture rows; not a claim about DB rows scanned.
            await measure("queue_claim_and_reset", depth, enabled, engine, claim, rec)
            await engine.dispose()

        # Expiry correctness is exercised outside timing so it cannot hide in averages.
        from datetime import UTC, datetime, timedelta
        engine, factory = await fresh(f"expiry-{enabled}")
        rec = PerformanceRecorder(enabled)
        service = runtime.RunService(Provider(rec), False, Snapshot())
        async with factory() as session:
            session.add(RunRecord(id="expiry", objective="synthetic", status="running",
                                  token_limit=1000000, cost_limit_usd=100))
            await session.flush()
            session.add(TaskRecord(id="expired-task", run_id="expiry", objective="synthetic",
                                   model_profile="fast", status="running"))
            await session.flush()
            session.add(QueueItemRecord(id="expired-queue", run_id="expiry",
                                        task_id="expired-task", status="claimed", attempts=1,
                                        worker_id="old", lease_expires_at=(
                                            datetime.now(UTC) - timedelta(seconds=1))))
            await session.commit()
        recovered = await service._claim_next("new", "expiry")
        assert recovered and recovered.task_id == "expired-task"
        async with factory() as session:
            item = await session.get(QueueItemRecord, "expired-queue")
            assert item.attempts == 2 and item.worker_id == "new"
        report.setdefault("correctness", {})["expired_lease_reclaimed"] = True
        await engine.dispose()

        for count in ((100,) if quick else (100, 1000, 10000)):
            engine, factory = await fresh(f"history-{enabled}-{count}")
            rec = PerformanceRecorder(enabled, 4096)
            provider = Provider(rec)
            service = runtime.RunService(provider, False, Snapshot())
            assistant = chat.ChatService(provider, chat.ProjectContextBuilder([root]))
            async with factory() as session:
                session.add(RunRecord(id="run", objective="synthetic", token_limit=1000000,
                                      cost_limit_usd=100))
                session.add(ProjectRecord(id="project", name="synthetic", directory=str(root)))
                await session.flush()
                session.add(ChatRecord(id="chat", project_id="project", title="synthetic"))
                await session.flush()
                await session.execute(insert(UsageRecord), [
                    {"run_id": "run", "model": "synthetic", "profile": "fast",
                     "input_tokens": 10, "output_tokens": 5, "total_tokens": 15,
                     "estimated_cost_usd": .001, "source": "internally_metered"}
                    for _ in range(count)])
                await session.execute(insert(ChatMessageRecord), [
                    {"chat_id": "chat", "role": "user", "content": "Synthetic message."}
                    for _ in range(count)])
                await session.commit()

            async def usage():
                with rec.measure("usage"):
                    async with factory() as session:
                        total = await service._consumed_tokens(session, "run")
                        cost = await service._consumed_cost(session, "run")
                    window = await service.usage_last_24_hours()
                    response = await service.usage("run")
                    assert total == count * 15 and abs(cost - count * .001) < 1e-6
                    assert window.total_tokens == total
                    return len(response.model_dump_json())
            await measure("usage_budget_window_response", count, enabled, engine, usage, rec)

            async def history():
                with rec.measure("chat"):
                    response = await assistant.send_message(
                        "chat", ChatMessageInput(content="Synthetic follow up"))
                    assert len(response.messages) >= count
                    return len(response.model_dump_json())
            await measure("chat_send_full_response", count, enabled, engine, history, rec)
            await engine.dispose()

        for count in ((50,) if quick else (50, 500)):
            workspace = root / f"workspace-{count}"
            workspace.mkdir(exist_ok=True)
            for index in range(count):
                (workspace / f"module_{index:04}.py").write_text(
                    f"def synthetic_{index}(value):\n    return value + {index}\n")
            ignored = workspace / "node_modules"
            ignored.mkdir(exist_ok=True)
            for index in range(100 if quick else 10000):
                (ignored / f"ignored_{index}.py").touch()
            engine, factory = await fresh(f"context-{enabled}-{count}")
            settings.code_context_enabled = True
            settings.code_context_max_files = count
            rec = PerformanceRecorder(enabled, 4096)
            service = runtime.RunService(Provider(rec), False, Snapshot())
            run = RunRecord(id="context-run", objective="synthetic", token_limit=1000000,
                            cost_limit_usd=100, workspace_root=str(workspace), attachments=[],
                            skills=[])
            task = TaskRecord(id="context-task", run_id=run.id, objective="synthetic value",
                              model_profile="fast", dependencies=[])
            async with factory() as session:
                session.add(run)
                await session.flush()
                session.add(task)
                await session.commit()

            async def cold():
                with rec.measure("context_revision"):
                    revision = RepositoryCodeIndex.workspace_revision(workspace, count)
                with rec.measure("context_build"):
                    index = RepositoryCodeIndex.build(workspace, count)
                with rec.measure("context_retrieval"):
                    items = index.retrieve("synthetic value", 6)
                assert revision == index.revision and items
                return len(items)
            await measure("context_cold_revision_build_retrieve", count, enabled,
                          engine, cold, rec)

            async def warm():
                with rec.measure("context"):
                    async with factory() as session:
                        items = await service._context_items(session, run, task)
                assert items
                return len(items)
            await measure("context_runtime_warm_with_revision", count, enabled,
                          engine, warm, rec)
            settings.code_context_enabled = False
            await engine.dispose()

    report["traversal_diagnostics"] = []
    for count in ((50,) if quick else (50, 500)):
        workspace = root / f"traversal-{count}"
        workspace.mkdir(exist_ok=True)
        for index in range(count):
            (workspace / f"module_{index:04}.py").write_text(
                f"def synthetic_{index}(value):\n    return value + {index}\n")
        ignored = workspace / "node_modules"
        ignored.mkdir(exist_ok=True)
        for index in range(100 if quick else 10000):
            (ignored / f"ignored_{index}.py").touch()
        for enabled in (False, True):
            rec = PerformanceRecorder(enabled)
            for _ in range(warmups):
                RepositoryCodeIndex._paths(workspace, count)
            durations = []
            for _ in range(3 if quick else 100):
                started = time.perf_counter()
                with rec.measure("traversal"):
                    paths = RepositoryCodeIndex._paths(workspace, count)
                durations.append(time.perf_counter() - started)
                assert len(paths) == count
            report["traversal_diagnostics"].append({
                "size": count, "ignored_files": 100 if quick else 10000,
                "instrumented": enabled, "seconds": distribution(durations),
                "tracemalloc_enabled": False, "phases": rec.snapshot(),
            })

    # One long provider-window diagnostic per mode; no phase counter instrumentation
    # when disabled. SQL hooks remain enabled in both solely to count idle churn.
    report["idle_diagnostics"] = []
    for enabled in (False, True):
        engine, factory = await fresh(f"long-idle-{enabled}")
        idle_sql = PerformanceRecorder(True, 4096)
        rec = PerformanceRecorder(enabled, 4096)
        window = {}

        class DelayedProvider(ModelProvider):
            async def generate(self, prompt, model):
                if "returned" in window:
                    window["next_provider_start_seconds"] = time.perf_counter() - window["returned"]
                else:
                    started = time.perf_counter()
                    with idle_sql.sql_hooks(engine):
                        await asyncio.sleep(5)
                    window["seconds"] = time.perf_counter() - started
                    window["returned"] = time.perf_counter()
                return ProviderResult("Synthetic accepted result.", 10, 5, "internally_metered")

        service = runtime.RunService(DelayedProvider(), False, Snapshot())
        instrument(service, rec)
        run = await service.create(RunCreate(objective="Synthetic long provider window", subtasks=[
            SubtaskInput(objective="Synthetic first result"),
            SubtaskInput(objective="Synthetic dependent result", depends_on=["task-1"]),
        ]))
        started = time.perf_counter()
        await service.execute(run.id)
        view = await service.get(run.id)
        assert view.status == "succeeded"
        sql = idle_sql.snapshot().get("sql", {"count": 0, "total": 0})
        report["idle_diagnostics"].append({
            "instrumented": enabled, "observations": 1,
            "provider_seconds": window["seconds"],
            "run_seconds": time.perf_counter() - started,
            "idle_sql_count": sql["count"], "idle_sql_seconds": sql["total"],
            "idle_sql_per_second": sql["count"] / window["seconds"],
            "diagnostic_sql_hooks_enabled": True, "phase_metrics": rec.snapshot(),
            "provider_return_to_dependent_provider_seconds": window["next_provider_start_seconds"],
            "note": "Provider-window SQL includes idle claim/finalization/status queries. "
                    "Dependency latency includes result persistence, claim and context assembly.",
        })
        await engine.dispose()

    paired = {}
    for entry in report["scenarios"]:
        paired.setdefault((entry["name"], entry["size"]), {})[entry["instrumented"]] = entry
    report["instrumentation_comparison"] = [
        {"name": name, "size": size,
         "p50_change_percent": 100 * (pair[True]["seconds"]["p50"] /
                                      pair[False]["seconds"]["p50"] - 1)}
        for (name, size), pair in paired.items() if True in pair and False in pair
    ]
    # Save no fixture paths/content, environment values, SQL text or parameters.
    (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    await db.engine.dispose()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quick", action="store_true", help="Smoke test; not acceptance evidence")
    parser.add_argument("--idle-only", action="store_true",
                        help="Append traversal and 5-second idle diagnostics to an existing report")
    parser.add_argument("--only", default="",
                        help="Replace selected name:size scenarios in an existing report")
    args = parser.parse_args()
    # Override connection/provider selection even if ambient environment selects live services.
    os.environ["TEAMSWARM_PROVIDER_MODE"] = "mock"
    asyncio.run(benchmark(args.output, args.quick, args.idle_only, args.only))


if __name__ == "__main__":
    main()
