from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import event

from services.api.app import chat, main, runtime
from services.api.app.models import ChatMessageRecord, ChatRecord, ProjectRecord, TraceEventRecord
from services.api.tests import test_api

api_client = test_api.api_client


@pytest.mark.asyncio
async def test_progress_and_summary_are_bounded_column_reads(api_client):
    created = await api_client.post("/runs", json={"objective": "Synthetic objective " * 500})
    run_id = created.json()["id"]
    await main.service._jobs[run_id]
    timestamp = datetime.now(UTC)
    async with runtime.SessionLocal() as session:
        for i in range(210):
            session.add(
                TraceEventRecord(
                    run_id=run_id,
                    kind="task_settled",
                    message="x" * 4000,
                    metadata_json={"large": "y" * 20000},
                    created_at=timestamp + timedelta(seconds=i),
                )
            )
        session.add(TraceEventRecord(run_id=run_id, kind="context_manifest", message="excluded"))
        await session.commit()
    sql = []
    engine = runtime.SessionLocal.kw["bind"]

    def capture(conn, cursor, statement, parameters, context, executemany):
        sql.append(statement.lower())

    event.listen(engine.sync_engine, "before_cursor_execute", capture)
    try:
        progress = await api_client.get(f"/runs/{run_id}/progress")
        summary = await api_client.get(f"/runs/{run_id}/trace/summary?limit=7")
    finally:
        event.remove(engine.sync_engine, "before_cursor_execute", capture)
    assert progress.status_code == summary.status_code == 200
    state = progress.json()
    assert state["status"] == "succeeded"
    assert "objective" not in state and "final_output" not in state
    assert all(
        set(task) == {"id", "status", "workflow_revision", "queue_status", "worker_id"}
        for task in state["tasks"]
    )
    assert all(
        "objective" not in query
        and "final_output" not in query
        and "attachments" not in query
        and "metadata_json" not in query
        for query in sql
    )
    assert any("sum(usage_events.total_tokens)" in query for query in sql)
    assert len(sql) == 6  # progress: run/tasks/aggregate; summary: existence/count/page
    usage = (await api_client.get(f"/runs/{run_id}/usage")).json()
    assert state["usage"]["consumed_tokens"] == usage["consumed_tokens"]
    assert state["usage"]["consumed_cost_usd"] == usage["consumed_cost_usd"]
    assert len((await api_client.get(f"/runs/{run_id}/trace/summary")).json()["events"]) == 50
    assert (
        len((await api_client.get(f"/runs/{run_id}/trace/summary?limit=200")).json()["events"])
        == 200
    )
    page = summary.json()
    assert page["truncated"] and page["total_events"] >= 210
    assert len(page["events"]) == 7 and len(summary.content) < 6000
    assert all(len(item["message"]) <= 500 and "metadata" not in item for item in page["events"])
    assert [item["timestamp"] for item in page["events"]] == sorted(
        item["timestamp"] for item in page["events"]
    )
    assert not {"cache_grants", "context_manifests", "versions"} & page.keys()
    # Repeated snapshots pick up late commits, even those with older event timestamps.
    async with runtime.SessionLocal() as session:
        session.add(
            TraceEventRecord(
                run_id=run_id,
                kind="run_succeeded",
                message="late commit",
                created_at=timestamp + timedelta(seconds=208, microseconds=500000),
            )
        )
        await session.commit()
    after = (await api_client.get(f"/runs/{run_id}/trace/summary?limit=7")).json()
    assert after["total_events"] == page["total_events"] + 1
    assert any(item["message"] == "late commit" for item in after["events"])
    assert [item["timestamp"] for item in after["events"]] == sorted(
        item["timestamp"] for item in after["events"]
    )
    assert len((await api_client.get(f"/runs/{run_id}/trace")).json()["events"]) > 210


@pytest.mark.asyncio
async def test_summary_empty_and_limits_unknown_ids(api_client, monkeypatch):
    monkeypatch.setattr(main.service, "inline_worker_enabled", False)
    created = await api_client.post("/runs", json={"objective": "Synthetic run"})
    run_id = created.json()["id"]
    summary = (await api_client.get(f"/runs/{run_id}/trace/summary")).json()
    assert summary["total_events"] >= 1 and not summary["truncated"]
    progress = (await api_client.get(f"/runs/{run_id}/progress")).json()
    assert progress["status"] == "pending" and progress["usage"]["consumed_tokens"] == 0
    async with runtime.SessionLocal() as session:
        from sqlalchemy import delete

        await session.execute(delete(TraceEventRecord).where(TraceEventRecord.run_id == run_id))
        await session.commit()
    assert (await api_client.get(f"/runs/{run_id}/trace/summary")).json()["events"] == []
    for path in ["progress", "trace/summary"]:
        assert (await api_client.get(f"/runs/missing/{path}")).status_code == 404
    for limit in ["0", "201", "abc"]:
        assert (
            await api_client.get(f"/runs/{run_id}/trace/summary?limit={limit}")
        ).status_code == 422


@pytest.mark.asyncio
async def test_chat_paging_is_opt_in_and_validated(api_client, tmp_path):
    main.chat_service.context_builder.allowed_roots = [tmp_path]
    async with chat.SessionLocal() as session:
        project = ProjectRecord(name="synthetic", directory=str(tmp_path))
        session.add(project)
        await session.flush()
        record = ChatRecord(project_id=project.id, title="history")
        session.add(record)
        await session.flush()
        chat_id = record.id
        at = datetime.now(UTC)
        session.add_all(
            [
                ChatMessageRecord(
                    chat_id=chat_id,
                    role="user",
                    content=f"m{i}",
                    created_at=at + timedelta(seconds=i),
                )
                for i in range(60)
            ]
        )
        await session.commit()
    full = (await api_client.get(f"/chats/{chat_id}")).json()
    assert len(full["messages"]) == 60 and "has_more" not in full and "next_before" not in full
    latest = (await api_client.get(f"/chats/{chat_id}?message_limit=50")).json()
    assert len(latest["messages"]) == 50 and latest["has_more"]
    older = (
        await api_client.get(
            f"/chats/{chat_id}", params={"message_limit": 50, "before": latest["next_before"]}
        )
    ).json()
    assert len(older["messages"]) == 10 and not older["has_more"]
    assert [m["id"] for m in older["messages"] + latest["messages"]] == [
        m["id"] for m in full["messages"]
    ]
    sent = await api_client.post(
        f"/chats/{chat_id}/messages?message_limit=2", json={"content": "hello"}
    )
    assert sent.status_code == 200 and len(sent.json()["messages"]) == 2 and sent.json()["has_more"]
    legacy = await api_client.post(f"/chats/{chat_id}/messages", json={"content": "again"})
    assert legacy.status_code == 200 and len(legacy.json()["messages"]) == 64
    for query in ["message_limit=0", "message_limit=201", "before=bad"]:
        assert (await api_client.get(f"/chats/{chat_id}?{query}")).status_code == 422
    assert (await api_client.get("/chats/missing?message_limit=2")).status_code == 404
    assert (
        await api_client.post("/chats/missing/messages?message_limit=2", json={"content": "hello"})
    ).status_code == 404
    assert (
        await api_client.post(
            f"/chats/{chat_id}/messages?message_limit=0", json={"content": "hello"}
        )
    ).status_code == 422
