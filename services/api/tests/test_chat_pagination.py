import asyncio
import base64
import io
import json
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import pytest_asyncio
from sqlalchemy import event, insert
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from services.api.app import chat as chat_module
from services.api.app.chat import ChatService, ProjectContextBuilder
from services.api.app.db import Base
from services.api.app.models import ChatMessageRecord
from services.api.app.schemas import ChatCreate, ChatMessageInput, ProjectCreate
from services.api.tests.test_chat import ChatProvider


@pytest_asyncio.fixture
async def chat_fixture(monkeypatch, tmp_path):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'pagination.db'}")
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    monkeypatch.setattr(chat_module, "SessionLocal", factory)
    provider = ChatProvider()
    service = ChatService(provider, ProjectContextBuilder([tmp_path]))
    project = await service.create_project(ProjectCreate(directory=str(tmp_path)))
    chat = await service.create_chat(ChatCreate(project_id=project.id))
    try:
        yield service, provider, chat, factory
    finally:
        await service.aclose()
        await engine.dispose()


async def seed(factory, chat_id, count, *, tied=False):
    start = datetime(2020, 1, 1, tzinfo=UTC)
    async with factory() as session:
        await session.execute(
            insert(ChatMessageRecord),
            [
                {
                    "id": f"{index:036d}",
                    "chat_id": chat_id,
                    "role": "user",
                    "content": f"synthetic message {index:05d}",
                    "created_at": start if tied else start + timedelta(seconds=index),
                }
                for index in range(count)
            ],
        )
        await session.commit()


@pytest.mark.asyncio
async def test_long_history_bounds_prompt_and_paged_send_materialization(chat_fixture):
    service, provider, chat, factory = chat_fixture
    await seed(factory, chat.id, 10_000)
    loaded = []

    def loaded_message(message, context):
        loaded.append(message.id)

    event.listen(ChatMessageRecord, "load", loaded_message)
    try:
        result = await service.send_message_page(
            chat.id, ChatMessageInput(content="current unique request"), message_limit=50
        )
    finally:
        event.remove(ChatMessageRecord, "load", loaded_message)
    assert len(loaded) == 16 + 51  # Prompt plus the page's lookahead row only.
    assert len(result.view.messages) == 50
    assert result.has_more and result.next_before
    prompt = provider.prompts[-1]
    assert "synthetic message 09983" not in prompt
    offsets = [prompt.index(f"synthetic message {index:05d}") for index in range(9984, 10000)]
    assert offsets == sorted(offsets)
    assert prompt.count("current unique request") == 1
    complete = await service.get_chat(chat.id)
    assert len(complete.messages) == 10_002
    page_bytes = len(result.view.model_dump_json().encode())
    full_bytes = len(complete.model_dump_json().encode())
    assert page_bytes < full_bytes / 100
    print(f"synthetic-chat rows=10002 full_bytes={full_bytes} page50_bytes={page_bytes}")


@pytest.mark.asyncio
async def test_equal_timestamp_pages_are_complete_stable_and_chat_bound(chat_fixture):
    service, _, chat, factory = chat_fixture
    await seed(factory, chat.id, 103, tied=True)
    cursor = None
    pages = []
    while True:
        page = await service.get_chat_page(chat.id, limit=17, before=cursor)
        ids = [message.id for message in page.view.messages]
        assert ids == sorted(ids)
        pages.insert(0, ids)
        if not page.has_more:
            assert page.next_before is None
            break
        assert page.next_before != cursor
        cursor = page.next_before
    assert [item for page_ids in pages for item in page_ids] == [f"{i:036d}" for i in range(103)]
    other = await service.create_chat(ChatCreate(project_id=chat.project_id))
    with pytest.raises(ValueError, match="cursor"):
        await service.get_chat_page(other.id, before=cursor)


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [0, -1, 201, True, 1.5, "50", None])
async def test_page_limits_rejected_before_send(chat_fixture, limit):
    service, provider, chat, _ = chat_fixture
    with pytest.raises(ValueError, match="limit"):
        await service.get_chat_page(chat.id, limit=limit)
    with pytest.raises(ValueError, match="limit"):
        await service.send_message_page(
            chat.id, ChatMessageInput(content="unused"), message_limit=limit
        )
    assert not provider.prompts
    assert not (await service.get_chat(chat.id)).messages


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cursor",
    [
        "",
        "bad!",
        "e30=",
        "W10=",
        "x" * 1025,
        base64.urlsafe_b64encode(
            json.dumps({"v": 1, "chat": "x", "at": "invalid", "id": "x"}).encode()
        ).decode(),
    ],
)
async def test_malformed_cursor(chat_fixture, cursor):
    service, _, chat, _ = chat_fixture
    with pytest.raises(ValueError, match="cursor"):
        await service.get_chat_page(chat.id, before=cursor)


@pytest.mark.asyncio
async def test_empty_page_unknown_chat_and_legacy_send_complete(chat_fixture):
    service, _, chat, factory = chat_fixture
    page = await service.get_chat_page(chat.id, limit=1)
    assert not page.view.messages and not page.has_more and page.next_before is None
    with pytest.raises(KeyError):
        await service.get_chat_page("unknown")
    await seed(factory, chat.id, 203)
    view = await service.send_message(chat.id, ChatMessageInput(content="legacy request"))
    assert len(view.messages) == 205
    assert set(view.model_dump()) == {
        "id",
        "project_id",
        "title",
        "created_at",
        "updated_at",
        "messages",
    }


@pytest.mark.parametrize(
    "content", ["😀" * 3000, "a" * 1999 + "😀" * 3000, "漢" * 3000, "short", ""]
)
def test_reference_reads_bound_bytes_and_preserve_unicode(monkeypatch, content):
    class TrackedFile(io.BytesIO):
        def read(self, size=-1):
            assert size == 8000
            return super().read(size)

    monkeypatch.setattr(Path, "open", lambda *args, **kwargs: TrackedFile(content.encode()))
    assert ProjectContextBuilder._read_reference(Path("synthetic")) == content[:2000]


def test_reference_cut_codepoint_is_not_replaced(monkeypatch):
    data = b"a" * 7999 + "😀".encode()
    monkeypatch.setattr(Path, "open", lambda *args, **kwargs: io.BytesIO(data))
    assert ProjectContextBuilder._read_reference(Path("synthetic")) == "a" * 2000


@pytest.mark.asyncio
async def test_full_context_build_is_offloaded_and_shutdown_drains(chat_fixture, monkeypatch):
    service, _, chat, _ = chat_fixture
    started, release = threading.Event(), threading.Event()
    original = service.context_builder.build
    loop_thread = threading.get_ident()

    def slow_build(directory):
        assert threading.get_ident() != loop_thread
        started.set()
        assert release.wait(5)
        return original(directory)

    monkeypatch.setattr(service.context_builder, "build", slow_build)
    task = asyncio.create_task(
        service.send_message_page(chat.id, ChatMessageInput(content="hello"))
    )
    try:
        async with asyncio.timeout(3):
            while not started.is_set():
                await asyncio.sleep(0.001)
            # An unrelated DB read can complete while the filesystem thread is blocked.
            assert (await service.get_chat_page(chat.id)).view.messages[0].content == "hello"
            close = asyncio.create_task(service.aclose())
            await asyncio.sleep(0.01)
            assert not close.done()
            release.set()
            await close
            await task
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "changes",
    [
        {"at": "not-a-timestamp"},
        {"id": ""},
        {"id": 123},
        {"v": True},
        {"v": 2},
        {"extra": 1},
        {"at": None},
    ],
)
async def test_invalid_cursor_payload(chat_fixture, changes):
    service, _, chat, _ = chat_fixture
    payload = {"v": 1, "chat": chat.id, "at": "2020-01-01T00:00:00", "id": "x"}
    payload.update(changes)
    cursor = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode()
    with pytest.raises(ValueError, match="cursor"):
        await service.get_chat_page(chat.id, before=cursor)


@pytest.mark.asyncio
async def test_tied_timestamp_prompt_order_and_paged_attachment_provenance(chat_fixture):
    service, provider, chat, factory = chat_fixture
    await seed(factory, chat.id, 30, tied=True)
    result = await service.send_message_page(
        chat.id,
        ChatMessageInput(
            content="attached request",
            attachments=[{"filename": "synthetic.txt", "content": "synthetic text"}],
        ),
        message_limit=2,
    )
    prompt = provider.prompts[-1]
    assert "synthetic message 00013" not in prompt
    offsets = [prompt.index(f"synthetic message {i:05d}") for i in range(14, 30)]
    assert offsets == sorted(offsets)
    assert prompt.count("attached request") == 1
    assert "synthetic.txt" in prompt and "synthetic text" in prompt
    user, assistant = result.view.messages
    assert user.attachments[0].filename == "synthetic.txt"
    assert len(user.attachments[0].content_hash) == 64
    assert assistant.context_hash


@pytest.mark.parametrize("separator", ["\r\n", "\r"])
def test_reference_preserves_universal_newline_semantics(monkeypatch, separator):
    content = separator.join(["synthetic"] * 2000)

    class TrackedFile(io.BytesIO):
        def read(self, size=-1):
            assert size == 8000
            return super().read(size)

    monkeypatch.setattr(Path, "open", lambda *args, **kwargs: TrackedFile(content.encode()))
    assert (
        ProjectContextBuilder._read_reference(Path("synthetic"))
        == content.replace("\r\n", "\n").replace("\r", "\n")[:2000]
    )
