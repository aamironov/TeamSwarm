import asyncio
import base64
import binascii
import codecs
import hashlib
import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import and_, or_, select

from .attachments import render_attachments
from .background import BoundedExecutor
from .config import get_settings
from .db import SessionLocal
from .models import ChatMessageRecord, ChatRecord, ProjectRecord
from .providers import ModelProvider, get_provider
from .routing import route_task
from .runtime import close_service, service_operation
from .schemas import (
    ChatCreate,
    ChatMessageInput,
    ChatMessageView,
    ChatView,
    ProjectCreate,
    ProjectView,
)


@dataclass(frozen=True)
class ProjectContext:
    text: str
    content_hash: str


@dataclass(frozen=True)
class ChatPage:
    view: ChatView
    has_more: bool = False
    next_before: str | None = None


class ProjectContextBuilder:
    """Build a bounded, read-only project context from allowlisted directories."""

    ignored_directories = {".git", ".next", ".venv", "node_modules", "__pycache__"}
    preferred_files = (
        "README.md",
        "ARCHITECTURE.md",
        "AGENTS.md",
        "pyproject.toml",
        "package.json",
    )

    def __init__(self, allowed_roots: list[Path] | None = None) -> None:
        self.allowed_roots = allowed_roots or get_settings().project_roots()

    def resolve_directory(self, directory: str) -> Path:
        candidate = Path(directory).expanduser().resolve()
        if not candidate.is_dir():
            raise ValueError("Project directory does not exist or is not a directory.")
        if not any(candidate.is_relative_to(root) for root in self.allowed_roots):
            raise ValueError("Project directory is outside TEAMSWARM_PROJECT_CONTEXT_ROOTS.")
        return candidate

    def build(self, directory: str) -> ProjectContext:
        root = self.resolve_directory(directory)
        files = self._file_index(root)
        snippets = []
        for filename in self.preferred_files:
            path = root / filename
            if path.is_file():
                content = self._read_reference(path)
                snippets.append(f"--- {filename} ---\n{content}")
        manifest = "\n".join(files)
        reference_files = "\n\n".join(snippets) or "(none found)"
        text = (
            f"Project directory: {root}\n\nProject file manifest:\n{manifest or '(empty)'}"
            f"\n\nProject reference files:\n{reference_files}"
        )
        return ProjectContext(
            text=text[:12_000],
            content_hash=hashlib.sha256(text.encode()).hexdigest(),
        )

    @staticmethod
    def _read_reference(path: Path) -> str:
        # Four bytes per character suffices for a 2,000-character UTF-8 prefix.
        # Incremental decoding avoids a replacement character for a cut codepoint.
        with path.open("rb") as reference:
            data = reference.read(8_000)
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        text = decoder.decode(data, final=len(data) < 8_000)
        # Match Path.read_text universal-newline behavior before the character cap.
        return text.replace("\r\n", "\n").replace("\r", "\n")[:2_000]

    def _file_index(self, root: Path) -> list[str]:
        paths: list[str] = []
        for current, directories, filenames in os.walk(root):
            directories[:] = [item for item in directories if item not in self.ignored_directories]
            for filename in filenames:
                relative = (Path(current) / filename).relative_to(root)
                paths.append(str(relative))
                if len(paths) >= 120:
                    return sorted(paths)
        return sorted(paths)


class ChatService:
    def __init__(
        self,
        provider: ModelProvider | None = None,
        context_builder: ProjectContextBuilder | None = None,
    ) -> None:
        self._closed = False
        self._close_task = None
        self._operations = {}
        self._owns_provider = provider is None
        self.provider = provider or get_provider()
        self.context_builder = context_builder or ProjectContextBuilder()
        self._context_executor = BoundedExecutor(max_workers=2, max_pending=16)
        self._shutdown_grace_seconds = get_settings().task_timeout_seconds

    aclose = close_service

    async def _drain_and_close(self):
        jobs = tuple(self._operations)
        if jobs:
            _, pending = await asyncio.wait(jobs, timeout=self._shutdown_grace_seconds)
            for job in pending:
                job.cancel()
            await asyncio.gather(*jobs, return_exceptions=True)
        try:
            await self._context_executor.aclose()
        finally:
            if self._owns_provider:
                await self.provider.aclose()

    async def create_project(self, request: ProjectCreate) -> ProjectView:
        directory = str(self.context_builder.resolve_directory(request.directory))
        async with SessionLocal() as session:
            existing = await session.scalar(
                select(ProjectRecord).where(ProjectRecord.directory == directory)
            )
            if existing:
                return self._project_view(existing)
            project = ProjectRecord(name=request.name or Path(directory).name, directory=directory)
            session.add(project)
            await session.commit()
            await session.refresh(project)
            return self._project_view(project)

    async def list_projects(self) -> list[ProjectView]:
        async with SessionLocal() as session:
            projects = list((await session.scalars(select(ProjectRecord))).all())
            return [self._project_view(project) for project in projects]

    async def create_chat(self, request: ChatCreate) -> ChatView:
        async with SessionLocal() as session:
            if await session.get(ProjectRecord, request.project_id) is None:
                raise KeyError(request.project_id)
            chat = ChatRecord(project_id=request.project_id, title=request.title)
            session.add(chat)
            await session.commit()
            await session.refresh(chat)
            return self._chat_view(chat, [])

    async def list_chats(self, project_id: str) -> list[ChatView]:
        async with SessionLocal() as session:
            if await session.get(ProjectRecord, project_id) is None:
                raise KeyError(project_id)
            chats = list(
                (
                    await session.scalars(
                        select(ChatRecord).where(ChatRecord.project_id == project_id)
                    )
                ).all()
            )
            return [self._chat_view(chat, []) for chat in chats]

    async def get_chat(self, chat_id: str) -> ChatView:
        async with SessionLocal() as session:
            chat = await session.get(ChatRecord, chat_id)
            if chat is None:
                raise KeyError(chat_id)
            messages = list(
                (
                    await session.scalars(
                        select(ChatMessageRecord)
                        .where(ChatMessageRecord.chat_id == chat_id)
                        .order_by(ChatMessageRecord.created_at, ChatMessageRecord.id)
                    )
                ).all()
            )
            return self._chat_view(chat, messages)

    @staticmethod
    def _validate_limit(limit: int) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 200:
            raise ValueError("Message limit must be in 1..200.")

    @staticmethod
    def _decode_cursor(chat_id: str, before: str) -> tuple[datetime, str]:
        try:
            if not isinstance(before, str) or not 1 <= len(before) <= 1_024:
                raise ValueError
            raw = base64.b64decode(before, altchars=b"-_", validate=True)
            payload = json.loads(raw)
            if (
                not isinstance(payload, dict)
                or set(payload) != {"v", "chat", "at", "id"}
                or type(payload["v"]) is not int
                or payload["v"] != 1
                or payload["chat"] != chat_id
                or not isinstance(payload["id"], str)
                or not 1 <= len(payload["id"]) <= 36
                or not isinstance(payload["at"], str)
            ):
                raise ValueError
            return datetime.fromisoformat(payload["at"]), payload["id"]
        except (ValueError, TypeError, binascii.Error, UnicodeDecodeError) as exc:
            raise ValueError("Invalid chat history cursor.") from exc

    @staticmethod
    def _encode_cursor(chat_id: str, message: ChatMessageRecord) -> str:
        payload = {"v": 1, "chat": chat_id, "at": message.created_at.isoformat(), "id": message.id}
        return base64.urlsafe_b64encode(
            json.dumps(payload, separators=(",", ":")).encode()
        ).decode()

    async def get_chat_page(
        self, chat_id: str, *, limit: int = 50, before: str | None = None
    ) -> ChatPage:
        """Read a bounded newest-first page, presented in chronological order."""
        self._validate_limit(limit)
        anchor = self._decode_cursor(chat_id, before) if before is not None else None
        async with SessionLocal() as session:
            chat = await session.get(ChatRecord, chat_id)
            if chat is None:
                raise KeyError(chat_id)
            statement = select(ChatMessageRecord).where(ChatMessageRecord.chat_id == chat_id)
            if anchor is not None:
                timestamp, message_id = anchor
                statement = statement.where(
                    or_(
                        ChatMessageRecord.created_at < timestamp,
                        and_(
                            ChatMessageRecord.created_at == timestamp,
                            ChatMessageRecord.id < message_id,
                        ),
                    )
                )
            messages = list(
                (
                    await session.scalars(
                        statement.order_by(
                            ChatMessageRecord.created_at.desc(), ChatMessageRecord.id.desc()
                        ).limit(limit + 1)
                    )
                ).all()
            )
            has_more = len(messages) > limit
            messages = messages[:limit]
            cursor = self._encode_cursor(chat_id, messages[-1]) if has_more else None
            return ChatPage(self._chat_view(chat, list(reversed(messages))), has_more, cursor)

    @service_operation
    async def send_message(self, chat_id: str, request: ChatMessageInput) -> ChatView:
        await self._send_message(chat_id, request)
        return await self.get_chat(chat_id)

    @service_operation
    async def send_message_page(
        self, chat_id: str, request: ChatMessageInput, *, message_limit: int = 50
    ) -> ChatPage:
        self._validate_limit(message_limit)
        await self._send_message(chat_id, request)
        return await self.get_chat_page(chat_id, limit=message_limit)

    async def _send_message(self, chat_id: str, request: ChatMessageInput) -> None:
        attachment_text, attachment_metadata = render_attachments(request.attachments)
        async with SessionLocal() as session:
            chat = await session.get(ChatRecord, chat_id)
            if chat is None:
                raise KeyError(chat_id)
            project = await session.get(ProjectRecord, chat.project_id)
            if project is None:
                raise KeyError(chat.project_id)
            history = list(
                (
                    await session.scalars(
                        select(ChatMessageRecord)
                        .where(ChatMessageRecord.chat_id == chat_id)
                        .order_by(ChatMessageRecord.created_at.desc(), ChatMessageRecord.id.desc())
                        .limit(16)
                    )
                ).all()
            )
            history.reverse()
            session.add(
                ChatMessageRecord(
                    chat_id=chat_id,
                    role="user",
                    content=request.content,
                    attachments=attachment_metadata,
                )
            )
            await session.commit()

        context = await self._context_executor.run(self.context_builder.build, project.directory)
        prompt_context = f"{context.text}\n\nATTACHED FILES:\n{attachment_text or '(none)'}"
        prompt_hash = hashlib.sha256(prompt_context.encode()).hexdigest()
        route = route_task(get_settings(), request.model_profile, len(prompt_context))
        prompt = self._render_prompt(context, history, request.content, attachment_text)
        result = await self.provider.generate(prompt, route.model)

        async with SessionLocal() as session:
            chat = await session.get(ChatRecord, chat_id)
            if chat is None:
                raise KeyError(chat_id)
            session.add(
                ChatMessageRecord(
                    chat_id=chat_id,
                    role="assistant",
                    content=result.text,
                    model=route.model,
                    context_hash=prompt_hash,
                    input_tokens=result.input_tokens,
                    output_tokens=result.output_tokens,
                )
            )
            chat.updated_at = datetime.now(UTC)
            await session.commit()

    @staticmethod
    def _render_prompt(
        context: ProjectContext,
        history: list[ChatMessageRecord] | list[ChatMessageView],
        message: str,
        attachment_text: str,
    ) -> str:
        transcript = "\n".join(f"{item.role.upper()}: {item.content}" for item in history[-16:])
        return (
            "You are a TeamSwarm project assistant. Use the bounded project context and chat "
            "history. If the context is insufficient, say so.\n\n"
            f"PROJECT CONTEXT:\n{context.text}\n\nCHAT HISTORY:\n{transcript or '(none)'}"
            f"\n\nATTACHED FILES:\n{attachment_text or '(none)'}"
            f"\n\nUSER: {message}\nASSISTANT:"
        )

    @staticmethod
    def _project_view(project: ProjectRecord) -> ProjectView:
        return ProjectView(
            id=project.id,
            name=project.name,
            directory=project.directory,
            created_at=project.created_at,
        )

    @staticmethod
    def _chat_view(chat: ChatRecord, messages: list[ChatMessageRecord]) -> ChatView:
        return ChatView(
            id=chat.id,
            project_id=chat.project_id,
            title=chat.title,
            created_at=chat.created_at,
            updated_at=chat.updated_at,
            messages=[
                ChatMessageView(
                    id=message.id,
                    role=message.role,
                    content=message.content,
                    model=message.model,
                    context_hash=message.context_hash,
                    attachments=message.attachments or [],
                    created_at=message.created_at,
                )
                for message in messages
            ],
        )
