import asyncio
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, Response, status
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.exc import SQLAlchemyError

from . import db
from .chat import ChatService
from .config import get_settings
from .db import init_db
from .providers import get_model_catalog
from .runtime import RunService
from .schemas import (
    ApprovalInput,
    ChatCreate,
    ChatMessageInput,
    ChatPageView,
    ChatView,
    DatabaseReadiness,
    ModelCatalog,
    ProjectCreate,
    ProjectView,
    ReplayView,
    RunCreate,
    RunExecutionView,
    RunProgress,
    RunQueueView,
    RunView,
    SkillView,
    TokenUsageWindow,
    TraceSummary,
    TraceView,
    UsageSummary,
)
from .skills import SkillCatalog

service = RunService()
chat_service = ChatService()


@asynccontextmanager
async def lifespan(_: FastAPI):
    global service, chat_service
    if service._closed:
        service = RunService()
    if chat_service._closed:
        chat_service = ChatService()
    # Only the application's pool belongs to this lifespan. Session factories
    # injected into services may bind externally owned engines.
    application_engine = db.engine

    async def close_resources():
        errors = await asyncio.gather(
            service.aclose(), chat_service.aclose(), return_exceptions=True
        )
        # Writers and their cancellation cleanup must finish before pool teardown.
        try:
            await application_engine.dispose()
        except BaseException as error:
            errors.append(error)
        return errors

    try:
        await init_db()
        yield
    finally:
        # Finish every cleanup even if startup, one close, or the awaiter fails.
        cleanup = asyncio.create_task(close_resources())
        cancelled = False
        while not cleanup.done():
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                cancelled = True
        errors = cleanup.result()
        if cancelled:
            raise asyncio.CancelledError
        for error in errors:
            if isinstance(error, BaseException):
                raise error


app = FastAPI(title="TeamSwarm MVP", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[get_settings().api_cors_origin],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "provider_mode": get_settings().provider_mode}


@app.get(
    "/health/ready", response_model=DatabaseReadiness,
    responses={503: {"model": DatabaseReadiness}},
)
async def health_ready(response: Response) -> DatabaseReadiness:
    readiness = await service.readiness()
    if readiness.database == "unavailable":
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return readiness


@app.get("/models", response_model=ModelCatalog)
async def get_models() -> ModelCatalog:
    return ModelCatalog(
        active_provider=get_settings().provider_mode,
        models=[model.__dict__ for model in await get_model_catalog()],
    )


@app.get("/skills", response_model=list[SkillView])
async def get_skills() -> list[SkillView]:
    skills = SkillCatalog(get_settings().skills_paths()).discover()
    return [
        SkillView(
            name=skill.name,
            description=skill.description,
            content_hash=skill.content_hash,
            allowed_tools=list(skill.allowed_tools),
        )
        for skill in skills
    ]


@app.get("/usage/last-24-hours", response_model=TokenUsageWindow)
async def get_usage_last_24_hours() -> TokenUsageWindow:
    return await service.usage_last_24_hours()


@app.get("/projects", response_model=list[ProjectView])
async def list_projects() -> list[ProjectView]:
    return await chat_service.list_projects()


@app.post("/projects", response_model=ProjectView, status_code=status.HTTP_201_CREATED)
async def create_project(request: ProjectCreate) -> ProjectView:
    try:
        return await chat_service.create_project(request)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/projects/{project_id}/chats", response_model=list[ChatView])
async def list_chats(project_id: str) -> list[ChatView]:
    try:
        return await chat_service.list_chats(project_id)
    except KeyError as error:
        raise HTTPException(status_code=404, detail="Project not found") from error


@app.post("/chats", response_model=ChatView, status_code=status.HTTP_201_CREATED)
async def create_chat(request: ChatCreate) -> ChatView:
    try:
        return await chat_service.create_chat(request)
    except KeyError as error:
        raise HTTPException(status_code=404, detail="Project not found") from error


@app.get("/chats/{chat_id}", response_model=ChatPageView | ChatView)
async def get_chat(
    chat_id: str,
    message_limit: Annotated[int | None, Query(ge=1, le=200)] = None,
    before: Annotated[str | None, Query(max_length=1024)] = None,
) -> ChatPageView | ChatView:
    try:
        if message_limit is not None or before is not None:
            page = await chat_service.get_chat_page(
                chat_id, limit=message_limit or 50, before=before
            )
            return ChatPageView(
                **page.view.model_dump(), has_more=page.has_more, next_before=page.next_before
            )
        return await chat_service.get_chat(chat_id)
    except KeyError as error:
        raise HTTPException(status_code=404, detail="Chat not found") from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/chats/{chat_id}/messages", response_model=ChatPageView | ChatView)
async def send_chat_message(
    chat_id: str, request: ChatMessageInput,
    message_limit: Annotated[int | None, Query(ge=1, le=200)] = None,
) -> ChatPageView | ChatView:
    try:
        if message_limit is not None:
            page = await chat_service.send_message_page(
                chat_id, request, message_limit=message_limit
            )
            return ChatPageView(
                **page.view.model_dump(), has_more=page.has_more, next_before=page.next_before
            )
        return await chat_service.send_message(chat_id, request)
    except KeyError as error:
        raise HTTPException(status_code=404, detail="Chat or project not found") from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/runs", response_model=RunView, status_code=status.HTTP_202_ACCEPTED)
async def create_run(request: RunCreate) -> RunView:
    try:
        return await service.create(request)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/runs/{run_id}", response_model=RunView)
async def get_run(run_id: str) -> RunView:
    try:
        return await service.get(run_id)
    except KeyError as error:
        raise HTTPException(status_code=404, detail="Run not found") from error


@app.get("/runs/{run_id}/progress", response_model=RunProgress)
async def get_run_progress(run_id: str) -> RunProgress:
    try:
        return await service.progress(run_id)
    except KeyError as error:
        raise HTTPException(status_code=404, detail="Run not found") from error


@app.get("/runs/{run_id}/trace/summary", response_model=TraceSummary)
async def get_trace_summary(
    run_id: str, limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> TraceSummary:
    try:
        return await service.trace_summary(run_id, limit=limit)
    except KeyError as error:
        raise HTTPException(status_code=404, detail="Run not found") from error


@app.get("/runs/{run_id}/execution", response_model=RunExecutionView)
async def get_run_execution(run_id: str) -> RunExecutionView:
    try:
        return await service.execution(run_id)
    except KeyError as error:
        raise HTTPException(status_code=404, detail="Run not found") from error
    except (SQLAlchemyError, OSError, TimeoutError) as error:
        raise HTTPException(status_code=503, detail="Database unavailable") from error


@app.get("/runs/{run_id}/queue", response_model=RunQueueView)
async def get_run_queue(run_id: str) -> RunQueueView:
    try:
        return await service.queue(run_id)
    except KeyError as error:
        raise HTTPException(status_code=404, detail="Run not found") from error


@app.get("/runs/{run_id}/replay", response_model=ReplayView)
async def get_run_replay(run_id: str) -> ReplayView:
    try:
        return await service.replay(run_id)
    except KeyError as error:
        raise HTTPException(status_code=404, detail="Run not found") from error


@app.post("/runs/{run_id}/cancel", response_model=RunView)
async def cancel_run(run_id: str) -> RunView:
    try:
        return await service.cancel(run_id)
    except KeyError as error:
        raise HTTPException(status_code=404, detail="Run not found") from error


@app.post("/runs/{run_id}/approval", response_model=RunView)
async def decide_run_approval(run_id: str, request: ApprovalInput) -> RunView:
    try:
        return await service.decide_approval(run_id, request)
    except KeyError as error:
        raise HTTPException(status_code=404, detail="Run not found") from error
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


@app.get("/runs/{run_id}/trace", response_model=TraceView)
async def get_trace(run_id: str) -> TraceView:
    try:
        return await service.trace(run_id)
    except KeyError as error:
        raise HTTPException(status_code=404, detail="Run not found") from error


@app.get("/runs/{run_id}/usage", response_model=UsageSummary)
async def get_usage(run_id: str) -> UsageSummary:
    try:
        return await service.usage(run_id)
    except KeyError as error:
        raise HTTPException(status_code=404, detail="Run not found") from error


@app.get("/runs/{run_id}/events")
async def get_events(run_id: str) -> Response:
    try:
        trace = await service.trace(run_id)
    except KeyError as error:
        raise HTTPException(status_code=404, detail="Run not found") from error
    lines = "".join(
        f"event: {event.kind}\ndata: {event.model_dump_json()}\n\n" for event in trace.events
    )
    return Response(lines, media_type="text/event-stream")
