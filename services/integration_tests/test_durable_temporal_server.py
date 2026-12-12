"""Real workflows and worker crashes against the explicitly authorized local server."""

import asyncio
import hashlib
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import httpx
import pytest
from google.protobuf.descriptor import FieldDescriptor
from google.protobuf.message import Message
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from temporalio import workflow
from temporalio.api.common.v1 import (
    Header,
    Memo,
    Payload,
    SearchAttributes,
    WorkflowExecution,
    WorkflowType,
)
from temporalio.api.enums.v1 import EventType
from temporalio.api.failure.v1 import Failure
from temporalio.api.taskqueue.v1 import TaskQueue
from temporalio.api.workflowservice.v1 import (
    DeleteWorkflowExecutionRequest,
    DescribeWorkflowExecutionRequest,
    DescribeWorkflowExecutionResponse,
    SignalWorkflowExecutionRequest,
    StartWorkflowExecutionRequest,
)
from temporalio.common import SearchAttributeKey, WorkflowIDConflictPolicy, WorkflowIDReusePolicy
from temporalio.converter import decode_typed_search_attributes
from temporalio.service import RPCError, RPCStatusCode
from temporalio.worker import Replayer
from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner, SandboxRestrictions
from temporalio.workflow import NondeterminismError

from services.integration_tests import durable_process_fixture as fixture
from services.worker.durable_contracts import (
    HISTORY_EVENT_LIMIT,
    START_PROOF_SECONDS,
    WAKE_SIGNAL_NAME,
    CleanupPhase,
    CoordinatorState,
    EffectPhase,
    FinalizerPhase,
    StartPhase,
    TemporalRoute,
    WorkflowInput,
    signal_request_id,
    workflow_id_for,
)
from services.worker.temporal_transport import TEMPORAL_DATA_CONVERTER, TemporalTransport
from services.worker.workflow import RunWorkflow

STARTED = EventType.EVENT_TYPE_WORKFLOW_EXECUTION_STARTED
SIGNALLED = EventType.EVENT_TYPE_WORKFLOW_EXECUTION_SIGNALED
CONTINUED = EventType.EVENT_TYPE_WORKFLOW_EXECUTION_CONTINUED_AS_NEW
ACTIVITY = EventType.EVENT_TYPE_ACTIVITY_TASK_SCHEDULED
SENTINELS = (
    fixture.OBJECTIVE_SENTINEL, fixture.TERMINAL_SENTINEL, fixture.EFFECT_CONTENT,
    fixture.ARG_SENTINEL, "synthetic-private-attachment-9905",
    "synthetic-private-control-comment-1486",
)
ROLLBACK_BASE = b"private-synthetic-base"
DESCRIBE_SEARCH_ATTRIBUTES = ("workflow_execution_info", "search_attributes")
BUILD_IDS = SearchAttributeKey.for_keyword_list("BuildIds")


@workflow.defn(name="RunWorkflow")
class WrongFirstCommand:
    @workflow.run
    async def run(self, ignored: WorkflowInput) -> None:
        await workflow.sleep(7)


# Prepare both definitions without connecting to a server. The native test requires
# the wrong workflow to actually reach the SDK driver's nondeterminism outcome.
def replayers():
    matching = Replayer(workflows=[RunWorkflow], data_converter=TEMPORAL_DATA_CONVERTER)
    mismatched = Replayer(
        workflows=[WrongFirstCommand], data_converter=TEMPORAL_DATA_CONVERTER,
        workflow_runner=SandboxedWorkflowRunner(
            restrictions=SandboxRestrictions.default.with_passthrough_modules(__name__),
        ),
    )
    return matching, mismatched


def _assert_private_scalar(value, sentinels):
    if isinstance(value, str):
        value = value.encode()
    if isinstance(value, bytes):
        assert all(secret not in value for secret in sentinels), "private sentinel in protobuf"


def _inspect_build_ids(attributes: SearchAttributes, sentinels) -> None:
    payload = attributes.indexed_fields[BUILD_IDS.name]
    assert payload.metadata == {"encoding": b"json/plain", "type": b"KeywordList"}, (
        "Unexpected BuildIds encoding"
    )
    assert not payload.external_payloads and len(payload.data) <= 4096, "Unbounded BuildIds"
    try:
        build_ids = decode_typed_search_attributes(attributes).get(BUILD_IDS)
    except (RuntimeError, ValueError):
        raise AssertionError("Invalid BuildIds JSON") from None
    assert isinstance(build_ids, list) and len(build_ids) <= 128, "Invalid BuildIds list"
    for build_id in build_ids:
        assert isinstance(build_id, str) and build_id.isprintable(), "Invalid BuildIds entry"
        encoded = build_id.encode("utf-8")
        assert len(encoded) <= 255, "Unbounded BuildIds entry"
        _assert_private_scalar(encoded, sentinels)


def inspect_protobuf(message: Message, extra=()) -> int:
    """Scan protobuf scalars and validate payloads at their wire carriers."""
    sentinels = tuple(value.encode() for value in (*SENTINELS, *extra))
    describe = isinstance(message, DescribeWorkflowExecutionResponse)
    build_ids_path = (*DESCRIBE_SEARCH_ATTRIBUTES, "indexed_fields", BUILD_IDS.name)
    count = 0

    def visit(node, path):
        nonlocal count
        if isinstance(node, (Header, Memo)):
            assert not node.fields, "Unexpected application header or memo"
        has_search_attributes = isinstance(node, SearchAttributes) and bool(node.indexed_fields)
        if has_search_attributes:
            # Describe can include Temporal's visibility metadata even for an unversioned worker.
            assert (
                describe and path == DESCRIBE_SEARCH_ATTRIBUTES
                and set(node.indexed_fields) == {BUILD_IDS.name}
            ), "Unexpected search attributes"
        for field, value in node.ListFields():
            field_path = (*path, field.name)
            if field.type != FieldDescriptor.TYPE_MESSAGE:
                if field.label == FieldDescriptor.LABEL_REPEATED:
                    for part in value:
                        _assert_private_scalar(part, sentinels)
                else:
                    _assert_private_scalar(value, sentinels)
            elif field.message_type.GetOptions().map_entry:
                for key, item in value.items():
                    _assert_private_scalar(key, sentinels)
                    if isinstance(item, Message):
                        visit(item, (*field_path, key))
                    else:
                        _assert_private_scalar(item, sentinels)
            elif field.label == FieldDescriptor.LABEL_REPEATED:
                for item in value:
                    visit(item, field_path)
            else:
                visit(value, field_path)
        if has_search_attributes:
            _inspect_build_ids(node, sentinels)
        if isinstance(node, Payload):
            if not (describe and path == build_ids_path):
                TEMPORAL_DATA_CONVERTER.payload_converter.from_payloads([node])
            count += 1

    visit(message, ())
    return count


def assert_sanitized_application_failure(failure: Failure) -> None:
    assert failure.message == "activity_failed"
    assert failure.WhichOneof("failure_info") == "application_failure_info"
    assert failure.application_failure_info.type == "activity_failed"
    assert failure.application_failure_info.non_retryable
    assert not failure.application_failure_info.HasField("details")
    assert not failure.HasField("encoded_attributes")
    assert not failure.stack_trace


class Scenario:
    def __init__(self, fixture_case, transport, api, factory, models):
        self.case = fixture_case
        self.transport = transport
        self.api = api
        self.factory = factory
        self.models = models
        self.id = None

    @property
    def barriers(self):
        return self.case.barriers

    def start_worker(self, label="worker", *, backend="temporal"):
        process = self.case.start(label, role="worker", backend=backend)
        assert process.pid != self.case.owned.children["api"].pid
        return process

    async def wait_api(self):
        async def ready():
            api_process = self.case.owned.children["api"]
            assert api_process.poll() is None, "API child exited during startup"
            try:
                response = await self.api.get("/health/ready")
            except httpx.TransportError:
                return False
            return response.status_code == 200

        await fixture.eventually(ready, timeout=20, description="API readiness timed out")

    async def event(self, point, count=1):
        async def recorded():
            return self.barriers.count(point) >= count

        await fixture.eventually(recorded, description=f"Missing barrier event {point}")

    async def create(self, workflow_type="standard", *, tools=False):
        self.create_request = {
            "objective": fixture.OBJECTIVE_SENTINEL,
            "workflow": workflow_type,
            "workspace_root": str(self.case.workspace),
            "approve_write_tools": tools,
            "idempotency_key": str(uuid4()),
            "skills": ["workspace-coding"] if tools else [],
            "attachments": [{"filename": "private-fixture.txt", "content": SENTINELS[-2]}],
        }
        response = await self.api.post("/runs", json=self.create_request)
        assert response.status_code == 202
        self.id = response.json()["id"]
        return self.id

    async def get(self, model):
        async with self.factory() as session:
            return await session.get(model, self.id)

    async def records(self, model):
        async with self.factory() as session:
            return list(await session.scalars(select(model).where(model.run_id == self.id)))

    async def attempt(self):
        item, = await self.records(self.models.QueueItemRecord)
        async with self.factory() as session:
            return await session.get(self.models.TemporalTaskAttemptRecord, item.id)

    async def application_status(self, expected):
        async def matches():
            row = await self.get(self.models.RunRecord)
            return row if row.status == expected else None

        return await fixture.eventually(
            matches, description=f"Application did not reach {expected}",
        )

    async def closed(self, *, drained=True):
        async def complete():
            observed = await self.transport.describe_workflow(self.id)
            row = await self.get(self.models.TemporalRunRecord)
            if observed and observed.state is CoordinatorState.CLOSED:
                if not drained or row.start_phase == StartPhase.DRAINED:
                    return observed
            return None

        return await fixture.eventually(complete, timeout=85, description="Workflow did not close")

    async def history(self, run_id=None):
        return await self.transport.client.get_workflow_handle(
            workflow_id_for(self.id), run_id=run_id,
        ).fetch_history(rpc_timeout=timedelta(seconds=5))

    async def describe_rpc(self, run_id=None):
        return await self.transport.client.workflow_service.describe_workflow_execution(
            DescribeWorkflowExecutionRequest(
                namespace=self.transport.route.namespace,
                execution=WorkflowExecution(
                    workflow_id=workflow_id_for(self.id), run_id=run_id or "",
                ),
            ),
            retry=False, timeout=timedelta(seconds=5),
        )

    async def age_start_proof(self):
        # Fault injection shifts both persisted times by the same amount. It does
        # not shorten the production proof interval or simulate real retention.
        past = datetime.now(UTC) - timedelta(seconds=START_PROOF_SECONDS + 20)
        async with self.factory.begin() as session:
            row = await session.get(self.models.TemporalRunRecord, self.id)
            assert row.start_phase == StartPhase.POSSIBLY_SENT
            assert row.first_chain_uuid is None
            row.first_start_at = past
            row.start_proof_deadline = past + timedelta(seconds=START_PROOF_SECONDS)
        return past

    async def usage(self):
        return [row.total_tokens for row in await self.records(self.models.UsageRecord)]

    async def seed_rollback_receipts(self, count=2):
        task, = await self.records(self.models.TaskRecord)
        file = self.case.workspace / "rollback.txt"
        before = ROLLBACK_BASE.decode()
        receipts = []
        async with self.factory.begin() as session:
            for index in range(count):
                after = f"{fixture.EFFECT_CONTENT}-{index}"
                digest = hashlib.sha256(after.encode()).hexdigest()
                row = self.models.ToolCallRecord(
                    id=str(uuid4()), run_id=self.id, task_id=task.id, tool_name="write_file",
                    status="succeeded", result_excerpt="Synthetic saved file", result_hash=digest,
                    side_effect=True, rollback_status="pending", created_at=datetime.now(UTC)
                    + timedelta(seconds=index), rollback_json={
                        "path": file.name, "before": before, "existed": True, "after_hash": digest,
                    },
                )
                receipts.append(row.id)
                session.add(row)
                before = after
        file.write_text(before)
        return file, receipts

    async def stable_park(self):
        await self.application_status("waiting_approval")

        async def waiting():
            native = await self.describe_rpc()
            if native.pending_activities or native.pending_workflow_task.ByteSize():
                return None
            return (await self.history()).events

        first = await fixture.eventually(waiting, description="Workflow did not park")
        await asyncio.sleep(4)
        second = await waiting()
        assert second is not None and len(second) == len(first)
        timers = set()
        for event in first:
            match event.event_type:
                case EventType.EVENT_TYPE_TIMER_STARTED:
                    timers.add(event.event_id)
                case EventType.EVENT_TYPE_TIMER_FIRED:
                    timers.discard(event.timer_fired_event_attributes.started_event_id)
                case EventType.EVENT_TYPE_TIMER_CANCELED:
                    timers.discard(event.timer_canceled_event_attributes.started_event_id)
        assert not timers
        assert sum(e.event_type == ACTIVITY for e in first) == sum(
            e.event_type == ACTIVITY for e in second
        )
        return second

    async def cancel_or_reject(self, action):
        data = {"decision": "reject", "comment": SENTINELS[-1]} if action == "approval" else None
        response = await self.api.post(f"/runs/{self.id}/{action}", json=data)
        assert response.status_code == 200
        return response.json()


@pytest.fixture
async def open_case():
    import os

    marker = fixture.read_marker(os.environ, "temporal")

    async def create(case):
        from services.api.app import models

        route = TemporalRoute(marker["address"], marker["namespace"], case.queue)
        transport = await TemporalTransport.connect(route, rpc_timeout_seconds=2)
        engine = create_async_engine(case.database_url)
        client = httpx.AsyncClient(base_url=f"http://{fixture.LOOPBACK}:{case.port}",
                                   trust_env=False, timeout=1.0)
        scenario = Scenario(case, transport, client, async_sessionmaker(
            engine, expire_on_commit=False,
        ), models)
        try:
            case.start("api")
            await scenario.wait_api()
        except BaseException:
            await client.aclose()
            await engine.dispose()
            raise
        return scenario, engine

    cases = []

    async def open_scenario(script="complete", *, max_attempts=2):
        case = fixture.ApplicationCase(marker, provider_script=script, max_attempts=max_attempts)
        cases.append((case, None, None))
        scenario, engine = await create(case)
        cases[-1] = (case, scenario.api, engine)
        return scenario

    try:
        yield open_scenario
    finally:
        for case, api, engine in reversed(cases):
            try:
                await asyncio.to_thread(case.close)
            finally:
                if api:
                    await api.aclose()
                if engine:
                    await engine.dispose()


async def wait_row(case, predicate, *, timeout=70):
    async def probe():
        row = await case.get(case.models.TemporalRunRecord)
        return row if predicate(row) else None

    return await fixture.eventually(probe, timeout=timeout, description="Registration mismatch")


async def raw_start(case, *, request_id=None):
    client = case.transport.client
    return await client.workflow_service.start_workflow_execution(
        StartWorkflowExecutionRequest(
            namespace=case.transport.route.namespace, workflow_id=workflow_id_for(case.id),
            workflow_type=WorkflowType(name="RunWorkflow"),
            task_queue=TaskQueue(name=case.transport.route.task_queue),
            input=await client.data_converter.encode_wrapper([WorkflowInput(case.id)]),
            identity=client.identity, request_id=str(request_id or uuid4()),
            workflow_id_conflict_policy=WorkflowIDConflictPolicy.USE_EXISTING,
            workflow_id_reuse_policy=WorkflowIDReusePolicy.REJECT_DUPLICATE,
        ),
        retry=False, timeout=timedelta(seconds=5),
    )


async def raw_signal(case, generation, *, request_id):
    client = case.transport.client
    return await client.workflow_service.signal_workflow_execution(
        SignalWorkflowExecutionRequest(
            namespace=case.transport.route.namespace,
            workflow_execution=WorkflowExecution(workflow_id=workflow_id_for(case.id)),
            signal_name=WAKE_SIGNAL_NAME,
            input=await client.data_converter.encode_wrapper([generation]),
            identity=client.identity, request_id=str(request_id),
        ),
        retry=False, timeout=timedelta(seconds=5),
    )


async def roll_history_with_stale_signals(case, initial, generation):
    async def continued():
        current = await case.transport.describe_workflow(case.id)
        assert current is not None, "Workflow disappeared during native signal flood"
        return current if current.execution_run_uuid != initial.execution_run_uuid else None

    # One RPC at a time and at most 20 logical sends per second leave room for
    # workflow tasks to consume signals. One distinct signal per history event
    # would already meet the threshold within this request budget.
    pressure_backoffs = (0.25, 0.5, 1.0)
    async with asyncio.timeout(120):
        for index in range(HISTORY_EVENT_LIMIT):
            if index % 4 == 0 and (current := await continued()):
                return current
            request_id = uuid4()
            for attempt in range(len(pressure_backoffs) + 1):
                try:
                    await raw_signal(case, generation, request_id=request_id)
                    break
                except RPCError as error:
                    if (error.status is not RPCStatusCode.RESOURCE_EXHAUSTED
                            or attempt == len(pressure_backoffs)):
                        raise
                await asyncio.sleep(pressure_backoffs[attempt])
                if current := await continued():
                    return current
            await asyncio.sleep(0.05)

        return await fixture.eventually(
            continued, timeout=5, description="Observed stale signals never evoked Continue-As-New",
        )


async def test_admission_api_restart_and_real_start_ack_loss_refuses_closed_replacement(open_case):
    case = await open_case()
    await case.create()
    before = await case.get(case.models.TemporalRunRecord)
    assert before.start_phase == StartPhase.PENDING
    assert await case.transport.describe_workflow(case.id) is None
    old_api = case.case.owned.children["api"]
    assert await asyncio.to_thread(case.case.owned.stop, "api") == 0
    assert case.barriers.count("api_shutdown_complete") == 1
    case.case.start("api", backend="local")
    await case.wait_api()
    assert old_api.poll() is not None
    assert old_api.pid != case.case.owned.children["api"].pid
    assert (await case.api.get("/health/ready")).json()["admission_backend"] == "local"
    assert (await case.api.get(f"/runs/{case.id}/execution")).json()["backend"] == "temporal"

    case.barriers.arm("start_lose_ack")
    case.start_worker(backend="local")
    await case.event("start_ack_lost")
    await case.application_status("succeeded")
    closed = await case.closed()
    row = await case.get(case.models.TemporalRunRecord)
    assert closed.first_execution_uuid == closed.execution_run_uuid == row.first_chain_uuid
    assert case.barriers.count("start_rpc_accepted") == 1
    assert case.barriers.count("start_rpc_entered") == 1
    assert await case.usage() == [5]

    # The server may idempotently acknowledge the old UUID. A fresh request UUID
    # must exercise the closed-workflow REJECT_DUPLICATE policy independently.
    try:
        await case.transport.start(case.id)
    except RPCError as error:
        assert error.status is RPCStatusCode.ALREADY_EXISTS
    with pytest.raises(RPCError) as failure:
        await raw_start(case)
    assert failure.value.status is RPCStatusCode.ALREADY_EXISTS
    observed = await case.transport.describe_workflow(case.id)
    assert observed == closed
    history = await case.history(closed.execution_run_uuid)
    assert sum(event.event_type == STARTED for event in history.events) == 1


async def test_expired_ambiguous_start_requires_actual_negative_and_never_resends(open_case):
    case = await open_case()
    await case.create()
    case.barriers.arm("start_do_not_send")
    case.start_worker()
    await case.event("start_pre_send_fault")
    assert case.barriers.count("describe_missing") >= 1
    before = await case.get(case.models.TemporalRunRecord)
    attempts = case.barriers.count("start_transport_entered")
    await case.age_start_proof()
    case.barriers.release("start_do_not_send")
    assert await case.transport.describe_workflow(case.id) is None
    blocked = await wait_row(case, lambda row: row.start_phase == StartPhase.BLOCKED)
    assert blocked.first_chain_uuid is None
    assert blocked.namespace_uuid == before.namespace_uuid
    assert blocked.namespace_retention_seconds == before.namespace_retention_seconds
    assert blocked.start_proof_deadline - blocked.first_start_at == timedelta(
        seconds=START_PROOF_SECONDS,
    )
    reads = case.barriers.count("describe_missing")
    await case.event("describe_missing", reads + 1)
    assert case.barriers.count("start_rpc_entered") == 0
    assert case.barriers.count("start_transport_entered") == attempts
    assert case.barriers.count("provider_entered") == 0
    for path in ("trace", "trace/summary"):
        response = await case.api.get(f"/runs/{case.id}/{path}")
        assert response.status_code == 200
        assert sum(event["kind"] == "durable_execution_blocked"
                   for event in response.json()["events"]) == 1


async def test_real_positive_lookup_after_expired_initial_proof_adopts_original_chain(open_case):
    case = await open_case()
    await case.create("human_approval")
    case.barriers.arm("start_lose_ack")
    case.barriers.arm("start_hide_describe")
    case.barriers.arm("pinned_describe_drop")
    case.start_worker()
    await case.event("start_ack_lost")
    await case.event("describe_unavailable")
    actual = await case.transport.describe_workflow(case.id)
    assert actual.state is CoordinatorState.OPEN
    await case.age_start_proof()
    case.barriers.release("describe_drop")
    case.barriers.release("pinned_describe_drop")
    adopted = await wait_row(case, lambda row: row.first_chain_uuid == actual.first_execution_uuid)
    assert adopted.start_proof_deadline.replace(tzinfo=UTC) < datetime.now(UTC)
    await case.stable_park()
    assert case.barriers.count("start_rpc_entered") == 1
    await case.cancel_or_reject("cancel")
    await case.closed()


@pytest.mark.parametrize("action,with_receipts", [
    ("approval", False), ("approval", True), ("cancel", False), ("cancel", True),
])
async def test_parked_terminal_lost_native_signal_ack_rolls_back_and_drains(
    open_case, action, with_receipts,
):
    case = await open_case()
    await case.create("human_approval")
    case.start_worker()
    baseline = await case.stable_park()
    if with_receipts:
        file, ids = await case.seed_rollback_receipts()
    case.barriers.arm("signal_lose_ack")
    case.barriers.arm("signal_ack_lost")
    # Freeze SQL inspection only after the waiting coordinator consumes this wake.
    case.barriers.arm("inspect_committed")
    result = await case.cancel_or_reject(action)
    expected_status = result["status"]
    assert expected_status in {"failed", "cancelled"}
    await case.event("signal_ack_lost")
    saved = await case.get(case.models.TemporalRunRecord)
    assert saved.desired_generation == 1 and saved.delivered_generation == 0
    if with_receipts:
        assert (file.read_bytes()) != ROLLBACK_BASE
        assert case.barriers.count("rollback_entered") == 0
    # Prove raw UUID deduplication while the same native execution is still open.
    await raw_signal(case, 1, request_id=signal_request_id(case.id, 1))
    during = await case.history()
    assert sum(event.event_type == SIGNALLED for event in during.events) == 1
    assert len(during.events) > len(baseline)
    case.barriers.release("signal_ack_lost")
    case.barriers.release("inspect_committed")
    await case.closed()
    await case.application_status(expected_status)
    row = await case.get(case.models.TemporalRunRecord)
    assert row.observed_generation == row.desired_generation == 1
    assert row.coordinator_state == CoordinatorState.CLOSED
    if with_receipts:
        calls = await case.records(case.models.ToolCallRecord)
        actual = {call.id: call.rollback_status for call in calls}
        assert actual == dict.fromkeys(ids, "succeeded")
        assert file.read_bytes() == ROLLBACK_BASE
        assert case.barriers.count("rollback_after_effect") == 2
        assert row.cleanup_phase == CleanupPhase.SETTLED
    else:
        assert case.barriers.count("rollback_entered") == 0


async def test_real_signal_ack_race_leaves_newer_decision_observed(open_case):
    case = await open_case()
    await case.create("human_approval")
    case.start_worker()
    await case.stable_park()
    case.barriers.arm("signal_lose_ack")
    case.barriers.arm("signal_ack_lost")
    case.barriers.arm("inspect_committed")
    approved = await case.api.post(f"/runs/{case.id}/approval", json={"decision": "approve"})
    assert approved.status_code == 200
    await case.event("signal_ack_lost")
    cancelled = await case.cancel_or_reject("cancel")
    assert cancelled["status"] == "cancelled"
    pending = await case.get(case.models.TemporalRunRecord)
    assert (pending.desired_generation, pending.delivered_generation) == (2, 0)
    case.barriers.release("signal_ack_lost")
    case.barriers.release("inspect_committed")
    await case.closed()
    settled = await case.get(case.models.TemporalRunRecord)
    assert settled.observed_generation == settled.desired_generation == 2
    assert len(await case.records(case.models.ApprovalRecord)) == 1
    history = await case.history()
    generations = [
        TEMPORAL_DATA_CONVERTER.payload_converter.from_payloads(
            list(event.workflow_execution_signaled_event_attributes.input.payloads),
        )[0]
        for event in history.events if event.event_type == SIGNALLED
    ]
    assert generations[0] == 1 and generations.count(1) == 1
    assert all(generation in {1, 2} for generation in generations)


async def restart_after_crash(case, point):
    previous = case.case.owned.children["worker"]
    assert await asyncio.to_thread(case.case.owned.stop, "worker", crash=True) < 0
    assert previous.poll() is not None
    case.barriers.release(point)
    replacement = case.start_worker()
    assert replacement.pid != previous.pid
    await case.event("worker_connected", 2)


@pytest.mark.parametrize("kind,window", [
    (kind, window)
    for kind in ("provider", "tool", "command")
    for window in ("before_marker", "marker_committed", "after_effect")
] + [("provider", "claim_committed")])
async def test_real_task_effect_crash_window_matrix(open_case, kind, window):
    scripted = "complete" if kind == "provider" else kind
    case = await open_case(scripted)
    await case.create(tools=kind != "provider")
    point = "task_claim_committed" if window == "claim_committed" else f"{kind}_{window}"
    case.barriers.arm(point)
    case.start_worker()
    await case.event(point)
    evidence = await case.attempt()
    file = case.case.workspace / ("command.txt" if kind == "command" else "effect.txt")
    safe = kind == "provider" and window in {"claim_committed", "before_marker"}
    before = window in {"claim_committed", "before_marker"}
    assert evidence.owner and evidence.claim_epoch == 1
    if before:
        expected = EffectPhase.PRISTINE if kind == "provider" else EffectPhase.RECORDED
        assert evidence.effect_phase == expected
    else:
        assert (evidence.effect_phase, evidence.effect_kind) == (EffectPhase.ADMITTED, kind)
    assert case.barriers.count(f"{kind}_after_effect") == int(window == "after_effect")
    assert case.barriers.count(f"{kind}_entered") == int(window == "after_effect")
    if kind != "provider":
        assert file.exists() == (window == "after_effect")
        assert await case.usage() == [5]
    else:
        assert await case.usage() == []
    assert not await case.records(case.models.ArtifactRecord)
    await restart_after_crash(case, point)
    if safe:
        await case.application_status("succeeded")
        await case.closed()
        assert await case.usage() == [5]
        assert (await case.attempt()).claim_epoch > evidence.claim_epoch
        assert case.barriers.count("provider_after_effect") == 1
    else:
        await case.application_status("failed")
        await case.closed(drained=False)
        guard = await case.get(case.models.TemporalRunRecord)
        assert guard.uncertainty_code is not None
        assert case.barriers.count(f"{kind}_after_effect") == int(window == "after_effect")
        assert case.barriers.count(f"{kind}_entered") == int(window == "after_effect")
        assert await case.usage() == ([5] if kind != "provider" else [])
        assert not await case.records(case.models.ArtifactRecord)
        assert not await case.records(case.models.ToolCallRecord)
    assert case.barriers.count("start_rpc_entered") == 1


@pytest.mark.parametrize("receipt", ["provider", "tool", "command", "publication"])
@pytest.mark.parametrize("fault", ["lose_ack", "kill"])
async def test_real_task_receipt_and_publication_commit_gaps(open_case, receipt, fault):
    script = "complete" if receipt == "publication" else (
        "command" if receipt == "command" else "tool"
    )
    case = await open_case(script)
    await case.create(tools=script != "complete")
    committed = f"{receipt}_receipt_committed"
    point = f"{receipt}_lose_receipt_ack" if fault == "lose_ack" else committed
    case.barriers.arm(point)
    case.start_worker()
    await case.event(committed)
    known = await case.usage()
    assert known and all(tokens == 5 for tokens in known)
    if fault == "lose_ack":
        await case.event(f"{receipt}_receipt_ack_lost")
        await case.application_status("succeeded")
        await case.closed()
        assert len(await case.usage()) == (1 if receipt == "publication" else 2)
        calls = await case.records(case.models.ToolCallRecord)
        assert len(calls) == (0 if receipt == "publication" else 1)
    else:
        if receipt == "publication":
            assert len(await case.records(case.models.ArtifactRecord)) == 1
        if receipt in {"tool", "command"}:
            assert len(await case.records(case.models.ToolCallRecord)) == 1
        await restart_after_crash(case, point)
        if receipt == "publication":
            await case.application_status("succeeded")
            await case.closed()
            assert len(await case.records(case.models.ArtifactRecord)) == 1
        else:
            await case.application_status("failed")
            await case.closed(drained=False)
            assert (await case.get(case.models.TemporalRunRecord)).uncertainty_code is not None
        assert await case.usage() == known
    if receipt in {"tool", "command"}:
        assert case.barriers.count(f"{receipt}_after_effect") == 1


async def test_command_partial_conversation_does_not_start_fallback(open_case):
    case = await open_case("invalid_after_command")
    await case.create(tools=True)
    case.start_worker()
    await case.application_status("failed")
    await case.closed()
    assert sorted(await case.usage()) == [5, 5]
    assert case.barriers.count("provider_after_effect") == 2
    assert case.barriers.count("command_after_effect") == 1
    assert (case.case.workspace / "command.txt").read_bytes() == fixture.EFFECT_CONTENT.encode()
    assert (await case.attempt()).outer_attempt == 1
    assert not await case.records(case.models.ArtifactRecord)


async def approve(case):
    result = await case.api.post(f"/runs/{case.id}/approval", json={
        "decision": "approve", "comment": SENTINELS[-1],
    })
    assert result.status_code == 200


@pytest.mark.parametrize("window", ["before_marker", "marker_committed", "after_effect",
                                     "receipt_committed", "lose_ack"])
async def test_snapshot_crash_matrix_and_known_receipt_reuse(open_case, window):
    case = await open_case()
    await case.create("human_approval")
    case.start_worker()
    await case.stable_park()
    committed = "snapshot_receipt_committed"
    point = "snapshot_lose_receipt_ack" if window == "lose_ack" else f"snapshot_{window}"
    case.barriers.arm(point)
    await approve(case)
    await case.event(committed if window == "lose_ack" else point)
    effect = case.case.workspace / "snapshot-cycles"
    state = await case.get(case.models.TemporalRunRecord)
    assert effect.exists() == (window in {"after_effect", "receipt_committed", "lose_ack"})
    if window == "before_marker":
        assert state.finalizer_phase == FinalizerPhase.PREPARED and state.finalizer_owner
    if window in {"marker_committed", "after_effect"}:
        assert state.finalizer_phase == FinalizerPhase.ADMITTED and state.finalizer_owner
        assert not await case.records(case.models.VersionRecord)
    if window == "receipt_committed":
        version, = await case.records(case.models.VersionRecord)
        assert version.id == state.finalizer_target_uuid and state.finalizer_phase == "settled"
    if window != "lose_ack":
        await restart_after_crash(case, point)
    else:
        await case.event("snapshot_receipt_ack_lost")
    safe = window in {"before_marker", "receipt_committed", "lose_ack"}
    await case.application_status("succeeded" if safe else "failed")
    await case.closed(drained=safe)
    if safe:
        assert len(await case.records(case.models.VersionRecord)) == 1
    else:
        assert (await case.get(case.models.TemporalRunRecord)).uncertainty_code is not None
        assert not await case.records(case.models.VersionRecord)
    if window != "marker_committed":
        assert effect.read_text().splitlines() == ["2"]
    else:
        assert not effect.exists()


@pytest.mark.parametrize("ordinal", [1, 2])
@pytest.mark.parametrize("window", ["before_marker", "marker_committed", "after_effect",
                                     "receipt_committed", "lose_ack"])
async def test_each_rollback_receipt_has_its_own_native_crash_matrix(open_case, ordinal, window):
    case = await open_case()
    await case.create("human_approval")
    case.start_worker()
    await case.stable_park()
    file, ids = await case.seed_rollback_receipts()
    point = (f"rollback_lose_receipt_ack_{ordinal}" if window == "lose_ack"
             else f"rollback_{window}_{ordinal}")
    case.barriers.arm(point)
    await case.cancel_or_reject("cancel")
    observed_event = "rollback_receipt_ack_lost" if window == "lose_ack" else f"rollback_{window}"
    await case.event(observed_event, 1 if window == "lose_ack" else ordinal)
    state = await case.get(case.models.TemporalRunRecord)
    committed = {receipt.id: receipt.rollback_status for receipt in
                 await case.records(case.models.ToolCallRecord)}
    if window != "lose_ack":
        assert state.finalizer_target_uuid == ids[-ordinal]
        prior = "succeeded" if ordinal == 2 or window == "receipt_committed" else "pending"
        assert committed[ids[-1]] == prior
        assert committed[ids[-ordinal]] == (
            "succeeded" if window == "receipt_committed" else "pending"
        )
        expected_effects = ordinal if window in {"after_effect", "receipt_committed"} else (
            ordinal - 1
        )
        assert case.barriers.count("rollback_after_effect") == expected_effects
        await restart_after_crash(case, point)
    safe = window in {"before_marker", "receipt_committed", "lose_ack"}
    await case.closed(drained=safe)
    await case.application_status("cancelled")
    final = {receipt.id: receipt.rollback_status for receipt in
             await case.records(case.models.ToolCallRecord)}
    if safe:
        assert file.read_bytes() == ROLLBACK_BASE
        assert final == dict.fromkeys(ids, "succeeded")
        assert case.barriers.count("rollback_after_effect") == 2
    else:
        row = await case.get(case.models.TemporalRunRecord)
        assert row.cleanup_phase == CleanupPhase.UNCERTAIN
        assert final == committed
        assert case.barriers.count("rollback_after_effect") == expected_effects


@pytest.mark.parametrize("kind", ["provider", "tool", "command", "snapshot", "rollback"])
async def test_terminal_decision_fences_live_owner_and_preserves_late_known_evidence(
    open_case, kind,
):
    script = kind if kind in {"tool", "command"} else "complete"
    case = await open_case(script)
    late_finalizer = kind in {"snapshot", "rollback"}
    workflow_type = "human_approval" if late_finalizer else "standard"
    await case.create(workflow_type, tools=kind in {"tool", "command"})
    point = f"{kind}_after_effect"
    case.barriers.arm(point)
    old_worker = case.start_worker()

    if late_finalizer:
        await case.stable_park()
        if kind == "snapshot":
            await approve(case)
        else:
            await case.seed_rollback_receipts()
            await case.cancel_or_reject("cancel")
    await case.event(point)
    known = await case.usage()
    case.start_worker("peer")
    await case.event("worker_connected", 2)
    assert old_worker.poll() is None
    if kind != "rollback":
        await case.cancel_or_reject("cancel")
    status = (await case.api.get(f"/runs/{case.id}/execution")).json()
    assert status["application_status"] == "cancelled"
    assert status["temporal"]["live_owners"] == 1
    assert case.barriers.count(point) == 1
    assert (await case.transport.describe_workflow(case.id)).state == CoordinatorState.OPEN

    case.barriers.release(point)
    await case.closed(drained=kind == "rollback")
    await case.application_status("cancelled")
    final = await case.usage()
    assert all(tokens == 5 for tokens in final)
    assert len(final) == len(known) + (kind == "provider")
    if kind in {"provider", "tool", "command"}:
        row = await case.get(case.models.TemporalRunRecord)
        assert row.uncertainty_code == "conversation_outcome_unknown"
        assert not await case.records(case.models.ArtifactRecord)
    if kind == "snapshot":
        assert len(await case.records(case.models.VersionRecord)) == 1
        assert (await case.get(case.models.TemporalRunRecord)).cleanup_phase == CleanupPhase.BLOCKED
    if kind == "rollback":
        assert case.barriers.count(point) == 2
    elif kind in {"tool", "command"}:
        assert case.barriers.count(point) == 1
        assert len(await case.records(case.models.ToolCallRecord)) == 1


async def test_graceful_worker_shutdown_drains_provider_receipt_without_new_admission(open_case):
    case = await open_case()
    await case.create()
    case.barriers.arm("provider_after_effect")
    worker = case.start_worker()
    await case.event("provider_after_effect")
    assert await case.usage() == []
    assert (await case.attempt()).effect_phase == EffectPhase.ADMITTED
    stopping = asyncio.create_task(asyncio.to_thread(case.case.owned.stop, "worker"))
    try:
        await asyncio.sleep(0.5)
        assert worker.poll() is None, "Graceful shutdown skipped active executor"
    finally:
        case.barriers.release("provider_after_effect")
        assert await stopping == 0
    assert await case.usage() == [5]
    new = case.start_worker()
    assert new.pid != worker.pid
    await case.closed(drained=False)
    assert case.barriers.count("provider_after_effect") == 1
    assert await case.usage() == [5]


async def test_recursive_native_failure_cancellation_and_pending_heartbeat_privacy(open_case):
    case = await open_case()
    await case.create()
    case.barriers.arm("inspect_private_failure")
    case.barriers.arm("provider_after_effect")
    case.start_worker()
    await case.event("inspect_failure_injected")
    await case.event("provider_after_effect")

    async def pending_heartbeat():
        response = await case.describe_rpc()
        pending = [item for item in response.pending_activities
                   if item.last_heartbeat_time.ByteSize()]
        return response if pending else None

    response = await fixture.eventually(
        pending_heartbeat, timeout=16, description="No actual pending activity heartbeat reported",
    )
    for activity in response.pending_activities:
        assert not activity.heartbeat_details.payloads
    inspect_protobuf(response, (str(case.case.workspace),))
    await case.cancel_or_reject("cancel")
    handle = case.transport.client.get_workflow_handle(workflow_id_for(case.id))
    await handle.cancel(rpc_timeout=timedelta(seconds=5))
    await asyncio.sleep(1)
    case.barriers.release("provider_after_effect")
    closed = await case.closed(drained=False)
    history = await case.history(closed.execution_run_uuid)
    failure_count = injected_failure_count = payload_count = 0
    for event in history.events:
        payload_count += inspect_protobuf(event, (str(case.case.workspace),))
        if event.event_type == EventType.EVENT_TYPE_ACTIVITY_TASK_FAILED:
            failure_count += 1
            failure = event.activity_task_failed_event_attributes.failure
            assert not failure.stack_trace
            if failure.application_failure_info.non_retryable:
                assert_sanitized_application_failure(failure)
                injected_failure_count += 1
    assert payload_count > 0 and failure_count >= 1
    assert injected_failure_count == 1
    assert any(event.event_type == EventType.EVENT_TYPE_WORKFLOW_EXECUTION_CANCELED
               for event in history.events)


async def test_three_native_provider_receipts_fit_one_outer_attempt_with_two_tools(open_case):
    case = await open_case("two_tools", max_attempts=1)
    await case.create(tools=True)
    case.start_worker()
    await case.application_status("succeeded")
    await case.closed()
    attempt = await case.attempt()
    assert (attempt.attempt_cap, attempt.outer_attempt, attempt.inner_step) == (1, 1, 5)
    assert await case.usage() == [5, 5, 5]
    assert case.barriers.count("provider_after_effect") == 3
    assert case.barriers.count("tool_after_effect") == 2
    assert len(await case.records(case.models.ToolCallRecord)) == 2


@pytest.mark.parametrize("latched", [False, True])
async def test_owned_history_deletion_fault_after_start_cannot_replace_chain(open_case, latched):
    case = await open_case()
    await case.create("human_approval")
    if not latched:
        case.barriers.arm("pinned_describe_drop")
        case.barriers.arm("start_lose_ack")
        case.barriers.arm("start_hide_describe")
    case.start_worker()
    if latched:
        await case.stable_park()
        case.barriers.arm("describe_drop")
    else:
        await case.event("start_ack_lost")
    execution = await case.transport.describe_workflow(case.id)
    assert execution and execution.state == CoordinatorState.OPEN
    if not latched:
        await case.age_start_proof()
    client = case.transport.client
    handle = client.get_workflow_handle(
        workflow_id_for(case.id), run_id=execution.execution_run_uuid,
    )
    await handle.terminate(rpc_timeout=timedelta(seconds=5))
    retained = await case.transport.describe_workflow(case.id)
    assert retained.state == CoordinatorState.CLOSED
    assert retained.first_execution_uuid == execution.first_execution_uuid
    await client.workflow_service.delete_workflow_execution(
        DeleteWorkflowExecutionRequest(
            namespace=case.transport.route.namespace,
            workflow_execution=WorkflowExecution(
                workflow_id=workflow_id_for(case.id), run_id=execution.execution_run_uuid,
            ),
        ),
        retry=False, timeout=timedelta(seconds=5),
    )

    async def forgotten():
        return await case.transport.describe_workflow(case.id) is None

    await fixture.eventually(forgotten, description="Owned native deletion did not remove lookup")
    case.barriers.release("describe_drop")
    case.barriers.release("pinned_describe_drop")
    if latched:
        row = await wait_row(case, lambda row: row.uncertainty_code == "coordinator_missing")
        assert row.start_phase == StartPhase.ACKNOWLEDGED
        assert row.coordinator_state == CoordinatorState.MISSING
        assert row.first_chain_uuid == execution.first_execution_uuid
    else:
        row = await wait_row(case, lambda row: row.start_phase == StartPhase.BLOCKED)
        assert row.first_chain_uuid is None
    assert case.barriers.count("start_rpc_entered") == 1
    assert await case.transport.describe_workflow(case.id) is None


async def test_stale_native_signals_roll_history_and_every_history_replays(open_case):
    from services.api.app.durable_state import lock_registration, request_wake, sql_now
    from services.api.app.queue_scheduler import run_session

    case = await open_case()
    await case.create("human_approval")
    case.start_worker()
    await case.stable_park()
    initial = await case.transport.describe_workflow(case.id)
    # Inject a committed SQL wake without approving the parked human gate. The
    # flood below uses the actual observed generation, not a future generation.
    async with run_session(case.factory, case.id) as session:
        row = await lock_registration(session, case.id)
        generation = request_wake(row, await sql_now(session))
        await session.commit()
    assert generation == 1
    await wait_row(case, lambda row: row.observed_generation == generation)
    await case.stable_park()
    old_inspects = case.barriers.count("inspect_committed")

    duplicate = str(uuid4())
    await raw_signal(case, generation, request_id=duplicate)
    await raw_signal(case, generation, request_id=duplicate)
    history = await case.history(initial.execution_run_uuid)
    assert sum(event.event_type == SIGNALLED for event in history.events) == 2
    assert case.barriers.count("inspect_committed") == old_inspects

    case.barriers.arm("continued_inspect_entered")
    current = await roll_history_with_stale_signals(case, initial, generation)

    assert current.first_execution_uuid == initial.first_execution_uuid
    assert (await case.get(case.models.TemporalRunRecord)).desired_generation == generation
    assert not await case.records(case.models.ApprovalRecord)
    await case.event("continued_inspect_entered")
    await case.cancel_or_reject("approval")
    assert len(await case.records(case.models.ApprovalRecord)) == 1
    assert (await case.get(case.models.TemporalRunRecord)).desired_generation == 2
    case.barriers.release("continued_inspect_entered")
    final = await case.closed()
    effect_count = case.barriers.count("provider_after_effect")
    assert effect_count == 1

    replayer, mismatch = replayers()
    run_id = initial.execution_run_uuid
    seen = set()
    event_total = payload_total = 0
    while run_id:
        assert run_id not in seen
        seen.add(run_id)
        history = await case.history(run_id)
        assert sum(event.event_type == STARTED for event in history.events) == 1
        event_total += len(history.events)
        payload_total += sum(inspect_protobuf(event, (str(case.case.workspace),))
                             for event in history.events)
        await replayer.replay_workflow(history)
        if run_id == initial.execution_run_uuid:
            with pytest.raises(NondeterminismError):
                await mismatch.replay_workflow(history)
        links = [
            event.workflow_execution_continued_as_new_event_attributes.new_execution_run_id
            for event in history.events if event.event_type == CONTINUED
        ]
        assert len(links) <= 1
        if not links:
            assert run_id == final.execution_run_uuid
        run_id = links[0] if links else None
    assert len(seen) >= 2 and event_total >= HISTORY_EVENT_LIMIT
    assert payload_total > len(seen)
    assert case.barriers.count("provider_after_effect") == effect_count


async def test_two_workers_share_admission_and_open_use_existing_is_one_chain(open_case):
    case = await open_case()
    await case.create("human_approval")
    duplicate = await case.api.post("/runs", json=case.create_request)
    assert duplicate.status_code == 202 and duplicate.json()["id"] == case.id
    assert len(await case.records(case.models.QueueItemRecord)) == 1
    case.barriers.arm("provider_after_effect")
    worker = case.start_worker()
    peer = case.start_worker("peer")
    await case.event("worker_connected", 2)
    await case.event("provider_after_effect")
    initial = await case.transport.describe_workflow(case.id)
    assert initial.state == CoordinatorState.OPEN
    # A freshly identified raw Start necessarily exercises open-ID USE_EXISTING.
    duplicate_start = await raw_start(case)
    assert duplicate_start.run_id == initial.execution_run_uuid
    assert await case.transport.describe_workflow(case.id) == initial
    assert worker.pid != peer.pid
    assert case.barriers.count("start_transport_entered") == 1
    assert case.barriers.count("start_rpc_accepted") == 1
    case.barriers.release("provider_after_effect")
    await case.stable_park()
    await case.cancel_or_reject("cancel")
    retired = await case.closed()
    assert retired.first_execution_uuid == initial.execution_run_uuid
    assert await case.usage() == [5]


async def test_successful_old_wake_ack_cannot_ack_newer_control_generation(open_case):
    case = await open_case()
    await case.create("human_approval")
    case.start_worker()
    await case.stable_park()
    case.barriers.arm("signal_sent_1")
    case.barriers.arm("signal_before_send_2")
    case.barriers.arm("inspect_committed")
    await approve(case)
    await case.event("signal_sent")
    await case.cancel_or_reject("cancel")
    pending = await case.get(case.models.TemporalRunRecord)
    assert (pending.desired_generation, pending.delivered_generation) == (2, 0)
    case.barriers.release("signal_sent_1")
    await case.event("signal_before_send", 2)
    separated = await case.get(case.models.TemporalRunRecord)
    assert (separated.desired_generation, separated.delivered_generation) == (2, 1)
    case.barriers.release("signal_before_send_2")
    await case.event("signal_sent", 2)
    case.barriers.release("inspect_committed")
    await case.closed()
    completed = await case.get(case.models.TemporalRunRecord)
    assert completed.observed_generation == completed.desired_generation == 2
