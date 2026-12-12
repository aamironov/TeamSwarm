import asyncio
from collections import deque
from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace

import pytest
import pytest_asyncio
from temporalio import workflow
from temporalio.api.common.v1 import Payloads
from temporalio.api.failure.v1 import ActivityFailureInfo, CanceledFailureInfo, Failure
from temporalio.bridge.proto.activity_result import ActivityResolution, Success
from temporalio.bridge.proto.activity_result import Failure as FailedActivity
from temporalio.bridge.proto.workflow_activation import (
    CancelWorkflow,
    FireTimer,
    InitializeWorkflow,
    ResolveActivity,
    SignalWorkflow,
    WorkflowActivation,
    WorkflowActivationJob,
)
from temporalio.exceptions import ActivityError, RetryState
from temporalio.worker import WorkflowInstanceDetails
from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner
from temporalio.worker.workflow_sandbox._runner import _fake_info

from services.worker.durable_contracts import (
    ADVANCE_ACTIVITY_NAME,
    HEARTBEAT_TIMEOUT_SECONDS,
    HISTORY_EVENT_LIMIT,
    HISTORY_TURN_LIMIT,
    INSPECT_ACTIVITY_NAME,
    MAX_GENERATION,
    WAIT_BACKOFF_SECONDS,
    AdvanceRequest,
    AdvanceResult,
    AdvanceStatus,
    AdvanceTarget,
    InspectRequest,
    InspectResult,
    InspectStatus,
    TargetKind,
    TimeoutClass,
    WorkflowInput,
    workflow_id_for,
)
from services.worker.temporal_transport import TEMPORAL_DATA_CONVERTER
from services.worker.workflow import RunWorkflow

RUN = "10000000-0000-4000-8000-000000000001"
FIRST = "10000000-0000-4000-8000-000000000002"
CURRENT = "10000000-0000-4000-8000-000000000003"
TASKS = tuple(
    AdvanceTarget(TargetKind.TASK, f"10000000-0000-4000-8000-00000000000{n}", 2, timeout)
    for n, timeout in enumerate(
        (TimeoutClass.TASK_1H, TimeoutClass.TASK_2H, TimeoutClass.TASK_24H), 4
    )
)
FINALIZER = AdvanceTarget(TargetKind.ROLLBACK, TASKS[0].target_uuid, 3, TimeoutClass.FINALIZER_5M)


class Continued(BaseException):
    pass


class WorkflowDriver:
    def __init__(self, monkeypatch, inspections=(), advances=()):
        self.inspections = deque(inspections)
        self.advances = deque(advances)
        self.coordinator = RunWorkflow()
        self.history = 0
        self.suggested = False
        self.in_flight = 0
        self.high_water = 0
        self.calls = []
        self.waits = []
        self.continuations = []
        self.parked = asyncio.Event()
        self.activation = asyncio.Event()
        self.info = SimpleNamespace(
            workflow_id=workflow_id_for(RUN),
            first_execution_run_id=FIRST,
            run_id=CURRENT,
            get_current_history_length=lambda: self.history,
            is_continue_as_new_suggested=lambda: self.suggested,
        )
        monkeypatch.setattr(workflow, "info", lambda: self.info)
        monkeypatch.setattr(workflow, "execute_activity", self.execute_activity)
        monkeypatch.setattr(workflow, "wait_condition", self.wait_condition)
        monkeypatch.setattr(workflow, "continue_as_new", self.continue_as_new)
        monkeypatch.setattr(workflow, "all_handlers_finished", lambda: True)

    async def execute_activity(self, name, request, **kwargs):
        self.calls.append((name, request, kwargs))
        if name == INSPECT_ACTIVITY_NAME:
            result = self.inspections.popleft()
            if callable(result):
                result = result()
            if isinstance(result, Exception):
                raise result
            return result
        assert name == ADVANCE_ACTIVITY_NAME
        self.in_flight += 1
        self.high_water = max(self.high_water, self.in_flight)
        try:
            result = self.advances.popleft()
            if callable(result):
                return await result()
            if isinstance(result, Exception):
                raise result
            return result
        finally:
            self.in_flight -= 1

    async def wait_condition(self, predicate, *, timeout=None):
        self.waits.append(timeout)
        if predicate():
            return
        if timeout is not None:
            raise TimeoutError
        self.parked.set()
        while not predicate():
            await self.activation.wait()
            self.activation.clear()

    def continue_as_new(self, arg):
        assert self.in_flight == 0
        self.continuations.append(arg)
        raise Continued

    async def run(self):
        await self.coordinator.run(WorkflowInput(RUN))

    def signal(self, generation):
        self.coordinator.wake(generation)
        self.activation.set()


def _inspect(status, observed=0, targets=()):
    return InspectResult(status, observed, targets)


def _activity_failure():
    return ActivityError(
        "activity_failed",
        scheduled_event_id=1,
        started_event_id=2,
        identity="",
        activity_type="",
        activity_id="",
        retry_state=RetryState.MAXIMUM_ATTEMPTS_REACHED,
    )


async def test_sdk_prepares_real_workflow_in_sandbox():
    definition = workflow._Definition.must_from_class(RunWorkflow)
    assert definition.arg_types == [WorkflowInput]
    assert definition.signals["wake"].arg_types == [int]
    SandboxedWorkflowRunner().prepare_workflow(definition)


@pytest_asyncio.fixture
async def sandbox_activate():
    instance = SandboxedWorkflowRunner().create_instance(
        WorkflowInstanceDetails(
            payload_converter_class=TEMPORAL_DATA_CONVERTER.payload_converter_class,
            failure_converter_class=TEMPORAL_DATA_CONVERTER.failure_converter_class,
            interceptor_classes=[],
            defn=workflow._Definition.must_from_class(RunWorkflow),
            info=replace(
                _fake_info,
                workflow_id=workflow_id_for(RUN),
                run_id=CURRENT,
                first_execution_run_id=FIRST,
            ),
            randomness_seed=1,
            extern_functions={},
            disable_eager_activity_execution=False,
            worker_level_failure_exception_types=[],
            last_completion_result=Payloads(),
            last_failure=None,
        )
    )

    def activate(*jobs, history_length=10):
        result = instance.activate(
            WorkflowActivation(
                run_id=CURRENT,
                jobs=jobs,
                history_length=history_length,
            )
        )
        assert result.HasField("successful"), result.failed
        return result.successful.commands

    return activate


def _initialize():
    return WorkflowActivationJob(
        initialize_workflow=InitializeWorkflow(
            arguments=TEMPORAL_DATA_CONVERTER.payload_converter.to_payloads([WorkflowInput(RUN)]),
        )
    )


def _complete_activity(seq, value):
    payload = TEMPORAL_DATA_CONVERTER.payload_converter.to_payload(value)
    return WorkflowActivationJob(
        resolve_activity=ResolveActivity(
            seq=seq,
            result=ActivityResolution(completed=Success(result=payload)),
        )
    )


def _cancelled_activity(seq):
    failure = Failure(
        activity_failure_info=ActivityFailureInfo(
            retry_state=RetryState.MAXIMUM_ATTEMPTS_REACHED.value,
        ),
        cause=Failure(canceled_failure_info=CanceledFailureInfo()),
    )
    return WorkflowActivationJob(
        resolve_activity=ResolveActivity(
            seq=seq,
            result=ActivityResolution(failed=FailedActivity(failure=failure)),
        )
    )


def _wake(generation):
    return WorkflowActivationJob(
        signal_workflow=SignalWorkflow(
            signal_name="wake",
            input=TEMPORAL_DATA_CONVERTER.payload_converter.to_payloads([generation]),
        )
    )


async def test_sdk_sandbox_activations_use_production_converter(sandbox_activate):
    converter = TEMPORAL_DATA_CONVERTER.payload_converter
    first_commands = sandbox_activate(_initialize())
    assert len(first_commands) == 1
    inspect = first_commands[0].schedule_activity
    assert inspect.activity_type == INSPECT_ACTIVITY_NAME
    assert converter.from_payloads(inspect.arguments, [InspectRequest]) == [
        InspectRequest(RUN, FIRST),
    ]
    ready_commands = sandbox_activate(
        _complete_activity(inspect.seq, _inspect(InspectStatus.READY, targets=TASKS))
    )
    assert len(ready_commands) == 3
    advances = [command.schedule_activity for command in ready_commands]
    assert all(advance.activity_type == ADVANCE_ACTIVITY_NAME for advance in advances)
    for advance, target in zip(advances, TASKS, strict=True):
        assert converter.from_payloads(advance.arguments, [AdvanceRequest]) == [
            AdvanceRequest(RUN, FIRST, target.kind, target.target_uuid, target.revision),
        ]
    progressed = AdvanceResult(AdvanceStatus.PROGRESSED)
    assert not sandbox_activate(_complete_activity(advances[0].seq, progressed))
    new_commands = sandbox_activate(
        *(_complete_activity(advance.seq, progressed) for advance in advances[1:])
    )
    assert len(new_commands) == 1
    post_advance_inspect = new_commands[0].schedule_activity
    assert post_advance_inspect.activity_type == INSPECT_ACTIVITY_NAME
    assert not sandbox_activate(
        _complete_activity(post_advance_inspect.seq, _inspect(InspectStatus.APPROVAL, 3))
    )
    assert not sandbox_activate(_wake(3), history_length=HISTORY_EVENT_LIMIT - 1)
    continue_commands = sandbox_activate(_wake(2), history_length=HISTORY_EVENT_LIMIT)
    assert len(continue_commands) == 1
    continued = continue_commands[0].continue_as_new_workflow_execution
    assert converter.from_payloads(continued.arguments, [WorkflowInput]) == [WorkflowInput(RUN)]


async def test_sdk_self_cancelled_inspect_backs_off_and_reinspects_sql(sandbox_activate):
    (initial,) = sandbox_activate(_initialize())
    (waiting,) = sandbox_activate(_cancelled_activity(initial.schedule_activity.seq))
    assert waiting.HasField("start_timer"), waiting
    assert waiting.start_timer.start_to_fire_timeout.ToTimedelta() == timedelta(
        seconds=WAIT_BACKOFF_SECONDS[0]
    )

    (retry,) = sandbox_activate(
        WorkflowActivationJob(fire_timer=FireTimer(seq=waiting.start_timer.seq))
    )
    assert retry.schedule_activity.activity_type == INSPECT_ACTIVITY_NAME
    (closed,) = sandbox_activate(
        _complete_activity(retry.schedule_activity.seq, _inspect(InspectStatus.TERMINAL))
    )
    assert closed.HasField("complete_workflow_execution")


async def test_sdk_self_cancelled_advance_drains_live_siblings_before_reinspect(sandbox_activate):
    (initial,) = sandbox_activate(_initialize())
    advances = sandbox_activate(
        _complete_activity(
            initial.schedule_activity.seq, _inspect(InspectStatus.READY, targets=TASKS)
        )
    )
    assert len(advances) == 3
    cancelled, first_sibling, second_sibling = (
        command.schedule_activity.seq for command in advances
    )
    assert not sandbox_activate(_cancelled_activity(cancelled))
    progressed = AdvanceResult(AdvanceStatus.PROGRESSED)
    assert not sandbox_activate(_complete_activity(first_sibling, progressed))
    (retry,) = sandbox_activate(_complete_activity(second_sibling, progressed))
    assert retry.schedule_activity.activity_type == INSPECT_ACTIVITY_NAME
    (closed,) = sandbox_activate(
        _complete_activity(retry.schedule_activity.seq, _inspect(InspectStatus.TERMINAL))
    )
    assert closed.HasField("complete_workflow_execution")


@pytest.mark.parametrize("cancel_during_advance", [False, True])
async def test_sdk_explicit_workflow_cancel_propagates(sandbox_activate, cancel_during_advance):
    (pending,) = sandbox_activate(_initialize())
    if cancel_during_advance:
        (pending,) = sandbox_activate(
            _complete_activity(
                pending.schedule_activity.seq, _inspect(InspectStatus.READY, targets=(TASKS[0],))
            )
        )
    seq = pending.schedule_activity.seq
    (cancel_request,) = sandbox_activate(WorkflowActivationJob(cancel_workflow=CancelWorkflow()))
    assert cancel_request.HasField("request_cancel_activity"), cancel_request
    assert cancel_request.request_cancel_activity.seq == seq
    (closed,) = sandbox_activate(_cancelled_activity(seq))
    assert closed.HasField("cancel_workflow_execution"), closed


async def test_named_fanout_executor_keeps_exact_targets_and_bounded_retry_options(monkeypatch):
    started = asyncio.Event()
    finish = asyncio.Event()

    async def advance():
        if driver.in_flight == 3:
            started.set()
        await finish.wait()
        return AdvanceResult(AdvanceStatus.PROGRESSED)

    driver = WorkflowDriver(
        monkeypatch,
        [_inspect(InspectStatus.READY, targets=TASKS), _inspect(InspectStatus.TERMINAL)],
        [advance] * 3,
    )
    task = asyncio.create_task(driver.run())
    await asyncio.wait_for(started.wait(), 1)
    assert driver.high_water == 3
    finish.set()
    await task

    inspect_call, *advance_calls, terminal_call = driver.calls
    assert inspect_call == terminal_call
    assert inspect_call[:2] == (INSPECT_ACTIVITY_NAME, InspectRequest(RUN, FIRST))
    inspect_options = inspect_call[2]
    assert inspect_options["result_type"] is InspectResult
    assert inspect_options["start_to_close_timeout"] == timedelta(seconds=10)
    assert "heartbeat_timeout" not in inspect_options
    policy = inspect_options["retry_policy"]
    assert policy.maximum_attempts == 3
    assert policy.initial_interval == timedelta(seconds=1)
    assert policy.maximum_interval == timedelta(seconds=2)
    assert policy.backoff_coefficient == 2
    for (name, request, options), target in zip(advance_calls, TASKS, strict=True):
        assert name == ADVANCE_ACTIVITY_NAME
        assert request == AdvanceRequest(
            RUN, FIRST, target.kind, target.target_uuid, target.revision
        )
        assert options["result_type"] is AdvanceResult
        assert options["start_to_close_timeout"] == timedelta(seconds=target.timeout)
        assert options["heartbeat_timeout"] == timedelta(seconds=HEARTBEAT_TIMEOUT_SECONDS)
        assert options["retry_policy"].maximum_attempts == 2
        assert options["retry_policy"].initial_interval == timedelta(seconds=1)
        assert options["retry_policy"].maximum_interval == timedelta(seconds=1)
        assert "schedule_to_start_timeout" not in options
    assert not driver.waits


@pytest.mark.parametrize(
    "status", [AdvanceStatus.STALE, AdvanceStatus.TERMINAL, AdvanceStatus.BLOCKED]
)
async def test_finalizer_runs_exclusively_and_rechecks_sql_after_result(monkeypatch, status):
    driver = WorkflowDriver(
        monkeypatch,
        [_inspect(InspectStatus.READY, targets=(FINALIZER,)), _inspect(InspectStatus.BLOCKED)],
        [AdvanceResult(status)],
    )
    await driver.run()
    assert len(driver.calls) == 3 and driver.high_water == 1
    name, request, options = driver.calls[1]
    assert name == ADVANCE_ACTIVITY_NAME
    assert request == AdvanceRequest(RUN, FIRST, FINALIZER.kind, FINALIZER.target_uuid, 3)
    assert options["start_to_close_timeout"] == timedelta(minutes=5)
    assert not driver.waits


async def test_inspect_and_advance_failures_and_sql_waits_share_capped_backoff(monkeypatch):
    driver = WorkflowDriver(
        monkeypatch,
        [
            _activity_failure(),
            _inspect(InspectStatus.READY, targets=(TASKS[0],)),
            *[_inspect(InspectStatus.WAITING)] * 6,
            _inspect(InspectStatus.READY, targets=(TASKS[0],)),
            _inspect(InspectStatus.WAITING),
            _inspect(InspectStatus.TERMINAL),
        ],
        [_activity_failure(), AdvanceResult(AdvanceStatus.REUSED)],
    )
    await driver.run()
    assert [int(delay.total_seconds()) for delay in driver.waits] == [
        *WAIT_BACKOFF_SECONDS,
        30,
        30,
        1,
    ]
    assert driver.high_water == 1


async def test_approval_wait_only_rechecks_sql_on_new_generation(monkeypatch):
    driver = WorkflowDriver(
        monkeypatch,
        [
            _inspect(InspectStatus.APPROVAL, observed=5),
            _inspect(InspectStatus.TERMINAL, observed=6),
        ],
    )
    driver.signal(4)
    task = asyncio.create_task(driver.run())
    await asyncio.wait_for(driver.parked.wait(), 1)
    for stale in (4, 5, 4, 5):
        driver.signal(stale)
        await asyncio.sleep(0)
    assert len(driver.calls) == 1
    assert driver.waits == [None]
    assert not task.done()
    driver.signal(6)
    await task
    assert len(driver.calls) == 2
    assert all(name == INSPECT_ACTIVITY_NAME for name, _, _ in driver.calls)


async def test_early_signal_racing_inspect_rechecks_immediately_once(monkeypatch):
    def inspection_raced_with_decision():
        driver.signal(7)
        return _inspect(InspectStatus.APPROVAL, observed=6)

    driver = WorkflowDriver(
        monkeypatch,
        [
            inspection_raced_with_decision,
            _inspect(InspectStatus.APPROVAL, observed=6),
            _inspect(InspectStatus.TERMINAL, observed=8),
        ],
    )
    task = asyncio.create_task(driver.run())
    await asyncio.wait_for(driver.parked.wait(), 1)
    assert len(driver.calls) == 2
    assert driver.waits == [None, None]
    driver.signal(8)
    await task


@pytest.mark.parametrize("use_suggestion", [False, True])
async def test_stale_wake_can_roll_parked_approval_on_history_limit_or_sdk_suggestion(
    monkeypatch, use_suggestion
):
    driver = WorkflowDriver(monkeypatch, [_inspect(InspectStatus.APPROVAL, observed=10)])
    execution = asyncio.create_task(driver.run())
    await asyncio.wait_for(driver.parked.wait(), 1)
    driver.history = HISTORY_EVENT_LIMIT - 1
    driver.signal(1)
    await asyncio.sleep(0)
    assert not execution.done()
    if use_suggestion:
        driver.suggested = True
    else:
        driver.history += 1
    driver.signal(1)
    with pytest.raises(Continued):
        await execution
    assert len(driver.calls) == 1
    assert driver.continuations == [WorkflowInput(RUN)]


async def test_rollover_counts_turns_and_drains_all_started_advances(monkeypatch):
    started = asyncio.Event()
    finish = asyncio.Event()

    async def advance():
        if driver.in_flight == 3:
            started.set()
        await finish.wait()
        return AdvanceResult(AdvanceStatus.PROGRESSED)

    driver = WorkflowDriver(
        monkeypatch,
        [
            *[_inspect(InspectStatus.WAITING)] * (HISTORY_TURN_LIMIT - 1),
            _inspect(InspectStatus.READY, targets=TASKS),
        ],
        [advance] * 3,
    )
    task = asyncio.create_task(driver.run())
    await asyncio.wait_for(started.wait(), 1)
    assert driver.high_water == 3
    assert driver.continuations == []
    finish.set()
    with pytest.raises(Continued):
        await task
    assert sum(name == INSPECT_ACTIVITY_NAME for name, _, _ in driver.calls) == HISTORY_TURN_LIMIT
    assert driver.continuations == [WorkflowInput(RUN)]


@pytest.mark.parametrize("invalid", [0, -1, True, 1.0, MAX_GENERATION + 1, "2"])
def test_wake_rejects_invalid_generation(invalid):
    with pytest.raises(ValueError, match="Invalid durable integer"):
        RunWorkflow().wake(invalid)


async def test_workflow_id_must_match_opaque_run_uuid(monkeypatch):
    driver = WorkflowDriver(monkeypatch)
    driver.info.workflow_id = workflow_id_for(CURRENT)
    with pytest.raises(ValueError, match="Invalid durable workflow identity"):
        await driver.run()
    assert not driver.calls
