"""Deterministic coordinator for SQL-owned durable runs."""

import asyncio
from datetime import timedelta

from temporalio import workflow
from temporalio.common import RetryPolicy
from temporalio.exceptions import ActivityError, CancelledError

with workflow.unsafe.imports_passed_through():
    from services.worker.durable_contracts import (
        ADVANCE_ACTIVITY_NAME,
        ADVANCE_MAX_DELIVERIES,
        HEARTBEAT_TIMEOUT_SECONDS,
        HISTORY_EVENT_LIMIT,
        HISTORY_TURN_LIMIT,
        INSPECT_ACTIVITY_NAME,
        INSPECT_MAX_DELIVERIES,
        INSPECT_TIMEOUT_SECONDS,
        MAX_GENERATION,
        WAIT_BACKOFF_SECONDS,
        WAKE_SIGNAL_NAME,
        AdvanceRequest,
        AdvanceResult,
        AdvanceStatus,
        AdvanceTarget,
        InspectRequest,
        InspectResult,
        InspectStatus,
        WorkflowInput,
        bounded_int,
        workflow_id_for,
    )

_INSPECT_RETRY = RetryPolicy(
    initial_interval=timedelta(seconds=1),
    backoff_coefficient=2,
    maximum_interval=timedelta(seconds=2),
    maximum_attempts=INSPECT_MAX_DELIVERIES,
)
_ADVANCE_RETRY = RetryPolicy(
    initial_interval=timedelta(seconds=1),
    backoff_coefficient=2,
    maximum_interval=timedelta(seconds=1),
    maximum_attempts=ADVANCE_MAX_DELIVERIES,
)
_PROGRESS = frozenset((AdvanceStatus.PROGRESSED, AdvanceStatus.REUSED))
_REINSPECT = frozenset((AdvanceStatus.STALE, AdvanceStatus.TERMINAL, AdvanceStatus.BLOCKED))


@workflow.defn
class RunWorkflow:
    def __init__(self) -> None:
        self._generation = 0
        self._turns = 0

    @workflow.signal(name=WAKE_SIGNAL_NAME)
    def wake(self, generation: int) -> None:
        self._generation = max(self._generation, bounded_int(generation, 1, MAX_GENERATION))

    def _rollover_due(self) -> bool:
        info = workflow.info()
        return (
            self._turns >= HISTORY_TURN_LIMIT
            or info.get_current_history_length() >= HISTORY_EVENT_LIMIT
            or info.is_continue_as_new_suggested()
        )

    async def _wait(self, observed_generation: int, delay: int | None) -> None:
        try:
            await workflow.wait_condition(
                lambda: self._generation > observed_generation or self._rollover_due(),
                timeout=timedelta(seconds=delay) if delay is not None else None,
            )
        except TimeoutError:
            pass

    async def _advance(self, request: InspectRequest, target: AdvanceTarget) -> AdvanceStatus:
        try:
            result = await workflow.execute_activity(
                ADVANCE_ACTIVITY_NAME,
                AdvanceRequest(
                    request.run_uuid,
                    request.first_chain_uuid,
                    target.kind,
                    target.target_uuid,
                    target.revision,
                ),
                result_type=AdvanceResult,
                start_to_close_timeout=timedelta(seconds=target.timeout),
                heartbeat_timeout=timedelta(seconds=HEARTBEAT_TIMEOUT_SECONDS),
                retry_policy=_ADVANCE_RETRY,
                cancellation_type=workflow.ActivityCancellationType.WAIT_CANCELLATION_COMPLETED,
            )
        except (ActivityError, CancelledError) as error:
            if isinstance(error, CancelledError) and workflow.cancellation_reason() is not None:
                raise
            # Returning a status lets the other advances settle before reinspection.
            return AdvanceStatus.WAITING
        return result.status

    @workflow.run
    async def run(self, run_input: WorkflowInput) -> None:
        info = workflow.info()
        if info.workflow_id != workflow_id_for(run_input.run_uuid):
            raise ValueError("Invalid durable workflow identity.")
        request = InspectRequest(run_input.run_uuid, info.first_execution_run_id)
        observed = 0
        backoff_index = 0
        while True:
            if self._rollover_due():
                await workflow.wait_condition(workflow.all_handlers_finished)
                workflow.continue_as_new(run_input)

            # A signal racing a failed inspection can still prompt a new turn.
            generation_before_inspect = self._generation
            try:
                inspection = await workflow.execute_activity(
                    INSPECT_ACTIVITY_NAME,
                    request,
                    result_type=InspectResult,
                    start_to_close_timeout=timedelta(seconds=INSPECT_TIMEOUT_SECONDS),
                    retry_policy=_INSPECT_RETRY,
                    cancellation_type=workflow.ActivityCancellationType.WAIT_CANCELLATION_COMPLETED,
                )
            except (ActivityError, CancelledError) as error:
                if isinstance(error, CancelledError) and workflow.cancellation_reason() is not None:
                    raise
                inspection = None

            self._turns += 1
            wait_generation = max(observed, generation_before_inspect)
            if inspection is not None:
                if inspection.status in (InspectStatus.TERMINAL, InspectStatus.BLOCKED):
                    return
                if inspection.observed_generation > observed:
                    observed = inspection.observed_generation
                    backoff_index = 0
                # This inspection already served generations present when it began.
                # Only a newer signal can demand another immediate SQL read.
                wait_generation = max(observed, generation_before_inspect)
                if inspection.status is InspectStatus.APPROVAL:
                    backoff_index = 0
                    await self._wait(wait_generation, None)
                    continue
                if inspection.status is InspectStatus.READY:
                    statuses = await asyncio.gather(
                        *(self._advance(request, target) for target in inspection.targets)
                    )
                    if _PROGRESS.intersection(statuses):
                        backoff_index = 0
                        continue
                    if _REINSPECT.intersection(statuses):
                        continue

            await self._wait(wait_generation, WAIT_BACKOFF_SECONDS[backoff_index])
            backoff_index = min(backoff_index + 1, len(WAIT_BACKOFF_SECONDS) - 1)
